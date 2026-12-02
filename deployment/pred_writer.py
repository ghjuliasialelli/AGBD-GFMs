"""
Writes prediction rasters (and input stubs) in a separate process, off the GPU's critical path.

Why a process and not a thread: GDAL holds the GIL while it compresses. Measured 2026-11-18: during an
8,192^2 x 2 uint16 write in a thread, the main Python loop ran at 1-31% of its solo rate (rasterio 1.3.2 /
GDAL 3.5 and rasterio 1.4.4 / GDAL 3.10), so a writer thread still stalls the batch loop.
(`_tmp/2026-11-18_distribution/gil_test.py`)

The bands go through shared memory (one memcpy, no pickling of ~0.3 GB). The worker is forked at
startup, before CUDA is initialised and before any other thread exists (`AsyncWriter.__init__`).
Kept light on purpose: numpy + rasterio only.
"""

import os
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory, resource_tracker

import numpy as np


def _noop():
    return os.getpid()


def write_prediction(shm_name, shape, dtype, meta, descs, scales, tmp_out, final_out):
    """Child side: write the (B, H, W) bands from shared memory to tmp_out, then rename to final_out (atomic:
    a killed job leaves no half file). Returns (seconds, MB written)."""
    import rasterio as rs
    t0 = time.time()
    shm = shared_memory.SharedMemory(name = shm_name)
    # The parent owns (and unlinks) the segment; stop this process's resource tracker from unlinking it too.
    try: resource_tracker.unregister(shm._name, 'shared_memory')
    except Exception: pass
    try:
        bands = np.ndarray(shape, dtype = dtype, buffer = shm.buf)
        with rs.open(tmp_out, 'w', **meta) as f:
            for b in range(shape[0]):
                f.write(bands[b], b + 1)
                f.set_band_description(b + 1, descs[b])
            if scales is not None: f.scales = tuple(scales)
        del bands
    finally:
        shm.close()
    os.replace(tmp_out, final_out)
    return time.time() - t0, os.path.getsize(final_out) / 1e6


def stub_and_delete(tif, stub_dir):
    """Replace a predicted AEF input by a 1-band stub (band 1, same CRS/transform/orientation, deflate): what
    global/audit_outputs.py --sources reads. Atomic write, then delete the 2-3 GB input to free node-local disk."""
    import rasterio as rs
    out = os.path.join(stub_dir, os.path.basename(str(tif)))
    tmp = out + '.part'
    with rs.open(tif) as src:
        b1 = src.read(1)
        prof = dict(driver = 'GTiff', width = src.width, height = src.height, count = 1, dtype = b1.dtype, crs = src.crs,
                    transform = src.transform, nodata = src.nodata, compress = 'deflate', tiled = True,
                    blockxsize = 512, blockysize = 512)
    with rs.open(tmp, 'w', **prof) as dst: dst.write(b1, 1)
    os.replace(tmp, out)
    os.remove(tif)


class AsyncWriter:
    """One writer process. submit() copies the bands into shared memory and returns at once; at most
    `max_pending` writes are queued (back-pressure: submit blocks while the queue is full, which bounds RAM).
    Errors surface in the main process at the next submit() or at close()."""

    def __init__(self, max_pending = 2):
        self.pool = ProcessPoolExecutor(1, mp_context = mp.get_context('fork'))
        self.pool.submit(_noop).result()          # fork NOW (no CUDA context, no threads yet)
        self.max_pending, self.pending, self.write_s = max_pending, [], 0.0

    def _reap(self, block_until = None):
        """Collect finished writes; with block_until = n, wait until at most n are pending."""
        while True:
            for item in [p for p in self.pending if p[0].done()]:
                fut, shm, label = item
                self.pending.remove(item)
                try:
                    if label.startswith('stub:'): fut.result()
                    else:
                        s, mb = fut.result(); self.write_s += s
                        print(f"WRITE file={label} write_s={s:.1f} out_mb={mb:.1f}", flush = True)
                finally:
                    if shm is not None: shm.close(); shm.unlink()
            if block_until is None or len(self.pending) <= block_until: return
            self.pending[0][0].exception()        # wait for the oldest one

    def submit(self, bands, meta, descs, scales, tmp_out, final_out, label):
        """bands: list of 2-D numpy arrays of one dtype."""
        self._reap(block_until = self.max_pending - 1)
        shape = (len(bands),) + bands[0].shape
        dtype = bands[0].dtype
        shm = shared_memory.SharedMemory(create = True, size = int(np.prod(shape)) * dtype.itemsize)
        buf = np.ndarray(shape, dtype = dtype, buffer = shm.buf)
        for b, a in enumerate(bands): buf[b] = a
        del buf
        fut = self.pool.submit(write_prediction, shm.name, shape, dtype.str, meta, descs, scales, tmp_out, final_out)
        self.pending.append((fut, shm, label))

    def submit_stub(self, tif, stub_dir):
        self._reap()
        self.pending.append((self.pool.submit(stub_and_delete, tif, stub_dir), None, f'stub:{tif}'))

    def close(self):
        self._reap(block_until = 0)
        self.pool.shutdown()
