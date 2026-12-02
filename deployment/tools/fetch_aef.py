"""Download the AEF files of one manifest chunk into a local directory, logging throughput.

  python -u global/fetch_aef.py manifest/pilot2020/chunk_0001.txt $TMPDIR/aef [--parallel_files 4]

Unsigned S3 reads from Source Cooperative (us-west-2). Each file is fetched with multi-part
ranged GETs; several files are fetched at once. Writes atomically (<name>.part -> <name>) and skips
files already present with the right size, so a re-run resumes. Appends one line per file to
<dest>/fetch_log.csv: key, bytes, seconds, MB/s, status, start/end (unix time, so several
jobs' logs can be combined into a cluster-wide throughput timeline). Exits non-zero if any file failed.
"""
import argparse
import concurrent.futures as cf
import os
import sys
import threading
import time
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore import UNSIGNED
from botocore.config import Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chunk")
    ap.add_argument("dest")
    ap.add_argument("--parallel_files", type=int, default=4)
    ap.add_argument("--threads_per_file", type=int, default=8)
    ap.add_argument("--max_ahead", type=int, default=0,
                    help="at most this many inputs on disk + downloading (0 = no limit); the consumer must delete "
                         "finished inputs (inference_aef.py --stub_inputs), or this waits forever")
    a = ap.parse_args()
    paths = [l.strip() for l in Path(a.chunk).read_text().splitlines() if l.strip()]
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name="us-west-2",
                      config=Config(signature_version=UNSIGNED, max_pool_connections=a.parallel_files * a.threads_per_file + 4,
                                    retries={"max_attempts": 10, "mode": "adaptive"}))
    tcfg = TransferConfig(multipart_chunksize=64 << 20, max_concurrency=a.threads_per_file)

    # Files pass the gate strictly in chunk order (the order inference consumes them): a later file must
    # never take the last free slot while an earlier one waits, or inference would wait for it forever.
    gate = threading.Condition()
    active, turn = [0], [0]

    def on_disk():
        return len([q for q in dest.glob("*.tiff")])

    def fetch(i, p):
        bucket, key = p[5:].split("/", 1)
        out = dest / os.path.basename(key)
        if a.max_ahead:                       # bounded disk: wait for the consumer to delete finished inputs
            with gate:
                while turn[0] != i or on_disk() + active[0] >= a.max_ahead: gate.wait(timeout=2)
                turn[0] += 1; active[0] += 1; gate.notify_all()
        try:                                  # everything after the gate releases the slot, even on failure
            size = s3.head_object(Bucket=bucket, Key=key)["ContentLength"]
            if out.exists() and out.stat().st_size == size:
                return key, size, 0.0, "skip", 0.0, 0.0
            t = time.time()
            part = out.with_name(out.name + ".part")
            s3.download_file(bucket, key, str(part), Config=tcfg)
            assert part.stat().st_size == size, (key, part.stat().st_size, size)
            os.replace(part, out)
            t1 = time.time()
            return key, size, t1 - t, "ok", t, t1
        finally:
            if a.max_ahead:
                with gate: active[0] -= 1; gate.notify_all()

    t0, ok, failed, fetched = time.time(), 0, [], 0
    log = dest / "fetch_log.csv"
    new = not log.exists()
    with open(log, "a") as f, cf.ThreadPoolExecutor(a.parallel_files) as ex:
        if new: f.write("key,bytes,seconds,mb_per_s,status,t_start,t_end\n")
        futs = {ex.submit(fetch, i, p): p for i, p in enumerate(paths)}
        for fu in cf.as_completed(futs):
            try:
                key, size, dt, st, ts, te = fu.result()
                f.write(f"{key},{size},{dt:.1f},{size / 1e6 / dt if dt else 0:.1f},{st},{ts:.1f},{te:.1f}\n"); f.flush()
                ok += 1
                if st == "ok": fetched += size
            except Exception as e:
                failed.append((futs[fu], repr(e)[:200]))
    dt = time.time() - t0      # throughput counts only bytes downloaded now (skipped files excluded)
    print(f"FETCH files_ok={ok} failed={len(failed)} downloaded_bytes={fetched} seconds={dt:.0f} "
          f"aggregate_mb_per_s={fetched / 1e6 / dt if fetched else 0:.1f}", flush=True)
    for p, e in failed: print("FAILED", p, e, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
