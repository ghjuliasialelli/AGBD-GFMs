"""

Dataset for faster inference.

"""

#######################################################################################################################
# Imports

import torch
from torch.utils.data import Dataset
import numpy as np
from dataset import biome_distribution, one_hot_encode, NODATAVALS

#######################################################################################################################
# Helper functions 

def embed_patch(biome_patch, cfg, embeddings = None, mode = False) :
    """
    This function embeds the biome patch, using the specified encoding.

    Args:
    - biome_patch: (np.ndarray) the biome patch to embed
    - cfg: (dict) the configuration of the model
    - embeddings: (np.ndarray) the embeddings to use for the cat2vec model

    Returns:
    - biome_emb: (np.ndarray) the embedded biome patch
    """

    # Get the index of the biome to be considered
    if mode: # the one that is the most frequent
        unique_values, counts = np.unique(biome_patch.flatten(), return_counts=True)
        most_frequent_value = unique_values[np.argmax(counts)]
        b_x, b_y = np.argwhere(biome_patch == most_frequent_value)[0]
    else: # the central pixel one
        b_x = b_y = biome_patch.shape[0] // 2
    
    # Encode the biome
    if cfg.get('emb_dist', False) : # biome distribution
        biome_emb = biome_distribution(biome_patch)
    elif cfg.get('emb_onehot', False) : # one-hot encoding
        biome_emb = one_hot_encode(biome_patch, 'lc')
    elif cfg.get('emb_cat2vec', False) : # cat2vec encoding
        biome_emb = np.vectorize(lambda x: embeddings.get(x, embeddings.get(0)), signature = '()->(n)')(biome_patch)
    elif cfg.get('emb_sincos', False): # sine cosine encoding
        lc_cos = np.where(biome_patch == NODATAVALS['LC'], 0, (np.cos(2 * np.pi * biome_patch / 100) + 1) / 2)
        lc_sin = np.where(biome_patch == NODATAVALS['LC'], 0, (np.sin(2 * np.pi * biome_patch / 100) + 1) / 2)
        biome_emb = np.array([lc_cos, lc_sin]).swapaxes(0, -1)
    else: raise ValueError('Invalid encoding for land cover data.')

    return biome_emb[b_x, b_y, :].astype(np.float32)


#######################################################################################################################
# InferenceDataset class definition

class InferenceDataset(Dataset):

    def __init__(self, img, size, patch_size, overlap_size, pred_crop, cfg, embeddings = None, mode = False) :

        # Process the image ###########################################################################################
        self.film, self.region = cfg.get('film', False), cfg.get('region', False)
        if self.film :
            if self.region : img, self.biome, self.region_cla = img
            else: img, self.biome = img

        # Define variables for the splitting of the Sentinel-2 tile into patches ######################################
    
        # Width and height of the input Sentinel-2 tile
        img_height, img_width, _ = img.shape
        # Width and height of the desired patches
        patch_height, patch_width = patch_size
        # Width and height of the desired overlap between two patches
        overlap_height, overlap_width = overlap_size
        # Step in the width/height dimension: width/height of the patch minus width/height of the overlap
        step_height, step_width = patch_height - overlap_height, patch_width - overlap_width
        # Find the number of times the patch will fit entirely in the image
        n_height, n_width = (img_height - overlap_height) / (patch_height - overlap_height), (img_width - overlap_width) / (patch_width - overlap_width)
        overload_height, overload_width = True, True
        if (n_height % 1) == 0 : overload_height = False
        else: n_height = np.ceil(n_height)
        if (n_width % 1) == 0 : overload_width = False
        else: n_width = np.ceil(n_width)
        # Number of pixels to crop off the edges of the predictions
        self.off_ht, self.off_wl, self.off_hb, self.off_wr = pred_crop

        # Define variables for the predictions mosaicing ##############################################################

        # Downsampling factor, to predict at a 50m resolution per pixel if enabled
        dw_factor = 15 // size
        # Width and height of the prediction patch: the (downsampled) width/height of the patch
        pred_patch_width, pred_patch_height  = int(np.ceil(patch_width  / dw_factor)), int(np.ceil(patch_height / dw_factor))
        # Width and height of the prediction patch overlap: the (downsampled) width/height of the overlap
        pred_overlap_width, pred_overlap_height  = int(np.ceil(overlap_width  / dw_factor)), int(np.ceil(overlap_height / dw_factor))
        # Width and height of the mosaiced predictions: the (downsampled) width/height of the Sentinel-2 tile
        pred_width, pred_height = img_width // dw_factor, img_height // dw_factor
        # Step in the width/height dimension: width/height of the prediction patch minus width/height of the prediction overlap
        pred_step_width, pred_step_height = pred_patch_width - pred_overlap_width, pred_patch_height - pred_overlap_height
        
        # Initialize the indices
        #""" Working implementation
        images_indices, predictions_indices = [], []
        for i, i_p in zip(range(0, img_height - patch_height + 1, step_height), range(0, pred_height - pred_patch_height + 1, pred_step_height)) :
            off_h = 0 if i_p == 0 else overlap_height // (2 * dw_factor) # to limit border-effect
            for j, j_p in zip(range(0, img_width - patch_width + 1, step_width), range(0, pred_width - pred_patch_width + 1, pred_step_width)) :
                off_w = 0 if j_p == 0 else overlap_width // (2 * dw_factor) # to limit border-effect
                images_indices.append((i, i + patch_height, j, j + patch_width))
                predictions_indices.append((i_p + off_h, i_p + pred_patch_height, j_p + off_w, j_p + pred_patch_width, off_h, off_w))
            # Last column, if patches don't equally fit in the image
            if overload_width :
                images_indices.append((i, i + patch_height, - patch_width, img_width))
                predictions_indices.append((i_p + off_h, i_p + pred_patch_height, - pred_patch_width + off_w, pred_width, off_h, off_w))
        # Last row, if patches don't equally fit in the image
        if overload_height :
            for j, j_p in zip(range(0, img_width - patch_width + 1, step_width), range(0, pred_width - pred_patch_width + 1, pred_step_width)) :
                off_w = 0 if j_p == 0 else overlap_width // (2 * dw_factor) # to limit border-effect
                images_indices.append((- patch_height, img_height, j, j + patch_width))
                predictions_indices.append((- pred_patch_height + off_h, pred_height, j_p + off_w, j_p + pred_patch_width, off_h, off_w))
            # Last column, if patches don't equally fit in the image
            if overload_width :
                images_indices.append((- patch_height, img_height, - patch_width, img_width))
                predictions_indices.append((- pred_patch_height + off_h, pred_height, - pred_patch_width + off_w, pred_width, off_h, off_w))
        #"""

        """
        Changes from the version above:
        - (2 * dw_factor) -> (20 * dw_factor) — based on the overlap size of 100, so it's removing 5 border pixels. maybe can actually fix this. try 5 and 10
        - off_h -> off_ht (for the "top") and added off_hb (for the "bottom") to limit border-effect
        - off_w -> off_wl (for the "left") and added off_wr (for the "right") to limit border-effect
        


        images_indices, predictions_indices = [], []
        for i, i_p in zip(range(0, img_height - patch_height + 1, step_height), range(0, pred_height - pred_patch_height + 1, pred_step_height)) :
            off_ht = 0 if i_p == 0 else self.off_ht # to limit border-effect
            off_hb = 0 if i_p + pred_patch_height == pred_height else self.off_hb # to limit border-effect # TODO check this
            for j, j_p in zip(range(0, img_width - patch_width + 1, step_width), range(0, pred_width - pred_patch_width + 1, pred_step_width)) :
                off_wl = 0 if j_p == 0 else self.off_wl # to limit border-effect
                off_wr = 0 if j_p + pred_patch_width == pred_width else self.off_wr # to limit border-effect # TODO check this
                images_indices.append((i, i + patch_height, j, j + patch_width))
                predictions_indices.append((i_p + off_ht, i_p + pred_patch_height - off_hb, j_p + off_wl, j_p + pred_patch_width - off_wr, off_ht, off_wl, off_hb, off_wr))
            # Last column, if patches don't equally fit in the image
            if overload_width :
                images_indices.append((i, i + patch_height, - patch_width, img_width))
                predictions_indices.append((i_p + off_ht, i_p + pred_patch_height - off_hb, - pred_patch_width + off_wl, pred_width - off_wr, off_ht, off_wl, off_hb, off_wr))
        # Last row, if patches don't equally fit in the image
        if overload_height :
            for j, j_p in zip(range(0, img_width - patch_width + 1, step_width), range(0, pred_width - pred_patch_width + 1, pred_step_width)) :
                off_wl = 0 if j_p == 0 else self.off_wl # to limit border-effect
                off_wr = 0 if j_p + pred_patch_width == pred_width else self.off_wr # to limit border-effect # TODO check this
                images_indices.append((- patch_height, img_height, j, j + patch_width))
                predictions_indices.append((- pred_patch_height + off_ht, pred_height - off_hb, j_p + off_wl, j_p + pred_patch_width - off_wr, off_ht, off_wl, off_hb, off_wr))
            # Last column, if patches don't equally fit in the image
            if overload_width :
                images_indices.append((- patch_height, img_height, - patch_width, img_width))
                predictions_indices.append((- pred_patch_height + off_ht, pred_height - off_hb, - pred_patch_width + off_wl, pred_width - off_wr, off_ht, off_wl, off_hb, off_wr))
        """
                
        self.images_indices = images_indices
        self.predictions_indices = predictions_indices
    
        # Calculate the number of patches
        A = (img_height - patch_height) // step_height + 1
        B = (img_width - patch_width) // step_width + 1
        self.num_patches = A * B
        if overload_width : self.num_patches += A
        if overload_height :
            self.num_patches += B
            if overload_width : self.num_patches += 1

        assert len(images_indices) == len(predictions_indices) == self.num_patches

        # To store
        self.img = img
        self.pred_width, self.pred_height = pred_width, pred_height
        self.pred_patch_width, self.pred_patch_height = pred_patch_width, pred_patch_height
        self.cfg, self.embeddings = cfg, embeddings
        self.mode = mode


    def __len__(self):

        return self.num_patches
    

    def __getitem__(self, idx):

        x1, x2, y1, y2 = self.images_indices[idx]
        pred_indices = self.predictions_indices[idx]

        if self.film :
            biome_patch = self.biome[x1 : x2, y1 : y2]
            biome_emb = embed_patch(biome_patch, self.cfg, self.embeddings, self.mode)
            if self.region : biome_emb = np.concatenate([biome_emb, self.region_cla], axis = 0)
        else: biome_emb = None

        return self.img[x1 : x2, y1 : y2, :], biome_emb, pred_indices



# v2 ###########################################################################################################################################

def symmetric_index(idx, size):
    idx[idx < 0] = -idx[idx < 0] - 1
    idx[idx >= size] = 2*size - idx[idx >= size] - 1
    return np.clip(idx, 0, size - 1)

def padded_patch(img, x1, x2, y1, y2, pad):
    """
    This function returns a patch of the image, padded symmetrically if needed.
    Args:
    - img: (np.ndarray) the image to extract the patch from
    - x1, x2, y1, y2: (int) the coordinates of the patch to extract
    - pad: (int) the amount of padding to apply symmetrically
    Returns:
    - patch: (np.ndarray) the extracted patch, padded symmetrically if needed
    """
    two_d = (len(img.shape) == 2)
    H, W = img.shape[:2]
    # Compute full padded coordinates
    x1p, x2p = x1 - pad, x2 + pad
    y1p, y2p = y1 - pad, y2 + pad
    # If fully within bounds — return fast slice
    pad_rows = not (0 <= x1p and x2p <= W)
    pad_cols = not (0 <= y1p and y2p <= H)
    # No padding needed
    if not pad_rows and not pad_cols:
        if two_d : return img[x1p : x2p, y1p : y2p]
        else: return img[x1p : x2p, y1p : y2p, :]
    # Preprocess row indices
    row_idx = np.arange(x1p, x2p)
    if pad_rows: row_idx = symmetric_index(row_idx, W)
    # Preprocess column indices
    col_idx = np.arange(y1p, y2p)
    if pad_cols: col_idx = symmetric_index(col_idx, H)
    return img[np.ix_(row_idx, col_idx)]


class InferenceDataset_v2(Dataset):

    def __init__(self, img, patch_size, pred_crop, cfg, embeddings = None, mode = False) :

        # Process the image ###########################################################################################
        self.film, self.region = cfg.get('film', False), cfg.get('region', False)
        if self.film :
            if self.region : img, self.biome, self.region_cla = img
            else: img, self.biome = img

        # Define variables for the splitting of the Sentinel-2 tile into patches ######################################

        # Width and height of the input Sentinel-2 tile
        img_height, img_width, _ = img.shape
        # Width and height of the desired patches
        patch_height, patch_width = patch_size
        assert np.unique(pred_crop).size == 1, "pred_crop should be a single value for all sides."
        pred_crop = int(pred_crop[0])  # Assuming pred_crop is a single value
        patch_height_no_border, patch_width_no_border = patch_height - 2 * pred_crop, patch_width - 2 * pred_crop
        # Find the number of times the patch will fit entirely in the image
        n_height = int(np.ceil(img_height / patch_height_no_border))
        n_width = int(np.ceil(img_width / patch_width_no_border))

        # Define variables for the predictions mosaicing ##############################################################

        images_indices = []
        for y in range(0, n_height) :
            y_coord = y * patch_height_no_border
            if y_coord > img_height - patch_height_no_border :
                # move last patch up if it would exceed the image bottom
                y_coord = img_height - patch_height_no_border
            for x in range(0, n_width) :
                x_coord = x * patch_width_no_border
                if x_coord > img_width - patch_width_no_border:
                    # move last patch left if it would exceed the image right border
                    x_coord = img_width - patch_width_no_border
                images_indices.append((y_coord, y_coord + patch_height_no_border, x_coord, x_coord + patch_width_no_border)) 
                # has shape (patch_height_no_border x patch_width_no_border), will be padded later to patch_height x patch_width
        self.images_indices = images_indices
    
        # Calculate the number of patches, without using the indices
        self.num_patches = n_height * n_width
        assert len(images_indices) == self.num_patches, f"Expected {self.num_patches} patches, but got {len(images_indices)} indices."

        # To store
        self.img = img
        self.cfg, self.embeddings = cfg, embeddings
        self.mode = mode
        self.pred_crop = pred_crop
        self.pred_height, self.pred_width = img_height, img_width


    def __len__(self):
        return self.num_patches
    

    def __getitem__(self, idx):

        # Process the image
        x1, x2, y1, y2 = self.images_indices[idx]
        patch = padded_patch(self.img, x1, x2, y1, y2, pad = self.pred_crop)

        # Take care of FiLM embeddings
        if self.film :
            biome_patch = padded_patch(self.biome, x1, x2, y1, y2, pad = self.pred_crop)
            biome_emb = embed_patch(biome_patch, self.cfg, self.embeddings, self.mode)
            if self.region : biome_emb = np.concatenate([biome_emb, self.region_cla], axis = 0)
        else: biome_emb = None

        return patch, biome_emb, (x1, x2, y1, y2)


# v3 ###########################################################################################################################################


def gaus2d(x = 0, y = 0, mx = 0, my = 0, sx = 1, sy = 1): 
    return 1. / (2. * np.pi * sx * sy) * np.exp(-((x - mx)**2. / (2. * sx**2.) + (y - my)**2. / (2. * sy**2.)))
    
def get_patch_weight(src_height, src_width, factor = 5):
    """
    This function returns a 2D Gaussian weight matrix for the patch.

    Args:
    - src_height: (int) the height of the patch
    - src_width: (int) the width of the patch

    Returns:
    - weights: (np.array) the 2D Gaussian weight matrix for the patch
    """
    xmin, xmax = - src_height // 2, src_height // 2
    ymin, ymax = - src_width // 2, src_width // 2
    x = np.linspace(xmin, xmax, src_width)
    y = np.linspace(ymin, ymax, src_height)
    x, y = np.meshgrid(x, y)
    sx = (x.max() - x.min()) / factor
    sy = (y.max() - y.min()) / factor
    weights = gaus2d(x, y, sx=sx, sy=sy)
    return weights.astype(np.float32)

def padded_patch_v3(img, x1, x2, y1, y2, pad):
    """
    This function returns a patch of the image, padded symmetrically if needed.

    Args:
    - img: (np.ndarray) the image to extract the patch from
    - x1, x2, y1, y2: (int) the coordinates of the patch to extract
    - pad: (int) the amount of padding to apply symmetrically

    Returns:
    - indices: (tuple) the indices to extract the patch from the image
    """
    
    H, W = img.shape[:2]
    
    # Compute full padded coordinates
    x1p, x2p = x1 - pad, x2 + pad
    pred_height = x2p - x1p
    y1p, y2p = y1 - pad, y2 + pad
    pred_width = y2p - y1p
    
    # Whether symmetric padding is needed
    pad_rows = not (0 <= x1p and x2p <= H)
    pad_cols = not (0 <= y1p and y2p <= W)
    
    # Process the indices
    row_idx = np.arange(x1p, x2p)
    col_idx = np.arange(y1p, y2p)
    if pad_rows: 
        img_row_idx = symmetric_index(row_idx, H)
        pred_row_idx = np.arange(max(0, x1p), min(H, x2p))
        vert_crop = (np.abs(min(0, x1p)), min(H, x2p) - x1p)
    else: 
        img_row_idx = pred_row_idx = row_idx
        vert_crop = (0, pred_height)
    if pad_cols: 
        img_col_idx = symmetric_index(col_idx, W)
        pred_col_idx = np.arange(max(0, y1p), min(W, y2p))
        hor_crop = (np.abs(min(0, y1p)), min(W, y2p) - y1p)
    else: 
        img_col_idx = pred_col_idx = col_idx
        hor_crop = (0, pred_width)
    img_indices = np.ix_(img_row_idx, img_col_idx)
    pred_indices = np.ix_(pred_row_idx, pred_col_idx)
    return img_indices, pred_indices, vert_crop + hor_crop


class InferenceDataset_v3(Dataset):

    def __init__(self, img, patch_size, pred_crop, cfg, embeddings = None, mode = False, factor = 5, stitch = 'crop') :

        # Process the image ###########################################################################################
        self.film, self.region = cfg.get('film', False), cfg.get('region', False)
        if self.film :
            if self.region : img, self.biome, self.region_cla = img
            else: img, self.biome = img

        # Define variables for the splitting of the Sentinel-2 tile into patches ######################################

        # Width and height of the input Sentinel-2 tile
        img_height, img_width, _ = img.shape
        # Width and height of the desired patches
        patch_height, patch_width = patch_size
        assert np.unique(pred_crop).size == 1, "pred_crop should be a single value for all sides."
        pred_crop = int(pred_crop[0])  # Assuming pred_crop is a single value
        patch_height_no_border, patch_width_no_border = patch_height - 2 * pred_crop, patch_width - 2 * pred_crop
        # Find the number of times the patch will fit entirely in the image
        n_height = int(np.ceil(img_height / patch_height_no_border))
        n_width = int(np.ceil(img_width / patch_width_no_border))

        # Define variables for the predictions mosaicing ##############################################################

        images_indices = []
        for y in range(0, n_height) :
            y_coord = y * patch_height_no_border
            if y_coord > img_height - patch_height_no_border :
                # move last patch up if it would exceed the image bottom
                y_coord = img_height - patch_height_no_border
            for x in range(0, n_width) :
                x_coord = x * patch_width_no_border
                if x_coord > img_width - patch_width_no_border:
                    # move last patch left if it would exceed the image right border
                    x_coord = img_width - patch_width_no_border
                images_indices.append((y_coord, y_coord + patch_height_no_border, x_coord, x_coord + patch_width_no_border)) 
                # has shape (patch_height_no_border x patch_width_no_border), will be padded later to patch_height x patch_width
        self.images_indices = images_indices
    
        # Calculate the number of patches, without using the indices
        self.num_patches = n_height * n_width
        assert len(images_indices) == self.num_patches, f"Expected {self.num_patches} patches, but got {len(images_indices)} indices."

        # To store
        self.img = img
        self.cfg, self.embeddings = cfg, embeddings
        self.mode = mode
        self.pred_crop = pred_crop
        self.pred_height, self.pred_width = img_height, img_width

        # Define the patch weight. 'crop' (default): weight 1 on the tile's core, 0 on its
        # pred_crop margin, so every pixel is taken from a tile in which it saw real input over the
        # whole receptive field (margin >= RF half-width), and tiles are stitched, not blended.
        # 'gaussian': the original Gaussian-weighted average over the whole tile (margin included).
        assert stitch in ('crop', 'gaussian'), f"stitch must be 'crop' or 'gaussian', got {stitch}"
        if stitch == 'crop':
            self.patch_weight = np.zeros((patch_height, patch_width), dtype = np.float32)
            self.patch_weight[pred_crop : patch_height - pred_crop, pred_crop : patch_width - pred_crop] = 1.0
        else:
            self.patch_weight = get_patch_weight(patch_height, patch_width, factor)


    def __len__(self):
        return self.num_patches
    

    def __getitem__(self, idx):

        # Process the image
        x1, x2, y1, y2 = self.images_indices[idx]
        img_indices, pred_indices, (v1, v2, h1, h2) = padded_patch_v3(self.img, x1, x2, y1, y2, pad = self.pred_crop)
        patch = self.img[img_indices]  # Use the indices to extract the patch

        # Take care of FiLM embeddings
        if self.film :
            b_indices, _, _ = padded_patch_v3(self.biome, x1, x2, y1, y2, pad = self.pred_crop)
            biome_patch = self.biome[b_indices]
            biome_emb = embed_patch(biome_patch, self.cfg, self.embeddings, self.mode)
            if self.region : biome_emb = np.concatenate([biome_emb, self.region_cla], axis = 0)
        else: biome_emb = 0.0

        # Get the patch_weights: the same window of the (patch-sized) Gaussian as the prediction
        # crop (v1:v2, h1:h2). Slicing [:h, :w] shifted the Gaussian by v1/h1 px for tiles that
        # overhang the image's top/left edge.
        patch_weights = self.patch_weight[v1:v2, h1:h2]
        assert patch_weights.shape == (pred_indices[0].shape[0], pred_indices[1].shape[1])

        return patch, biome_emb, pred_indices, patch_weights, (v1, v2, h1, h2)

# GDAL settings for reading neighbouring AEF files remotely (unsigned S3 reads from Source Cooperative's
# us-west-2 bucket; its name contains dots, hence path-style addressing). On Euler compute nodes, curl
# picks up the proxy from https_proxy (module load eth_proxy). Harmless for local files.
REMOTE_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN = 'EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS = '.tiff,.tif',
                  AWS_NO_SIGN_REQUEST = 'YES', AWS_REGION = 'us-west-2', AWS_VIRTUAL_HOSTING = 'FALSE',
                  GDAL_HTTP_MAX_RETRY = '10', GDAL_HTTP_RETRY_DELAY = '2')


def gdal_path(p):
    """s3://bucket/key -> /vsis3/bucket/key (GDAL); anything else unchanged."""
    return '/vsis3/' + p[5:] if str(p).startswith('s3://') else str(p)


def north_up_affine(t, height):
    """Affine of a raster in north-up order (identity for a north-up raster)."""
    from affine import Affine
    return Affine(t.a, t.b, t.c, t.d, -t.e, t.f + t.e * height) if t.e > 0 else t


def check_neighbours(path, neighbours):
    """
    Opens every neighbour of an AEF file and checks that it continues the file's grid exactly: same CRS,
    size, band count, dtype and resolution, and a north-up origin shifted by exactly one file width /
    height in the right direction. neighbours: {(dr, dc): path}, dr = -1 north / +1 south, dc = -1 west /
    +1 east (north-up). Raises on any mismatch: reading margins from a wrong file would go unnoticed.
    """
    import rasterio
    with rasterio.Env(**REMOTE_ENV):
        with rasterio.open(path) as src:
            crs, H, W, C, dt = src.crs, src.height, src.width, src.count, src.dtypes[0]
            t0 = north_up_affine(src.transform, H)
        for (dr, dc), p in neighbours.items():
            assert dr in (-1, 0, 1) and dc in (-1, 0, 1) and (dr, dc) != (0, 0), (dr, dc)
            with rasterio.open(gdal_path(p)) as nb:
                t = north_up_affine(nb.transform, nb.height)
                expected = (t0.c + dc * W * t0.a, t0.f + dr * H * t0.e)
                problems = []
                if nb.crs != crs: problems.append(f'crs {nb.crs} != {crs}')
                if (nb.height, nb.width, nb.count, nb.dtypes[0]) != (H, W, C, dt): problems.append(f'shape/dtype {(nb.height, nb.width, nb.count, nb.dtypes[0])} != {(H, W, C, dt)}')
                if (t.a, t.b, t.d, t.e) != (t0.a, t0.b, t0.d, t0.e): problems.append(f'resolution {t} vs {t0}')
                if (t.c, t.f) != expected: problems.append(f'origin {(t.c, t.f)} != expected {expected}')
                if problems: raise ValueError(f'{path}: neighbour {(dr, dc)} {p} does not continue the grid: ' + '; '.join(problems))


def tile_grid(img_height, img_width, patch_size, pred_crop):
    """
    The tiles of InferenceDataset_v3, as (x1, x2, y1, y2) core boxes (x = rows, y = cols): cores of
    patch - 2 * pred_crop px laid side by side, the last row/column of cores moved back inside the
    image. Each tile is its core plus pred_crop px of context on every side.
    """
    core_h, core_w = patch_size[0] - 2 * pred_crop, patch_size[1] - 2 * pred_crop
    n_h, n_w = int(np.ceil(img_height / core_h)), int(np.ceil(img_width / core_w))
    out = []
    for y in range(n_h):
        y0 = min(y * core_h, img_height - core_h)
        for x in range(n_w):
            x0 = min(x * core_w, img_width - core_w)
            out.append((y0, y0 + core_h, x0, x0 + core_w))
    return out


class InferenceDatasetWindowed(torch.utils.data.IterableDataset):
    """
    InferenceDataset_v3 without loading the image: each tile is read from the AEF GeoTIFF as a
    window and decoded on its own, so memory is ~batch x workers x tile instead of the whole raster
    (a Sentinel-2 tile is ~31 GB as float32). Same tile grid, same mirror padding at the image
    border, same decode (lookup table) -> identical model input.

    Each DataLoader worker opens the file itself and takes a CONTIGUOUS run of tiles in row-major
    order, with its own GDAL block cache, so the compressed blocks a tile shares with its neighbour
    (its margins) are decompressed once rather than once per tile. With patch = block + 2 * margin
    every core is exactly one file block (block-aligned tiling, see inference_aef.py).

    Yields the same items as InferenceDataset_v3 (use collate_fn = collate_tiles).
    Only for plain (non-FiLM-biome) inputs: FiLM ensembles pass their member code in the model call.
    """

    def __init__(self, path, patch_size, pred_crop, lut, factor = 5, stitch = 'crop', gdal_cache_mb = 1024,
                 skip_nodata = True, raw = False, keep_valid = False, neighbours = None, check = True):
        """
        neighbours (deployment/): {(dr, dc): path} of the adjacent AEF files on the same grid (dr = -1 north,
        dc = -1 west, north-up; paths local or s3://). A tile's margin that falls outside the file is read
        from the neighbour instead of being mirrored inside the file; mirroring remains only where there is
        no neighbour (sea, zone border). check: verify the neighbours continue the grid (check_neighbours).
        """
        import rasterio
        super().__init__()
        self.neighbours = {k: gdal_path(v) for k, v in (neighbours or {}).items()}
        if self.neighbours and check: check_neighbours(path, neighbours)
        with rasterio.open(path) as src:
            self.H, self.W, self.C = src.height, src.width, src.count
            assert src.dtypes[0] == 'int8', f"expected int8 AEF embeddings, got {src.dtypes[0]}"
            assert src.transform.b == 0 and src.transform.d == 0, f"rotated rasters are not supported: {src.transform}"
            # The AEF files on S3 are SOUTH-UP (transform.e > 0). The models were trained on north-up
            # patches with augment = False, so tiles are cut and fed in NORTH-UP order: row r of the
            # north-up image is file row H - 1 - r. Predictions are therefore north-up too.
            self.south_up = src.transform.e > 0
        assert lut.shape == (self.C, 256), (lut.shape, self.C)
        self.path, self.lut, self.gdal_cache_mb = str(path), lut, gdal_cache_mb
        # raw = True: yield the int8 tiles undecoded; the consumer decodes them with the same lookup
        # table on the GPU (efficient_predict_tile_v3(..., lut = ...)). Workers then only read and
        # decompress, which is what lets 8 CPUs per GPU keep up.
        self.raw = raw
        assert np.unique(pred_crop).size == 1, "pred_crop should be a single value for all sides."
        self.pred_crop = int(pred_crop[0])
        self.tiles = tile_grid(self.H, self.W, patch_size, self.pred_crop)
        self.n_tiles_all, self.valid_fraction, self.valid = len(self.tiles), None, None
        if skip_nodata or keep_valid:
            # Drop tiles whose CORE has no valid pixel (AEF nodata = -128; band 1 is the reference,
            # as for --masking). Their pixels get no prediction -> nodata in the output. Tiles with
            # a partly valid core are kept whole. Band 1 of an 8192^2 file is 67 MB.
            # keep_valid: keep the north-up valid mask (raw values, before any decoding), so --masking
            # needs no second read of band 1.
            with rasterio.open(path) as src:
                valid = src.read(1) != NODATAVALS['AEF']
            if self.south_up: valid = valid[::-1]                         # tile coordinates are north-up
            self.valid_fraction = float(valid.mean())
            if skip_nodata: self.tiles = [t for t in self.tiles if valid[t[0]:t[1], t[2]:t[3]].any()]
            if keep_valid: self.valid = valid
        self.pred_height, self.pred_width = self.H, self.W
        assert stitch in ('crop', 'gaussian'), f"stitch must be 'crop' or 'gaussian', got {stitch}"
        P0, P1 = patch_size
        if stitch == 'crop':
            self.patch_weight = np.zeros((P0, P1), dtype = np.float32)
            self.patch_weight[self.pred_crop : P0 - self.pred_crop, self.pred_crop : P1 - self.pred_crop] = 1.0
        else:
            self.patch_weight = get_patch_weight(P0, P1, factor)
        self._shape = np.empty((self.H, self.W, 0), dtype = np.uint8)   # padded_patch_v3 only needs .shape

    def __len__(self):
        return len(self.tiles)

    @staticmethod
    def _read_nu(ds, H, rows, cols):
        """int8 (len(rows), len(cols), C) from dataset ds at NORTH-UP rows/cols (ds may be stored south-up)."""
        from rasterio.windows import Window
        if ds.transform.e > 0: rows = H - 1 - rows                       # -> file rows, still in north-up order
        r0, c0 = int(rows.min()), int(cols.min())
        raw = ds.read(window = Window(c0, r0, int(cols.max()) - c0 + 1, int(rows.max()) - r0 + 1))   # (C, h, w)
        return raw.transpose(1, 2, 0)[np.ix_(rows - r0, cols - c0)]

    def _item(self, src, k, nb_open = None):
        """
        One tile: raw int8 (P, P, C) assembled in north-up order, then decoded (unless self.raw). Pixels
        inside the file come from the file. Margin pixels outside it come from the neighbouring file on that
        side (nb_open(dr, dc) -> open dataset or None) or, without a neighbour, from the file mirrored at its
        border (the original behaviour, kept bit-identical when there are no neighbours).
        """
        x1, x2, y1, y2 = self.tiles[k]
        img_indices, pred_indices, (v1, v2, h1, h2) = padded_patch_v3(self._shape, x1, x2, y1, y2, pad = self.pred_crop)
        m_rows, m_cols = img_indices[0][:, 0], img_indices[1][0, :]       # absolute (north-up), mirrored at the border
        a_rows = np.arange(x1 - self.pred_crop, x2 + self.pred_crop)     # absolute (north-up), NOT mirrored
        a_cols = np.arange(y1 - self.pred_crop, y2 + self.pred_crop)
        assert len(a_rows) == len(m_rows) and len(a_cols) == len(m_cols)
        side = lambda a, n: np.where(a < 0, -1, np.where(a >= n, 1, 0))  # which file a pixel falls in, per axis
        sr, sc = side(a_rows, self.H), side(a_cols, self.W)
        patch = np.empty((len(a_rows), len(a_cols), self.C), dtype = np.int8)
        for dr in np.unique(sr):
            ri = np.nonzero(sr == dr)[0]
            for dc in np.unique(sc):
                ci = np.nonzero(sc == dc)[0]
                get = (lambda a, b: nb_open(a, b)) if nb_open is not None else (lambda a, b: None)
                dr, dc = int(dr), int(dc)
                if (dr, dc) == (0, 0):                       # inside the file
                    patch[np.ix_(ri, ci)] = self._read_nu(src, self.H, m_rows[ri], m_cols[ci])
                elif (nb := get(dr, dc)) is not None:        # the neighbour's own pixels, indices shifted into its grid
                    patch[np.ix_(ri, ci)] = self._read_nu(nb, self.H, a_rows[ri] - dr * self.H, a_cols[ci] - dc * self.W)
                # Corner margin without a diagonal neighbour: mirror only along the axis that has no data,
                # i.e. as if the available files were one raster mirrored at its border (the row/column
                # mirrored back into this file's range indexes the side neighbour's grid the same way).
                elif dr != 0 and dc != 0 and (nb := get(0, dc)) is not None:
                    patch[np.ix_(ri, ci)] = self._read_nu(nb, self.H, m_rows[ri], a_cols[ci] - dc * self.W)
                elif dr != 0 and dc != 0 and (nb := get(dr, 0)) is not None:
                    patch[np.ix_(ri, ci)] = self._read_nu(nb, self.H, a_rows[ri] - dr * self.H, m_cols[ci])
                else:                                        # no neighbour at all: the file mirrored at its border
                    patch[np.ix_(ri, ci)] = self._read_nu(src, self.H, m_rows[ri], m_cols[ci])
        if self.raw:
            return np.ascontiguousarray(patch), 0.0, pred_indices, self.patch_weight[v1:v2, h1:h2], (v1, v2, h1, h2)
        # decode per pixel through the lookup table (pointwise, so decoding after assembly is identical)
        idx = patch.view(np.uint8) ^ np.uint8(0x80)
        dec = np.empty(patch.shape, dtype = np.float32)
        for c in range(self.C):
            dec[..., c] = self.lut[c][idx[..., c]]
        return dec, 0.0, pred_indices, self.patch_weight[v1:v2, h1:h2], (v1, v2, h1, h2)

    def _neighbour_opener(self, stack):
        """nb_open(dr, dc): the neighbour dataset, opened on first use inside this worker (kept by `stack`)."""
        import rasterio
        cache = {}
        def nb_open(dr, dc):
            key = (dr, dc)
            if key not in self.neighbours: return None
            if key not in cache: cache[key] = stack.enter_context(rasterio.open(self.neighbours[key]))
            return cache[key]
        return nb_open

    def __iter__(self):
        import rasterio
        info = torch.utils.data.get_worker_info()
        n, k0, k1 = len(self.tiles), 0, len(self.tiles)
        if info is not None:                                              # contiguous share per worker
            k0, k1 = n * info.id // info.num_workers, n * (info.id + 1) // info.num_workers
        if info is not None: torch.set_num_threads(1)              # 1 thread per worker: no oversubscription
        from contextlib import ExitStack
        with rasterio.Env(GDAL_CACHEMAX = self.gdal_cache_mb * 1024 * 1024, **REMOTE_ENV), rasterio.open(self.path) as src, ExitStack() as stack:
            nb_open = self._neighbour_opener(stack)
            for k in range(k0, k1):
                yield self._item(src, k, nb_open)


class MultiFileWindowed(torch.utils.data.IterableDataset):
    """
    Several AEF files through ONE DataLoader, so its workers live for the whole job instead of being
    started again for every file. A worker that has finished its share of file i moves straight on to
    file i + 1 while the others finish file i, so the GPU does not wait for each file's first batch.

    Each file is tiled exactly as InferenceDatasetWindowed (same tiles, same contiguous share per worker,
    same reads), so predictions are identical. Items are InferenceDatasetWindowed items plus the file
    index (collate with inference_aef.collate_tiles_multi).

    wait_for_inputs: seconds a worker waits for a file to appear (download-ahead writes it atomically).
    """

    def __init__(self, paths, patch_size, pred_crop, lut, factor = 5, stitch = 'crop', gdal_cache_mb = 1024,
                 skip_nodata = True, raw = False, wait_for_inputs = 0, neighbours = None):
        super().__init__()
        self.paths, self.wait = [str(p) for p in paths], wait_for_inputs
        # neighbours: one {(dr, dc): path} per file (deployment/), already checked by the caller
        self.neighbours = list(neighbours) if neighbours is not None else [None] * len(self.paths)
        assert len(self.neighbours) == len(self.paths)
        self.kw = dict(patch_size = patch_size, pred_crop = pred_crop, lut = lut, factor = factor, stitch = stitch,
                       gdal_cache_mb = gdal_cache_mb, skip_nodata = skip_nodata, raw = raw)

    def __iter__(self):
        import os, time
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        for i, path in enumerate(self.paths):
            t_w = time.time()
            while self.wait and not os.path.isfile(path):
                if time.time() - t_w > self.wait: raise TimeoutError(f'{path} did not appear within {self.wait} s')
                time.sleep(2)
            ds = InferenceDatasetWindowed(path, **self.kw, neighbours = self.neighbours[i], check = False)
            n = len(ds.tiles)
            ds.tiles = ds.tiles[n * wid // nw : n * (wid + 1) // nw]      # this worker's contiguous share
            if not ds.tiles: continue
            for item in _single_worker_iter(ds):
                yield item + (i,)


def _single_worker_iter(ds):
    """Iterate all of ds.tiles in this process (InferenceDatasetWindowed.__iter__ would split them again)."""
    import rasterio
    if torch.utils.data.get_worker_info() is not None: torch.set_num_threads(1)   # 1 thread per worker
    from contextlib import ExitStack
    with rasterio.Env(GDAL_CACHEMAX = ds.gdal_cache_mb * 1024 * 1024, **REMOTE_ENV), rasterio.open(ds.path) as src, ExitStack() as stack:
        nb_open = ds._neighbour_opener(stack)
        for k in range(len(ds.tiles)):
            yield ds._item(src, k, nb_open)
