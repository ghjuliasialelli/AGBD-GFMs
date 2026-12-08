# AGBD-Lite

ℹ️ This repository contains the scripts used to generate the AGBD-Lite dataset, a subset of the [AGBD dataset](https://huggingface.co/datasets/prs-eth/AGBD). 


### 🧬 Structure
|_ `/helper` : a stand-alone starter kit for AGBD-Lite (dataset class, example notebook, comparison plots against the supervised baseline); see its README.  
|_ `/hf` : the dataset card published as [`prs-eth/AGBD-Lite`](https://huggingface.co/datasets/prs-eth/AGBD-Lite).  
|_ `/indices` : folder containing the indices that were selected for sub-sampling from the AGBD dataset, for each region and year.   
|_ `compute_statistics.py` : script that computes the statistics on the AGBD-Lite train dataset, `AGBD-Lite-statistics.pkl`.  
|_ `exploration.ipynb` : notebook to generate the `regional_distributions.pkl` and `tile_per_region.pkl` files.  
|_ `features.json` : describes the features we want to keep in the AGBD-Lite dataset.   
|_ `find_indices.py` : script that selects a subset of indices of the AGBD Dataset.  
|_ `gen_subsample.py` : script that actually performs the subsampling of the AGBD Dataset into an AGBD-Lite version.  
|_ `get_mapping_lite_to_og.py` : script that maps each AGBD-Lite index to its AGBD index (`mapping_lite_to_og.pkl`).  
|_ `gen_multitemporal.py` : script that builds AGBD-MT Lite, the multi-temporal version (three Sentinel-2 dates per footprint).  
|_ `validate_multitemporal.py` : checks a built multi-temporal split against the parent AGBD data, over every sample.  
|_ `audit_s2_products.py` : per-product cloud audit of the Sentinel-2 archive (`scl_audit.csv`), used to pick the multi-temporal dates.

And accompanying files:
* `regional_distributions.pkl` : file containing the reference distributions (in the AGBD dataset) for all regions.
* `tile_to_file.pkl` : file containing a mapping from each S2 tile to the AGBD `.h5` file it is contained in.
* `tile_to_region.pkl` : file containing a mapping from S2 tiles to regions, represented as numbers, ordered alphabetically.
* `tiles_per_region.pkl` : file containing a list of S2 tiles for each region.


### ⬇️ Accessing the data
You can download the necessary files on Zenodo. They include:
* `AGBD-Lite_<mode>.h5` with `mode` $\in \{train, test, val \}$ : the AGBD-Lite dataset.
* `AGBD-Lite-statistics.pkl` : the statistics computed on `AGBD-Lite_train.h5`.
* `supervised_test_results.h5` : a file containing the predictions of our supervised model on the test dataset.
* `/supervised_weights` : a folder containing the trained weights of supervised model.
