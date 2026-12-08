# Comparison with AGBRef and ESA CCI Biomass

Scripts behind the AGBRef comparison of the paper (figure and table). The figures are drawn by
`plotting/helper/plot_agbref.py` and `plotting/helper/plot_agbref_density_h3.py`.

| script | description |
|---|---|
| `make_agbref_polygons.py` | builds `AGBRef.geojson` and `AGBref.gpkg` from the AGBRef `.Rdata` file: one 0.1° cell per plot, plus a 1 km margin |
| `comparison.py` | computes the mean of our predictions and of ESA CCI over each plot, and the metrics |
| `recompute_configs.py` | prints the metrics of the three settings of the paper (all plots, plots within 1500 km of the AGBD regions, with Japan), from the cached results |
| `exploration.ipynb` | first exploration of the AGBRef `.Rdata` file |

The inputs are in the data record, under `figure_inputs/agbref/`: the AGBRef files, the AGBD regions
(`AOIs.geojson`), the Sentinel-2 tile index, and the cached results of `comparison.py`
(`comparison_results.npz` and the CSVs).

With the cached results, no raster is needed. To recompute them, you need the prediction rasters
and the ESA CCI crops (made with `data/cci/`), at `AGBD_PREDICTIONS` and `AGBD_CCI_DIR` (see `config.sh`).

`comparison.py` writes its outputs to `results/` and `plots/`. If `results/` contains a cache, the
scripts use it instead of the one from the data record.
