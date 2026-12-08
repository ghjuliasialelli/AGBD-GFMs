# Pretrained encoder weights: sources, licences, citations

The benchmark uses the published weights of 11 geospatial foundation models, without modification.
These models are not ours; please cite the original papers (listed below) for any encoder you use.
The +SAR runs (`croma_joint`, `dofa_joint`, `terramind_tiny`) use the same files as their optical
counterparts.

PANGAEA downloads most of these weights automatically. The data record (`encoder_weights/`) also
contains the files we used for the 8 encoders whose licence allows redistribution;
`python data/install_record.py <record> --pangaea_dir <fork>` puts them in the fork's
`pretrained_models/`. GFM-Swin and RemoteCLIP have to be downloaded from their authors.

| Encoder | File | Weights licence | Source |
|---|---|---|---|
| `croma_optical` | `CROMA_large.pt` | MIT | [huggingface.co/antofuller/CROMA](https://huggingface.co/antofuller/CROMA) |
| `dofa_optical` | `DOFA_ViT_base_e100.pth` | CC-BY-4.0 | [huggingface.co/XShadow/DOFA](https://huggingface.co/XShadow/DOFA) |
| `prithvi` | `Prithvi_100M.pt` | Apache-2.0 | [huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-100M) |
| `prithvi2_100m` | `Prithvi_EO_V2_100M_TL.pt` | Apache-2.0 | [huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL) |
| `remoteclip` | `RemoteCLIP-ViT-B-32.pt` | not stated | [huggingface.co/chendelong/RemoteCLIP](https://huggingface.co/chendelong/RemoteCLIP) |
| `scalemae` | `scalemae-vitlarge-800.pth` | CC-BY-NC-4.0 (non-commercial) | [github.com/bair-climate-initiative/scale-mae](https://github.com/bair-climate-initiative/scale-mae) |
| `spectralgpt` | `SpectralGPT+.pth` | CC-BY-4.0 | [zenodo.org/records/8412455](https://zenodo.org/records/8412455) |
| `ssl4eo_moco` | `B13_vits16_moco_0099.pth` | CC-BY-4.0 | [github.com/zhu-xlab/SSL4EO-S12](https://github.com/zhu-xlab/SSL4EO-S12) |
| `terramind_optical_tiny` | `TerraMind_v1_tiny.pt` | Apache-2.0 | [huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny) |
| `gfmswin` | `gfm.pth` | not stated | [github.com/mmendiet/GFM](https://github.com/mmendiet/GFM) (weights on OneDrive) |
| `satlasnet_si` | none (downloaded by `satlaspretrain_models` at runtime) | ODC-BY | [github.com/allenai/satlaspretrain_models](https://github.com/allenai/satlaspretrain_models) |

Licences checked on 2026-07-17.

Notes:
- The licence of the weights can differ from the licence of the code. SSL4EO-S12 releases its
  weights under CC-BY-4.0 and SatlasNet under ODC-BY, while their code is Apache-2.0.
- The Scale-MAE weights are CC-BY-NC-4.0 (non-commercial).
- GFM-Swin and RemoteCLIP do not state a licence for their weights (only for their code). We
  therefore do not redistribute these weights, nor our PANGAEA runs that use them.
- GFM-Swin asks users to also cite the datasets that make up GeoPile (references 9, 29, 33, 35 and
  48 of the GFM paper).

## Papers to cite

- CROMA: Fuller et al., *CROMA: Remote Sensing Representations with Contrastive Radar-Optical Masked Autoencoders*, NeurIPS 2023.
- DOFA: Xiong et al., *Neural Plasticity-Inspired Multimodal Foundation Model for Earth Observation*.
- Prithvi: Jakubik et al., *Foundation Models for Generalist Geospatial Artificial Intelligence* (and Prithvi-EO-2.0 for the v2 model).
- RemoteCLIP: Liu et al., *RemoteCLIP: A Vision Language Foundation Model for Remote Sensing*.
- Scale-MAE: Reed et al., *Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning*, ICCV 2023.
- SpectralGPT: Hong et al., *SpectralGPT: Spectral Remote Sensing Foundation Model*, IEEE TPAMI.
- SSL4EO-S12: Wang et al., *SSL4EO-S12: A Large-Scale Multi-Modal, Multi-Temporal Dataset for Self-Supervised Learning in Earth Observation*.
- TerraMind: Jakubik et al., *TerraMind: Large-Scale Generative Multimodality for Earth Observation*.
- GFM-Swin: Mendieta et al., *Towards Geospatial Foundation Models via Continual Pretraining*, ICCV 2023.
- SatlasNet: Bastani et al., *SatlasPretrain: A Large-Scale Dataset for Remote Sensing Image Understanding*, ICCV 2023.
- PANGAEA: Marsocci et al., *PANGAEA: A Global and Inclusive Benchmark for Geospatial Foundation Models*.
