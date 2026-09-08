# SylvaSeg3D

**A transferable 3D deep learning framework for individual tree segmentation across complex forest scenes.**

SylvaSeg3D is a transferable 3D deep learning framework for individual tree
segmentation. It guides instance queries to cover individual trees, aggregates
point features according to relative crown geometry, and strengthens the
separation of neighbouring instances. These designs support segmentation across
forest scenes with multi-layered structure, high canopy closure and varied crown
morphology.

## Architecture

![SylvaSeg3D overview](docs/figs/overview.png)

Given an input point cloud, cylinder sampling and voxelisation produce a sparse
voxel representation, and a 3D sparse-convolutional U-Net (MinkowskiEngine)
extracts voxel features. Three forest-aware components then organise query
generation, decoding and refinement:

### Tri-Aware Query Selection (TAQS)

Filters voxels by semantics and fuses instance embeddings with centre offsets
into a unified sampling space, so that a compact set of instance queries covers
real tree instances (including understory and weakly visible trees) before
decoding.

![TAQS](docs/figs/taqs.png)

### Dual-Coordinate Attention Block (DCAB)

Introduces dual-coordinate (Cartesian + cylindrical) relative geometry into
masked cross-attention as an additive, per-query bias, letting each query
aggregate voxel features according to crown structure rather than feature
similarity alone.

![DCAB](docs/figs/dcab.png)

### Discriminability-Amplified Feed-Forward Network (DA-FFN)

Uses statistics across queries to identify the channels that distinguish tree
instances, amplifying differences between neighbouring queries to avoid instance
merging in dense canopies.

![DA-FFN](docs/figs/da_ffn.png)

After six decoder layers, the refined queries predict instance masks and
confidence scores, and score-based non-maximum suppression yields the final
individual-tree instances. The trained model is extended to landscape-scale
segmentation through per-tile inference and cross-tile instance merging.

## Repository structure

```
SylvaSeg3D/
├── README.md
├── LICENSE                # Apache-2.0
├── NOTICE                 # derivation from ForestFormer3D / OneFormer3D
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── docs/
│   ├── installation.md
│   └── figs/              # architecture figures used in this README
├── data/
│   └── README.md          # data is released on Zenodo, not in this repo
└── code/
    ├── configs/
    │   └── config.py      # the final model configuration (self-contained)
    ├── oneformer3d/       # model, datasets, transforms, criterions, metrics
    └── tools/
        ├── train.py
        └── test.py
```

## Installation

See [docs/installation.md](docs/installation.md). In short: install PyTorch
(matching your CUDA), the OpenMMLab stack (`mmengine`, `mmcv`, `mmdet`,
`mmdet3d`), the sparse-conv / point-cloud extensions (`spconv`,
`MinkowskiEngine`, `torch-scatter`, `torch-cluster`, `torch-points-kernels`),
then `pip install -r requirements.txt`.

## Data

**PanTree** integrates public aerial LiDAR datasets with point-level instance
annotations and six newly collected UAV laser scanning (ULS) plots from Hainan
Bawangling. The new Hainan component and the landscape-scale inference results
are released on Zenodo (see [data/README.md](data/README.md)). The public
components of PanTree remain available from their original sources and are not
redistributed in the Hainan record.

Published datasets:

- Hainan Bawangling component of PanTree: [10.5281/zenodo.22315895](https://doi.org/10.5281/zenodo.22315895)
- Landscape-scale individual-tree segmentation results: [10.5281/zenodo.22317088](https://doi.org/10.5281/zenodo.22317088)

The Hainan component comprises six 100 m × 100 m plots with 5,281,405
points and reference labels for 1,025 individual trees. Across the six plots,
the mean stem density is 170.8 stems/ha and the mean point density is
88.0 pts/m².

## Usage

All commands are run from inside `code/` so that the custom `oneformer3d`
package is importable:

```bash
cd code
export PYTHONPATH=$PWD:$PYTHONPATH
```

### Train

```bash
python tools/train.py configs/config.py --work-dir work_dirs/sylvaseg3d
```

### Inference + evaluation

```bash
python tools/test.py configs/config.py work_dirs/sylvaseg3d/best_all_f1_50.pth
```

W&B logging is configured in `config.py` (offline mode). Set your own entity via
`export WANDB_ENTITY=<your-entity>` and `wandb login` for online logging.

## Results

On the PanTree test set SylvaSeg3D reached an F1 of 87.2%, surpassing the
strongest comparison method by 7.5 percentage points, and attained an understory
F1 of 83.1% in the multilayered NIBIO2 plots. Deployed over 170 ha at Hainan
Bawangling, it mapped 29,913 trees. See the paper for full tables.

## Citation

If you use this code or data, please cite the paper (see `CITATION.cff`):

> Haili Wu, Xiang Zhou, Tingting Lv, Zui Tao, Hongming Zhang,
> Houyu Liang. *SylvaSeg3D: A transferable 3D deep learning framework for individual tree
> segmentation across complex forest scenes.*

## License

Released under the [Apache License 2.0](LICENSE). This project is derived from
[ForestFormer3D](https://github.com/SmartForest-no/ForestFormer3D) and
[OneFormer3D](https://github.com/oneformer3d/oneformer3d); see [NOTICE](NOTICE)
and each upstream project for their respective license terms.

## Acknowledgements

- [ForestFormer3D](https://github.com/SmartForest-no/ForestFormer3D)
- [OneFormer3D](https://github.com/oneformer3d/oneformer3d)
- [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)
