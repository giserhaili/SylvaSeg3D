# Data

The point-cloud datasets and large-scale inference results used by this project
are **not stored in this repository**. They are released separately on Zenodo:

- Annotated tree point clouds (Hainan): **DOI: TODO**
- Large-map application results: **DOI: TODO**

## Expected layout

After downloading, place the prepared data so the config can find it (paths are
relative to `code/`):

```
code/
└── data/
    ├── PanTree/               # training / validation / test set
    │   ├── points/
    │   ├── instance_mask/
    │   ├── semantic_mask/
    │   ├── pantree_oneformer3d_infos_train.pkl
    │   ├── pantree_oneformer3d_infos_val.pkl
    │   └── pantree_oneformer3d_infos_test.pkl
    └── PanTree_map/           # large-map inference inputs (optional)
```

The raw annotated PLY files contain per-point fields including `x, y, z`, RGB,
LiDAR attributes, and a `Tree_ID` field used as the instance label. See the
Zenodo record for the full data card and preprocessing description.
