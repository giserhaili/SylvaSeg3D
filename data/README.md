# Data

The point-cloud datasets and landscape-scale inference results used by this
project are **not stored in this repository**. The newly collected Hainan
Bawangling component of PanTree and the landscape-scale results are released
separately on Zenodo:

- Hainan Bawangling component of PanTree: **DOI: [10.5281/zenodo.20730220](https://doi.org/10.5281/zenodo.20730220)**
- Landscape-scale individual-tree segmentation results: **DOI: [10.5281/zenodo.20730222](https://doi.org/10.5281/zenodo.20730222)**

The Hainan component contains six 100 m $\times$ 100 m ULS plots acquired in
tropical montane forest. The plots contain 5,281,405 points and point-level
reference labels for 1,025 individual trees. Their mean stem density is
170.8 stems/ha, and their mean point density is 88.0 pts/m$^2$.

| Plot | Points | Reference trees | Stem density (stems/ha) | Point density (pts/m$^2$) |
|---|---:|---:|---:|---:|
| Region 1 | 799,994 | 179 | 179.0 | 80.0 |
| Region 2 | 1,061,810 | 221 | 221.0 | 106.2 |
| Region 3 | 1,055,505 | 156 | 156.0 | 105.6 |
| Region 4 | 473,216 | 126 | 126.0 | 47.3 |
| Region 5 | 1,703,187 | 226 | 226.0 | 170.3 |
| Region 6 | 187,693 | 117 | 117.0 | 18.8 |

The remaining public components of PanTree are available from their original
sources and are not redistributed in the Hainan Zenodo record.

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

The released Hainan PLY files contain `x`, `y`, `z`, `red`, `green`, `blue`,
`gt_tree_id` and `pred_tree_id`. Positive `gt_tree_id` values identify reference
tree instances, and positive `pred_tree_id` values identify predicted instances;
`-1` denotes points not assigned to an instance. See the Zenodo record for the
full data description.
