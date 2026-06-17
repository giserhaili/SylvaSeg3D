from os import path as osp
from pathlib import Path
import numpy as np
import random
import mmengine

from mmdet3d.datasets.scannet_dataset import ScanNetSegDataset, ScanNetDataset
from mmdet3d.datasets.det3d_dataset import Det3DDataset
from mmdet3d.registry import DATASETS


@DATASETS.register_module()
class PanTreeSegDataset_(ScanNetDataset):
    """We just add super_pts_path."""
    METAINFO = {
        'classes':
        ('ground','wood','leaf'),
        'palette': [[0, 255, 0],[0, 0, 255], [0, 255, 255]],
        'seg_valid_class_ids':
        (0, 1, 2),
        'seg_all_class_ids':
        (0, 1, 2)  # possibly with 'stair' class
    }

    def __init__(
        self,
        platform_map_path=None,
        require_platform_map=False,
        **kwargs,
    ):
        self._platform_map_path = platform_map_path
        self.require_platform_map = require_platform_map
        self.platform_map = {}
        self._load_platform_map(data_root=kwargs.get('data_root'))
        super().__init__(**kwargs)

    def _load_platform_map(self, data_root=None):
        platform_map_path = self._platform_map_path
        if platform_map_path is None:
            if data_root is None:
                if self.require_platform_map:
                    raise ValueError(
                        'data_root is required to resolve the default platform map path'
                    )
                return
            platform_map_path = osp.join(data_root, 'meta_data', 'platform_map.txt')
        self._platform_map_path = platform_map_path

        if not osp.isfile(platform_map_path):
            if self.require_platform_map:
                raise FileNotFoundError(
                    f'platform map not found: {platform_map_path}'
                )
            return

        for line in mmengine.list_from_file(platform_map_path):
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                continue
            parts = stripped.split()
            if len(parts) != 2:
                raise ValueError(
                    f'invalid platform map line {line!r} in {platform_map_path}'
                )
            sample_id, platform = parts
            if platform not in {'ALS', 'ULS'}:
                raise ValueError(
                    f'platform must be ALS or ULS, got {platform!r} for {sample_id!r}'
                )
            self.platform_map[sample_id] = platform

    def get_scene_idxs(self, *args, **kwargs):
        """Compute scene_idxs for data sampling."""
        return np.arange(len(self)).astype(np.int32)

    def parse_data_info(self, info: dict) -> dict:
        """Process the raw data info.

        Args:
            info (dict): Raw info dict.

        Returns:
            dict: Has `ann_info` in training stage. And
            all path has been converted to absolute path.
        """
        if 'axis_align_matrix' in info:
            info['axis_align_matrix'] = np.array(info['axis_align_matrix'])
        else:
            info['axis_align_matrix'] = np.eye(4, dtype=np.float32)
        if 'pts_instance_mask_path' in info:
            info['pts_instance_mask_path'] = osp.join(
                self.data_prefix.get('pts_instance_mask', ''),
                info['pts_instance_mask_path'])
        if 'pts_semantic_mask_path' in info:
            info['pts_semantic_mask_path'] = osp.join(
                self.data_prefix.get('pts_semantic_mask', ''),
                info['pts_semantic_mask_path'])

        info = Det3DDataset.parse_data_info(self, info)
        info['seg_label_mapping'] = self.seg_label_mapping
        lidar_path = info.get('lidar_path')
        if lidar_path is None:
            lidar_path = info.get('lidar_points', {}).get('lidar_path')
            if lidar_path is not None:
                info['lidar_path'] = lidar_path
        if lidar_path is not None:
            sample_id = Path(lidar_path).stem
            info.setdefault('sample_idx', sample_id)
            if sample_id in self.platform_map:
                info['platform'] = self.platform_map[sample_id]
            elif self.require_platform_map:
                raise KeyError(
                    f'platform label missing for sample {sample_id!r} '
                    f'in {self._platform_map_path}'
                )

        return info
