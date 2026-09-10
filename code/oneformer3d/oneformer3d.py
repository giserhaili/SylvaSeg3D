import torch
import torch.nn.functional as F
import spconv.pytorch as spconv
from torch_scatter import scatter_mean, scatter_add
import MinkowskiEngine as ME

from mmdet3d.registry import MODELS
from mmdet3d.structures import PointData
from mmdet3d.models import Base3DDetector
from .mask_matrix_nms import mask_matrix_nms
from .qps_modules import QueryPointSelector, build_centroid_offset_targets
from .qps_diagnostics import (
    build_region_qps_diagnostics, build_scene_small_tree_profile,
    maybe_build_qps_diagnostic_recorder)
import open3d as o3d
import os
import csv
import numpy as np
from tools.base_modules import Seq, MLP, FastBatchNorm1d
from .panoptic_losses import discriminative_loss, offset_loss
from torch_cluster import fps
import re
import math
import collections
import warnings
import traceback

# This is the full refactored version using ThreadPoolExecutor for parallel region inference
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors
from plyfile import PlyData, PlyElement

import contextlib, time

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, u):
        if self.parent[u] != u:
            self.parent[u] = self.find(self.parent[u])
        return self.parent[u]

    def union(self, u, v):
        root_u = self.find(u)
        root_v = self.find(v)
        if root_u != root_v:
            if self.rank[root_u] > self.rank[root_v]:
                self.parent[root_v] = root_u
            elif self.rank[root_u] < self.rank[root_v]:
                self.parent[root_u] = root_v
            else:
                self.parent[root_v] = root_u
                self.rank[root_u] += 1

@MODELS.register_module()
class SylvaSeg3DOneFormer3D_XAwarequery(Base3DDetector):
    r"""FOR-instance dataset.

    Args:
        in_channels (int): Number of input channels.
        num_channels (int): Number of output channels.
        voxel_size (float): Voxel size.
        num_classes (int): Number of classes.
        min_spatial_shape (int): Minimal shape for spconv tensor.
        query_thr (float): We select >= query_thr * n_queries queries
            for training and all n_queries for testing.
        backbone (ConfigDict): Config dict of the backbone.
        decoder (ConfigDict): Config dict of the decoder.
        criterion (ConfigDict): Config dict of the criterion.
        train_cfg (dict, optional): Config dict of training hyper-parameters.
            Defaults to None.
        test_cfg (dict, optional): Config dict of test hyper-parameters.
            Defaults to None.
        data_preprocessor (dict or ConfigDict, optional): The pre-process
            config of :class:`BaseDataPreprocessor`.  it usually includes,
                ``pad_size_divisor``, ``pad_value``, ``mean`` and ``std``.
        init_cfg (dict or ConfigDict, optional): the config to control the
            initialization. Defaults to None.
    """

    def __init__(self,
                 in_channels,
                 num_channels,
                 voxel_size,
                 num_classes,
                 min_spatial_shape,
                 stuff_classes,
                 thing_cls,
                 query_point_num=200,
                 backbone=None,
                 decoder=None,
                 criterion=None,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 init_cfg=None,
                 prepare_epoch=None,
                 #prepare_epoch2=None,
                 radius = 16,
                 score_th = 0.4,
                 chunk = 20_000,
                 output_path = None,
                 qps_ogrd_alpha=0.1,
                 # Legacy no-op args kept only for old config compatibility.
                 pdnorm_enabled=False,
                 pdnorm_conditions=("ALS", "ULS"),
                 pdnorm_context_channels=256,
                 pdnorm_decouple=True,
                 pdnorm_adaptive=True,
                 offset_loss_weight=1.0):
        super(Base3DDetector, self).__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.unet = MODELS.build(backbone)
        self.decoder = MODELS.build(decoder)
        self.criterion = MODELS.build(criterion)
        self.voxel_size = voxel_size
        self.num_classes = num_classes
        self.min_spatial_shape = min_spatial_shape
        self.stuff_classes = stuff_classes
        self.thing_cls = thing_cls
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.prepare_epoch = prepare_epoch
        #self.prepare_epoch2 = prepare_epoch2
        self._init_layers(in_channels, num_channels)
        self.Embed = Seq().append(MLP([num_channels, num_channels], bias=False))
        self.Embed.append(torch.nn.Linear(num_channels, 5))
        self.query_point_num = query_point_num
        self.radius = radius
        self.score_th = score_th
        self.chunk = chunk
        self.output_path = output_path
        self.offset_loss_weight = offset_loss_weight
        self.query_selector = QueryPointSelector(
            query_point_num=query_point_num,
            ogrd_alpha=qps_ogrd_alpha)
        self.BiSemantic = (
            Seq()  
            .append(MLP([num_channels, num_channels], bias=False))  
            .append(torch.nn.Linear(num_channels, 2))  
            .append(torch.nn.LogSoftmax(dim=-1))  
        )
        self.Offset = Seq().append(MLP([num_channels, num_channels], bias=False))
        self.Offset.append(torch.nn.Linear(num_channels, 3))
    
    def _init_layers(self, in_channels, num_channels):
        self.input_conv = spconv.SparseSequential(
            spconv.SubMConv3d(
                in_channels,
                num_channels,
                kernel_size=3,
                padding=1,
                bias=False,
                indice_key='subm1'))
        out_bn = torch.nn.BatchNorm1d(num_channels, eps=1e-4, momentum=0.1)
        self.output_layer = spconv.SparseSequential(
            out_bn, torch.nn.ReLU(inplace=True))

    @contextlib.contextmanager
    def _pdnorm_context(self, batch_data_samples):
        yield

    def _decoder_requires_query_geometry(self):
        return bool(getattr(self.decoder, 'requires_query_geometry', False))

    def _extract_feat_for_decoder(self, x, need_query_geometry=None):
        if need_query_geometry is None:
            need_query_geometry = self._decoder_requires_query_geometry()
        if need_query_geometry:
            return self.extract_feat(x, return_xyz=True)
        return self.extract_feat(x), None

    def _run_decoder(self, x, queries, source_xyzs=None, query_xyzs=None):
        if self._decoder_requires_query_geometry():
            return self.decoder(
                x,
                queries,
                source_xyzs=source_xyzs,
                query_xyzs=query_xyzs)
        return self.decoder(x, queries)

    def _collect_da_ffn_inference_diagnostics(self):
        ffn_layers = getattr(self.decoder, 'ffn_layers', None)
        if ffn_layers is None:
            return {'available': False, 'layers': []}

        layers = []
        for layer_idx, layer in enumerate(ffn_layers):
            stats = getattr(layer, 'last_inference_stats', None)
            if not stats:
                continue
            for batch_idx, stat in enumerate(stats):
                if not stat:
                    continue
                item = dict(stat)
                item['layer_index'] = int(layer_idx)
                item['batch_index'] = int(batch_idx)
                layers.append(item)
        return {'available': bool(layers), 'layers': layers}

    @staticmethod
    def _to_numpy_1d(values):
        if values is None:
            return np.empty((0,), dtype=np.float32)
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        if values.size == 0:
            return np.empty((0,), dtype=np.float32)
        return values.reshape(-1)

    @staticmethod
    def _score_by_query_index(indices, scores):
        idx_np = SylvaSeg3DOneFormer3D_XAwarequery._to_numpy_1d(
            indices).astype(np.int64, copy=False)
        score_np = SylvaSeg3DOneFormer3D_XAwarequery._to_numpy_1d(
            scores).astype(np.float64, copy=False)
        n = min(idx_np.shape[0], score_np.shape[0])
        return {int(idx_np[i]): float(score_np[i]) for i in range(n)}

    @staticmethod
    def _region_center_value(region, axis):
        value = region[axis]
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        return float(value)

    @staticmethod
    def _selected_voxels_to_raw_indices(
            selected_indices, inverse_mapping, pc3_indices):
        if selected_indices.numel() == 0:
            return torch.empty(
                (0,), dtype=torch.long, device=selected_indices.device)

        device = selected_indices.device
        selected = selected_indices.detach().to(device=device, dtype=torch.long)
        inv = inverse_mapping.detach().to(device=device, dtype=torch.long)
        pc3_raw = pc3_indices.detach().to(device=device, dtype=torch.long)

        raw_indices = torch.full(
            (selected.numel(),), -1, dtype=torch.long, device=device)
        if inv.numel() == 0:
            return raw_indices

        max_selected = int(selected.max().item()) if selected.numel() else -1
        max_inv = int(inv.max().item()) if inv.numel() else -1
        num_voxels = max(max_selected, max_inv) + 1
        if num_voxels <= 0:
            return raw_indices

        sentinel = inv.numel()
        point_pos = torch.arange(inv.numel(), dtype=torch.long, device=device)
        representative_pos = torch.full(
            (num_voxels,), sentinel, dtype=torch.long, device=device)

        try:
            representative_pos.scatter_reduce_(
                0, inv, point_pos, reduce='amin', include_self=True)
        except (AttributeError, RuntimeError, TypeError) as exc:
            warnings.warn(
                'scatter_reduce_ fallback triggered in '
                '_selected_voxels_to_raw_indices; using argsort/searchsorted '
                f'path instead ({type(exc).__name__}: {exc}).',
                RuntimeWarning,
                stacklevel=2)
            order = torch.argsort(inv)
            inv_sorted = inv[order]
            pos = torch.searchsorted(inv_sorted, selected)
            in_range = pos < inv_sorted.numel()
            matched = torch.zeros_like(in_range, dtype=torch.bool)
            if in_range.any():
                matched[in_range] = (
                    inv_sorted[pos[in_range]] == selected[in_range])
            matched_pos = torch.where(matched)[0]
            if matched_pos.numel():
                pc3_pos = order[pos[matched]]
                raw_indices[matched_pos] = pc3_raw[pc3_pos]
            return raw_indices

        selected_in_range = (selected >= 0) & (selected < num_voxels)
        selected_pos = torch.where(selected_in_range)[0]
        if selected_pos.numel() == 0:
            return raw_indices
        pc3_pos = representative_pos[selected[selected_pos]]
        matched = pc3_pos != sentinel
        if matched.any():
            raw_indices[selected_pos[matched]] = pc3_raw[pc3_pos[matched]]
        return raw_indices

    def _build_query_coord_records(
            self,
            scene_name,
            lidar_path,
            region_idx,
            region,
            original_points,
            pc3_indices,
            inverse_mapping,
            selected_indices,
            decoder_retained_indices,
            external_retained_indices,
            decoder_scores,
            external_scores):
        if selected_indices.numel() == 0:
            return []

        raw_indices = self._selected_voxels_to_raw_indices(
            selected_indices, inverse_mapping, pc3_indices)
        valid_raw = raw_indices >= 0
        xyz = torch.full(
            (selected_indices.numel(), 3),
            float('nan'),
            dtype=torch.float32,
            device=selected_indices.device)
        if valid_raw.any():
            raw_on_points_device = raw_indices[valid_raw].to(
                original_points.device)
            xyz[valid_raw] = original_points[
                raw_on_points_device, :3].detach().to(
                    selected_indices.device, dtype=torch.float32)

        selected_np = selected_indices.detach().cpu().numpy().astype(np.int64)
        raw_np = raw_indices.detach().cpu().numpy().astype(np.int64)
        xyz_np = xyz.detach().cpu().numpy()
        decoder_score_map = self._score_by_query_index(
            decoder_retained_indices, decoder_scores)
        external_score_map = self._score_by_query_index(
            external_retained_indices, external_scores)
        decoder_set = set(
            self._to_numpy_1d(decoder_retained_indices).astype(
                np.int64, copy=False).tolist())
        external_set = set(
            self._to_numpy_1d(external_retained_indices).astype(
                np.int64, copy=False).tolist())
        center_x = self._region_center_value(region, 0)
        center_y = self._region_center_value(region, 1)
        coord_scope = os.environ.get(
            'FF3D_QUERY_COORD_SCOPE', 'external').lower()

        records = []
        for query_rank, voxel_idx in enumerate(selected_np.tolist()):
            voxel_idx = int(voxel_idx)
            if coord_scope == 'external' and voxel_idx not in external_set:
                continue
            if coord_scope == 'decoder' and voxel_idx not in decoder_set:
                continue
            records.append({
                'scene_name': scene_name,
                'lidar_path': lidar_path,
                'region_idx': int(region_idx),
                'region_center_x': center_x,
                'region_center_y': center_y,
                'query_rank': int(query_rank),
                'voxel_idx': voxel_idx,
                'raw_point_idx': int(raw_np[query_rank]),
                'x': float(xyz_np[query_rank, 0]),
                'y': float(xyz_np[query_rank, 1]),
                'z': float(xyz_np[query_rank, 2]),
                'decoder_retained': int(voxel_idx in decoder_set),
                'external_retained': int(voxel_idx in external_set),
                'decoder_score': decoder_score_map.get(voxel_idx, np.nan),
                'external_score': external_score_map.get(voxel_idx, np.nan),
            })
        return records

    @staticmethod
    def _resolve_query_coord_dir(output_path):
        query_coord_dir = os.environ.get('FF3D_QUERY_COORD_DIR', '')
        if query_coord_dir:
            if os.path.isabs(query_coord_dir):
                return query_coord_dir
            return os.path.join(output_path, query_coord_dir)
        qps_diag_dir = os.environ.get('FF3D_QPS_DIAG_DIR', '')
        if qps_diag_dir:
            return os.path.join(qps_diag_dir, 'query_coords')
        return os.path.join(output_path, 'qps_diag', 'query_coords')

    def _save_scene_query_coord_records(
            self, output_path, scene_name, records):
        query_coord_dir = self._resolve_query_coord_dir(output_path)
        os.makedirs(query_coord_dir, exist_ok=True)
        csv_path = os.path.join(
            query_coord_dir, f'{scene_name}_pred_query_coords.csv')
        npz_path = os.path.join(
            query_coord_dir, f'{scene_name}_pred_query_coords.npz')

        fieldnames = [
            'scene_name', 'lidar_path', 'region_idx',
            'region_center_x', 'region_center_y', 'query_rank',
            'voxel_idx', 'raw_point_idx', 'x', 'y', 'z',
            'decoder_retained', 'external_retained',
            'decoder_score', 'external_score',
        ]
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                writer.writerow(record)

        def array_for(name, dtype):
            return np.asarray(
                [record[name] for record in records], dtype=dtype)

        if records:
            xyz = np.stack([
                array_for('x', np.float32),
                array_for('y', np.float32),
                array_for('z', np.float32),
            ], axis=1)
            np.savez_compressed(
                npz_path,
                scene_name=np.asarray(scene_name),
                region_idx=array_for('region_idx', np.int32),
                region_center_xy=np.stack([
                    array_for('region_center_x', np.float32),
                    array_for('region_center_y', np.float32),
                ], axis=1),
                query_rank=array_for('query_rank', np.int32),
                voxel_idx=array_for('voxel_idx', np.int64),
                raw_point_idx=array_for('raw_point_idx', np.int64),
                xyz=xyz,
                decoder_retained=array_for('decoder_retained', np.bool_),
                external_retained=array_for('external_retained', np.bool_),
                decoder_score=array_for('decoder_score', np.float32),
                external_score=array_for('external_score', np.float32))
        else:
            np.savez_compressed(
                npz_path,
                scene_name=np.asarray(scene_name),
                region_idx=np.empty((0,), dtype=np.int32),
                region_center_xy=np.empty((0, 2), dtype=np.float32),
                query_rank=np.empty((0,), dtype=np.int32),
                voxel_idx=np.empty((0,), dtype=np.int64),
                raw_point_idx=np.empty((0,), dtype=np.int64),
                xyz=np.empty((0, 3), dtype=np.float32),
                decoder_retained=np.empty((0,), dtype=np.bool_),
                external_retained=np.empty((0,), dtype=np.bool_),
                decoder_score=np.empty((0,), dtype=np.float32),
                external_score=np.empty((0,), dtype=np.float32))
        print(
            f"[FF3D] saved {len(records)} scene-level query coordinates: "
            f"{csv_path}")

    def extract_feat(self, x, return_xyz=False):
        """Extract features from sparse tensor.

        Args:
            x (SparseTensor): Input sparse tensor of shape
                (n_points, in_channels).

        Returns:
            List[Tensor]: of len batch_size,
                each of shape (n_points_i, n_channels).
        """
        x = self.input_conv(x)
        x = self.unet(x)
        if isinstance(x, tuple):
            x = x[0]
        x = self.output_layer(x)
        out = []
        out_xyz = [] if return_xyz else None
        for i in x.indices[:, 0].unique():
            sample_mask = x.indices[:, 0] == i
            out.append(x.features[sample_mask])
            if return_xyz:
                out_xyz.append(
                    x.indices[sample_mask][:, 1:].to(
                        device=x.features.device,
                        dtype=torch.float32) * self.voxel_size)
        if return_xyz:
            return out, out_xyz
        return out

    def collate(self, points, elastic_points=None):
        """Collate batch of points to sparse tensor.

        Args:
            points (List[Tensor]): Batch of points.
            quantization_mode (SparseTensorQuantizationMode): Minkowski
                quantization mode. We use random sample for training
                and unweighted average for inference.

        Returns:
            TensorField: Containing features and coordinates of a
                sparse tensor.
        """
        if elastic_points is None:
            coordinates, features = ME.utils.batch_sparse_collate(
                [((p[:, :3] - p[:, :3].min(0)[0]) / self.voxel_size,
                  torch.hstack((p[:, 3:], p[:, :3] - p[:, :3].mean(0))))
                 for p in points])
        else:
            coordinates, features = ME.utils.batch_sparse_collate(
                [((el_p - el_p.min(0)[0]),
                  torch.hstack((p[:, 3:], p[:, :3] - p[:, :3].mean(0))))
                 for el_p, p in zip(elastic_points, points)])

        spatial_shape = torch.clip(
            coordinates.max(0)[0][1:] + 1, self.min_spatial_shape)
        field = ME.TensorField(features=features, coordinates=coordinates)
        tensor = field.sparse()
        coordinates = tensor.coordinates
        features = tensor.features
        inverse_mapping = field.inverse_mapping(tensor.coordinate_map_key)

        return coordinates, features, inverse_mapping, spatial_shape

    def _forward(*args, **kwargs):
        """Implement abstract method of Base3DDetector."""
        pass

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        """Calculate losses from a batch of inputs dict and data samples.

        Args:
            batch_inputs_dict (dict): The model input dict which include
                `points` key.
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It includes information such as
                `gt_instances_3d` and `gt_sem_seg_3d`.
        Returns:
            dict: A dictionary of loss components.
        """

        current_epoch = kwargs.get('epoch', 0)
        use_stage_two = (
            self.prepare_epoch is not None and current_epoch > self.prepare_epoch)
        need_query_geometry = (
            self._decoder_requires_query_geometry() and use_stage_two)

        with self._pdnorm_context(batch_data_samples):
            coordinates, features, inverse_mapping, spatial_shape = self.collate(
                batch_inputs_dict['points'],
                batch_inputs_dict.get('elastic_coords', None))    
            x = spconv.SparseConvTensor(
                features, coordinates, spatial_shape, len(batch_data_samples))  
            x, source_xyzs = self._extract_feat_for_decoder(
                x, need_query_geometry=need_query_geometry)

            embed_logits = [self.Embed(y) for y in x]
            bi_semantic_logits = [self.BiSemantic(y) for y in x] 
            offset_logits = [self.Offset(y) for y in x]
        
        # Initialize cumulative losses
        total_discriminative_loss = 0
        total_semantic_loss_bi = 0 
        total_offset_norm_loss = 0
        total_offset_dir_loss = 0
        batch_size = len(batch_data_samples)

        for i in range(batch_size):
            # Get voxel indices for the current sample
            voxel_superpoints = inverse_mapping[coordinates[:, 0][inverse_mapping] == i]
            voxel_superpoints = torch.unique(voxel_superpoints, return_inverse=True)[1]
            
            pts_instance_mask = batch_data_samples[i].gt_pts_seg.pts_instance_mask  # Instance labels (per-point)
            instance_mask = batch_data_samples[i].gt_pts_seg.instance_mask  # Boolean mask for foreground points
            sem_mask = batch_data_samples[i].gt_pts_seg.pts_semantic_mask  # Semantic labels (per-point)

            device = pts_instance_mask.device

            # Filter out background points using instance_mask
            valid_instance_mask = instance_mask

            # First, compute voxel_instance_labels using the previously provided method
            voxel_instance_labels = self.get_voxel_instance_labels(
                pts_instance_mask[valid_instance_mask], 
                voxel_superpoints[valid_instance_mask]
            )
            

            #Find the valid voxels containing foreground points
            valid_voxel_indices = torch.unique(voxel_superpoints[valid_instance_mask])  # Unique voxel indices with valid points
            
            # Filter embed_logits based on valid voxels
            filtered_embed_logits = embed_logits[i][valid_voxel_indices]  # Select only the valid voxels
            filtered_offset_logits = offset_logits[i][valid_voxel_indices]
            # Train OGRD (TAQS) parameters with discriminative supervision.
            filtered_embed_logits = self.query_selector.build_ogrd_features(
                filtered_embed_logits, filtered_offset_logits)
        
            # Use voxel_instance_labels for discriminative loss
            batch = torch.full_like(voxel_instance_labels, i)  # Simulating batch index for each voxel
            discriminative_losses = discriminative_loss(
                filtered_embed_logits,  # Using the filtered embedding logits
                voxel_instance_labels,
                batch,
                5
            )

            # Accumulate discriminative loss for this sample
            for loss_name, loss in discriminative_losses.items():
                total_discriminative_loss += loss if loss_name == "ins_loss" else 0

            # Use the precomputed bi_semantic_logits for the current sample
            bi_semantic_logit = bi_semantic_logits[i]

            # Sum the foreground (instance_mask) per voxel and determine whether the voxel is background/foreground
            instance_mask_tensor = torch.from_numpy(instance_mask)
            instance_mask = instance_mask_tensor.to(device)
            voxel_point_counts = scatter_add(torch.ones_like(instance_mask.float()), voxel_superpoints, dim=0)
            foreground_voxel_counts = scatter_add(instance_mask.float(), voxel_superpoints, dim=0)
            
            # If a voxel has more than half foreground points, consider it foreground
            bi_y = (foreground_voxel_counts / voxel_point_counts) > 0.5
            bi_y = bi_y.long()  # Convert to long for loss function compatibility

            # Calculate semantic binary cross-entropy loss over all voxels (background and foreground)
            semantic_loss_bi = torch.nn.functional.nll_loss(
                bi_semantic_logit, bi_y.to(torch.int64)  # Removed ignore_index
            )
            
            # Accumulate semantic loss for the batch
            total_semantic_loss_bi += semantic_loss_bi

            voxel_coords_int = coordinates[coordinates[:, 0] == i][:, 1:].to(
                device=offset_logits[i].device)
            valid_voxel_coords = voxel_coords_int[valid_voxel_indices]
            centroid_offset_labels, fg_mask = build_centroid_offset_targets(
                valid_voxel_coords,
                voxel_instance_labels,
                voxel_size=self.voxel_size)

            offset_pred_i = offset_logits[i][valid_voxel_indices]
            num_fg = int(fg_mask.sum().item())
            if num_fg > 0:
                offset_losses_i = offset_loss(
                    offset_pred_i[fg_mask],
                    centroid_offset_labels[fg_mask],
                    num_fg)
                total_offset_norm_loss += offset_losses_i['offset_norm_loss']
                total_offset_dir_loss += offset_losses_i['offset_dir_loss']
            else:
                zero_loss = offset_pred_i.sum() * 0
                total_offset_norm_loss += zero_loss
                total_offset_dir_loss += zero_loss

        # Average the accumulated losses over the batch
        total_discriminative_loss /= batch_size
        total_semantic_loss_bi /= batch_size
        total_offset_norm_loss /= batch_size
        total_offset_dir_loss /= batch_size

        # Add to total loss
        loss_final = {
            'discriminative_loss': total_discriminative_loss,
            'semantic_loss_bi': total_semantic_loss_bi,
            'offset_norm_loss': total_offset_norm_loss * self.offset_loss_weight,
            'offset_dir_loss': total_offset_dir_loss * self.offset_loss_weight
        }

        queries = []
        queries_inslabel = []
        query_xyzs = [] if source_xyzs is not None else None

        if self.prepare_epoch:
            if current_epoch > self.prepare_epoch:
                for i in range(batch_size):
                    voxel_superpoints = inverse_mapping[coordinates[:, 0][inverse_mapping] == i]
                    voxel_superpoints = torch.unique(voxel_superpoints, return_inverse=True)[1]
                    pts_instance_mask = batch_data_samples[i].gt_pts_seg.pts_instance_mask  # Instance labels (per-point)
                    instance_mask = batch_data_samples[i].gt_pts_seg.instance_mask
                    valid_voxel_indices = torch.unique(voxel_superpoints[instance_mask])
                    
                    with torch.no_grad():
                        if valid_voxel_indices.numel() < 10:
                            queries.append([])
                            queries_inslabel.append([])
                            if query_xyzs is not None:
                                query_xyzs.append(x[i].new_empty((0, 3)))
                            continue
                        voxel_instance_labels = self.get_voxel_instance_labels(
                                            pts_instance_mask[instance_mask], 
                                            voxel_superpoints[instance_mask]
                                        )
                        
                        wood_class = 1
                        
                        semantic_predictions_bi = torch.softmax(bi_semantic_logits[i], dim=-1)[:, wood_class]
                        tree_indices = torch.where(semantic_predictions_bi > 0.3)[0]  #all voxel
                        selected_indices_case4 = self.query_selector.select_indices(
                            tree_indices, embed_logits[i], offset_logits[i])
                        if selected_indices_case4.numel() == 0:
                            queries.append([])
                            queries_inslabel.append([])
                            if query_xyzs is not None:
                                query_xyzs.append(x[i].new_empty((0, 3)))
                            continue

                        # add content queries
                        queries.append(x[i][selected_indices_case4])
                        if query_xyzs is not None:
                            query_xyzs.append(source_xyzs[i][selected_indices_case4])
                        
                        pts_instance_mask = batch_data_samples[i].gt_pts_seg.pts_instance_mask  # Instance labels (per-point)
                        voxel_instance_labels = self.get_voxel_instance_labels(
                            pts_instance_mask, 
                            voxel_superpoints
                        )

                        # ins labels for queries
                        queries_inslabel.append(voxel_instance_labels[selected_indices_case4])

                if all(len(q) == 0 for q in queries):
                    pass
                else:
                    # First check if the length of x and queries are the same
                    if any(len(q) == 0 for q in queries):
                        if query_xyzs is not None:
                            filtered_results = [
                                (
                                    x[i],
                                    queries[i],
                                    batch_data_samples[i],
                                    queries_inslabel[i],
                                    source_xyzs[i],
                                    query_xyzs[i],
                                    i,
                                )
                                for i in range(len(queries))
                                if len(queries[i]) > 0
                            ]
                            (x, queries, batch_data_samples, queries_inslabel,
                             source_xyzs, query_xyzs, original_indices) = zip(
                                *filtered_results)
                            source_xyzs = list(source_xyzs)
                            query_xyzs = list(query_xyzs)
                        else:
                            filtered_results = [
                                (
                                    x[i],
                                    queries[i],
                                    batch_data_samples[i],
                                    queries_inslabel[i],
                                    i,
                                )
                                for i in range(len(queries))
                                if len(queries[i]) > 0
                            ]
                            (x, queries, batch_data_samples, queries_inslabel,
                             original_indices) = zip(*filtered_results)
                        # Convert the zipped result back to list format
                        x = list(x)
                        queries = list(queries)
                        batch_data_samples = list(batch_data_samples)
                        queries_inslabel = list(queries_inslabel)
                        original_indices = list(original_indices)  # Keep track of original indices
                    else:
                        original_indices = list(range(len(batch_data_samples)))
                        
                    x = self._run_decoder(
                        x,
                        queries,
                        source_xyzs=source_xyzs,
                        query_xyzs=query_xyzs)

                    sp_gt_instances = []
                    for i in range(len(batch_data_samples)):
                        voxel_superpoints = inverse_mapping[coordinates[:, 0][ \
                                                                    inverse_mapping] == original_indices[i]] #[326894]
                        voxel_superpoints = torch.unique(voxel_superpoints,  
                                                        return_inverse=True)[1]
                        inst_mask = batch_data_samples[i].gt_pts_seg.pts_instance_mask 
                        sem_mask = batch_data_samples[i].gt_pts_seg.pts_semantic_mask 
                        assert voxel_superpoints.shape == inst_mask.shape

                        batch_data_samples[i].gt_instances_3d.sp_sem_masks = \
                                            self.get_gt_semantic_masks(sem_mask,
                                                                        voxel_superpoints,
                                                                        self.num_classes)  
                        batch_data_samples[i].gt_instances_3d.sp_inst_masks = \
                                            self.get_gt_inst_masks(inst_mask,
                                                                voxel_superpoints) 
                        
                        batch_data_samples[i].gt_instances_3d.labels_3d, batch_data_samples[i].gt_instances_3d.sp_inst_masks, batch_data_samples[i].gt_instances_3d.ratio_inspoint = \
                                            self.filter_stuff_masks(batch_data_samples[i].gt_instances_3d, self.stuff_classes, batch_data_samples[i].gt_pts_seg.ratio_inspoint)
                        
                        batch_data_samples[i].gt_instances_3d.query_inslabel = queries_inslabel[i]
                        

                        sp_gt_instances.append(batch_data_samples[i].gt_instances_3d)  

                    loss = self.criterion(x, sp_gt_instances) 
                    loss_final.update(loss)
        return loss_final

    #def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
    #def predict_rm_outputpoints(self, batch_inputs_dict, batch_data_samples, **kwargs):
        t0 = time.time()            
        lidar_path = batch_data_samples[0].lidar_path
        base_name = os.path.basename(lidar_path)
        current_filename = os.path.splitext(base_name)[0]
        t1 = time.time()                 
        #########print(f"load pc: {(t1 - t0)*1000:.0f} ms")
        #is_test = True
        #if is_test:
        print(f"[FF3D] lidar_path: {lidar_path}")
        if 'test' in lidar_path:
            step_size = self.radius/4
            grid_size = 0.2
            num_points = 640000
            eval_ann_info = getattr(batch_data_samples[0], 'eval_ann_info', None)
            has_eval_ann = isinstance(eval_ann_info, dict) and \
                'pts_semantic_mask' in eval_ann_info and \
                'pts_instance_mask' in eval_ann_info
            if has_eval_ann:
                pts_semantic_gt = eval_ann_info['pts_semantic_mask']
                pts_instance_gt = eval_ann_info['pts_instance_mask']
                if isinstance(pts_semantic_gt, torch.Tensor):
                    pts_semantic_gt_arr = pts_semantic_gt.cpu().numpy()
                else:
                    pts_semantic_gt_arr = np.asarray(pts_semantic_gt)
                if isinstance(pts_instance_gt, torch.Tensor):
                    pts_instance_gt_arr = pts_instance_gt.cpu().numpy()
                else:
                    pts_instance_gt_arr = np.asarray(pts_instance_gt)
            else:
                pts_semantic_gt = None
                pts_instance_gt = None
                pts_semantic_gt_arr = None
                pts_instance_gt_arr = None
            original_points = batch_inputs_dict['points'][0]
            scene_small_tree_profile = None
            if has_eval_ann and (
                    os.environ.get('FF3D_QPS_DIAG', '0') == '1' or
                    os.environ.get('FF3D_QPS_DIAG_DIR')):
                scene_small_tree_profile = build_scene_small_tree_profile(
                    original_points[:, :3],
                    pts_semantic_gt_arr,
                    pts_instance_gt_arr,
                    small_tree_ratio=float(
                        os.environ.get('FF3D_QPS_DIAG_SMALL_TREE_RATIO',
                                       1.0 / 3.0)))
            regions = self.generate_cylindrical_regions(original_points, self.radius, step_size)
            num_cls = self.test_cfg.num_sem_cls        
            votes_counter = np.zeros(                    # (N_total, num_cls)
                (original_points.shape[0], num_cls),
                dtype=np.int16
            )
            all_pre_ins = np.full(original_points.shape[0], -1)
            max_instance = 0

            global_instance_scores = np.zeros((original_points.shape[0],), dtype=float) 

            best_masks = []

            output_path = self.output_path or os.environ.get(
                "FF3D_OUTPUT_PATH",
                os.environ.get(
                    "SYLVASEG3D_OUTPUT_DIR", "work_dirs/predictions"),
            )
            os.makedirs(output_path, exist_ok=True)
            save_query_coords = os.environ.get(
                "FF3D_SAVE_QUERY_COORDS", "1") != "0"
            query_coord_records = []
            score_th1 = float(os.environ.get("FF3D_SCORE_TH1", self.score_th))
            score_th2 = float(os.environ.get("FF3D_SCORE_TH2", 0.3))
            disable_edge_filter = os.environ.get("FF3D_DISABLE_EDGE_FILTER", "0") == "1"
            edge_margin = float(os.environ.get("FF3D_EDGE_MARGIN", 0.5))
            disable_small_instance_filter = os.environ.get("FF3D_DISABLE_SMALL_INSTANCE_FILTER", "0") == "1"
            min_inst_points = int(os.environ.get("FF3D_MIN_INST_POINTS", 10))
            tree_prob_thr = float(os.environ.get("FF3D_TREE_PROB_THR", 0.3))
            diag_recorder = maybe_build_qps_diagnostic_recorder(
                scene_name=current_filename,
                lidar_path=lidar_path,
                output_root=output_path,
                fps_mode=self.query_selector.fps_mode,
                query_budget=self.query_point_num,
                scene_small_tree_profile=scene_small_tree_profile)
            if (not has_eval_ann) and diag_recorder is not None:
                print('[FF3D] QPS diagnostics will save inference-only '
                      'fields because eval_ann_info is unavailable.')
            t2 = time.time()   
            last_results   = None    
            last_originids = None              
            #########print(f"generate regions: {(t2 - t1)*1000:.0f} ms")
            for region_idx, region in enumerate(tqdm(regions, desc="Processing regions")):
                t2 = time.time()                 
                region_mask = ((original_points[:, 0] - region[0]) ** 2 + (original_points[:, 1] - region[1]) ** 2) <= self.radius ** 2
                pc1 = original_points[region_mask]
                pc1_indices = torch.where(region_mask)[0]
                t3 = time.time()                 
                #########print(f"generate regions step2: {(t3 - t2)*1000:.0f} ms")
                if len(pc1) == 0:
                    continue

                pc2, pc2_indices = self.grid_sample(pc1, pc1_indices, grid_size)
                t4_1_1 = time.time()                 
                #########print(f"u net 1--1: {(t4_1_1 - t3)*1000:.0f} ms")
                if len(pc2) < num_points:
                    pc3 = pc2
                    pc3_indices = pc2_indices
                elif len(pc2) > num_points:
                    pc3, pc3_indices = self.points_random_sampling(pc2, pc2_indices, num_points)
                
                t4_1_2 = time.time()                 
                #########print(f"u net 1--2: {(t4_1_2 - t4_1_1)*1000:.0f} ms")

                coordinates, features, inverse_mapping2, spatial_shape = self.collate([pc3])
                t4_2 = time.time() 
                #########print(f"u net 2: {(t4_2 - t4_1_2)*1000:.0f} ms")
                x = spconv.SparseConvTensor(features, coordinates, spatial_shape, len(batch_data_samples))
                t4_3 = time.time() 
                #########print(f"u net 3: {(t4_3 - t4_2)*1000:.0f} ms")
                with self._pdnorm_context(batch_data_samples):
                    x, source_xyzs = self._extract_feat_for_decoder(x)
                t4_4 = time.time() 
                #########print(f"u net 4: {(t4_4 - t4_3)*1000:.0f} ms")
                embed_logits = self.Embed(x[0])
                offset_logits = self.Offset(x[0])
                bi_semantic_logits = self.BiSemantic(x[0]) 
                
                wood_class = 1
                semantic_predictions_bi = torch.softmax(bi_semantic_logits, dim=-1)[:, wood_class]
                tree_indices = torch.where(semantic_predictions_bi > tree_prob_thr)[0]  # all voxel
                t5 = time.time()                 
                #########print(f"u net heads: {(t5 - t4_4)*1000:.0f} ms")  
                with torch.no_grad():
                    nn_idx_pc1 = []                
                    chunk = self.chunk
                    for ss in range(0, pc1.shape[0], chunk):
                        ee = min(ss + chunk, pc1.shape[0])
                        nn_idx_pc1.append(
                            torch.cdist(pc1[ss:ee].float(), pc3.float()).argmin(1)
                        )
                    nn_idx_pc1 = torch.cat(nn_idx_pc1)   # (N_pc1,)  
                selected_indices_case4 = torch.empty(
                    0, dtype=torch.long, device=pc3.device)
                decoder_retained_query_indices = torch.empty(
                    0, dtype=torch.long, device=pc3.device)
                external_retained_query_indices = torch.empty(
                    0, dtype=torch.long, device=pc3.device)
                decoder_score_values = []
                external_score_values = []
                da_ffn_diagnostics = None
                if tree_indices.numel() > 0:
                    selected_indices_case4 = self.query_selector.select_indices(
                        tree_indices, embed_logits, offset_logits)

                    # add content queries
                    queries = []
                    queries.append(x[0][selected_indices_case4])
                    query_xyzs = None
                    if source_xyzs is not None:
                        query_xyzs = [source_xyzs[0][selected_indices_case4]]
                    t6 = time.time()                 
                    #########print(f"generate queries: {(t6 - t5)*1000:.0f} ms")  
                    x = self._run_decoder(
                        x,
                        queries,
                        source_xyzs=source_xyzs,
                        query_xyzs=query_xyzs)
                    da_ffn_diagnostics = \
                        self._collect_da_ffn_inference_diagnostics()
                    t7 = time.time()                 
                    #########print(f"transformer decoder: {(t7 - t6)*1000:.0f} ms")  
                    results_list = self.predict_by_feat_test(x, inverse_mapping2, pc3, selected_indices_case4)
                    t7_1 = time.time() 
                    #########print(f"postprocessing 1 step1: {(t7_1 - t7)*1000:.0f} ms")
                    # Collect masks and their scores, process them immediately
                    masks = results_list[0].pts_instance_mask[0]
                    scores = results_list[0].instance_scores
                    decoder_retained_query_indices = torch.as_tensor(
                        getattr(results_list[0], 'query_select_voxel_idx', []),
                        device=pc3.device,
                        dtype=torch.long)
                    decoder_score_values = scores
                    valid_scores_mask = scores > score_th1

                    # Prepare region for cylinder edge calculation
                    center = region  # assuming region is the cylinder's center (x, y)
                    edge_threshold = self.radius - edge_margin  # Distance to cylinder edge threshold

                    # Compute distances to cylinder center for all points
                    pc3_distances = torch.sqrt((pc3[:, 0] - center[0]) ** 2 + (pc3[:, 1] - center[1]) ** 2)
                    t7_2 = time.time() 
                    #########print(f"postprocessing 1 step2: {(t7_2 - t7_1)*1000:.0f} ms")
                    valid_scores_mask2 = np.ones_like(valid_scores_mask, dtype=bool)  # Initialize mask (all True)
                    if not disable_edge_filter:
                        for i, mask in enumerate(masks):
                            if not valid_scores_mask[i]:
                                continue
                            mask_tensor = torch.as_tensor(
                                mask, device=pc3.device, dtype=torch.bool)
                            if mask_tensor.sum().item() == 0:
                                continue
                            edge_overflow = pc3_distances[mask_tensor] > edge_threshold
                            if torch.any(edge_overflow):
                                valid_scores_mask2[i] = False
                    t8 = time.time()                 
                    #########print(f"postprocessing 1: {(t8 - t7)*1000:.0f} ms")  
                    ####### Apply both score and edge distance filtering
                    '''
                    final_valid_mask = valid_scores_mask & valid_scores_mask2

                    masks = masks[final_valid_mask]
                    scores = scores[final_valid_mask]

                    # Nearest neighbor mapping for masks to pc1
                    for mask, score in zip(masks, scores):
                        mask_pc1 = self.nearest_neighbor_mapping(pc1, pc3, mask)
                        mask_points = pc1_indices[mask_pc1].cpu().numpy()

                        # Vectorized update of global instance mask and scores
                        update_mask = score > global_instance_scores[mask_points]
                        global_instance_scores[mask_points[update_mask]] = score
                        all_pre_ins[mask_points[update_mask]] = max_instance

                        if np.any(update_mask):
                            # Add the new mask
                            best_masks.append((mask_points, max_instance, score))

                        #max_instance += 1'''

                    keep = torch.where(
                        torch.tensor(valid_scores_mask, device=pc3.device) &
                        torch.tensor(valid_scores_mask2, device=pc3.device)
                    )[0]                                            # (K,)
                    if decoder_retained_query_indices.numel():
                        external_retained_query_indices = \
                            decoder_retained_query_indices[keep]
                    if len(scores):
                        external_score_values = scores[keep.cpu().numpy()]

                    if save_query_coords:
                        query_coord_records.extend(
                            self._build_query_coord_records(
                                scene_name=current_filename,
                                lidar_path=lidar_path,
                                region_idx=region_idx,
                                region=region,
                                original_points=original_points,
                                pc3_indices=pc3_indices,
                                inverse_mapping=inverse_mapping2,
                                selected_indices=selected_indices_case4,
                                decoder_retained_indices=decoder_retained_query_indices,
                                external_retained_indices=external_retained_query_indices,
                                decoder_scores=decoder_score_values,
                                external_scores=external_score_values))

                    if keep.numel():
                        # mask/score（GPU）
                        masks_kept  = torch.as_tensor(masks,  device=pc3.device)[keep]   # (K,N3)
                        scores_kept = torch.as_tensor(scores, device=pc3.device)[keep]   # (K,)

                        # ② voxel → pc1   (K, N_pc1)  → COO
                        rows_list = []
                        cols_list = []
                        max_chunk = (torch.iinfo(torch.int32).max // masks_kept.shape[0]) - 1_000_000
                        max_chunk = max(1, max_chunk)
                        chunk_size = min(nn_idx_pc1.shape[0], max_chunk)

                        for start in range(0, nn_idx_pc1.shape[0], chunk_size):
                            end = min(start + chunk_size, nn_idx_pc1.shape[0])
                            mk_bool_chunk = masks_kept[:, nn_idx_pc1[start:end]]
                            rows_chunk, cols_chunk = mk_bool_chunk.nonzero(as_tuple=True)
                            cols_chunk = cols_chunk + start
                            rows_list.append(rows_chunk)
                            cols_list.append(cols_chunk)

                        rows = torch.cat(rows_list, dim=0)
                        cols = torch.cat(cols_list, dim=0)     
                        score_per_hit = scores_kept[rows]               # (nnz,)

                        N1 = pc1.shape[0]
                        best_score = torch.full((N1,), -1., device=pc3.device)
                        best_mid   = torch.full((N1,), -1 , dtype=torch.long, device=pc3.device)

                        best_score.index_reduce_(0, cols, score_per_hit, reduce='amax')
                        improved_mask = score_per_hit == best_score[cols]
                        best_mid.index_put_((cols[improved_mask],),
                                            rows[improved_mask], accumulate=False)

                        pts_glob   = pc1_indices.cpu().numpy()
                        new_scores = best_score.cpu().numpy()
                        better_pts = new_scores > global_instance_scores[pts_glob]

                        if better_pts.any():
                            global_instance_scores[pts_glob[better_pts]] = new_scores[better_pts]
                            all_pre_ins[pts_glob[better_pts]] = (
                                max_instance + best_mid.cpu().numpy()[better_pts]
                            )

                            mids_unique = np.unique(best_mid.cpu().numpy()[better_pts])
                            for mid in mids_unique:
                                sel_pts = (cols[rows == mid]).cpu().numpy()      
                                best_masks.append(
                                    (pts_glob[sel_pts],
                                    max_instance + int(mid),
                                    float(scores_kept[int(mid)]))
                                )

                        max_instance += int(masks_kept.size(0))        
                    t9 = time.time()                 
                    #########print(f"postprocessing 2: {(t9 - t8)*1000:.0f} ms")  
                    #cylinder_current_semantic_pre = self.nearest_neighbor_mapping(pc1, pc3, results_list[0].pts_semantic_mask[0])
                    sem_pred_pc3 = results_list[0].pts_semantic_mask[0]
                    if isinstance(sem_pred_pc3, np.ndarray):
                        sem_pred_pc3 = torch.from_numpy(sem_pred_pc3).to(pc3.device)
                    else:
                        sem_pred_pc3 = sem_pred_pc3.to(pc3.device)
                    cylinder_current_semantic_pre = sem_pred_pc3[nn_idx_pc1]

                    #originids = torch.where(region_mask)[0].cpu().numpy()  # Move to CPU before using np.where
                    #all_pre_sem = self.vote_semantic_labels(all_pre_sem, torch.where(region_mask)[0], cylinder_current_semantic_pre)
                    ids_np = torch.where(region_mask)[0].cpu().numpy()                 # (N_pc1,)
                    sem_np = cylinder_current_semantic_pre.cpu().numpy().astype(int)   # (N_pc1,)

                    np.add.at(votes_counter, (ids_np, sem_np), 1) 

                    originids = pc3_indices.cpu().numpy()  # Use pc3_indices for ground truth labels
                    last_results = results_list      
                    last_originids = originids  
                    last_batch_len = len(batch_data_samples)      
                    t10 = time.time()                 
                    #########print(f"postprocessing 3: {(t10 - t9)*1000:.0f} ms") 
                    
                    '''
                    originids = pc3_indices.cpu().numpy()  # Use pc3_indices for ground truth labels
                    # Get gt labels for pc3
                    pc3_semantic_gt = pts_semantic_gt[originids]
                    pc3_instance_gt = pts_instance_gt[originids]
                    # Save each pc3 to a separate .ply file
                    region_dir = os.path.join(output_path, current_filename, f"region_0")
                    region_ply_path = os.path.join(region_dir, "pc_ins_sem.ply")
                    self.save_ply(pc3.cpu().numpy(), results_list[0].pts_semantic_mask[0], results_list[0].pts_instance_mask[1], region_ply_path, pc3_semantic_gt, pc3_instance_gt)
                    '''
                else:
                    projected_semantic_logits = bi_semantic_logits[inverse_mapping2]
                    semantic_predictions_pc3 = torch.argmax(projected_semantic_logits, dim=1)
                    #cylinder_current_semantic_pre = self.nearest_neighbor_mapping(pc1, pc3, semantic_predictions_pc3)
                    proj_logits   = bi_semantic_logits[inverse_mapping2]         # (N_pc3, C)
                    sem_pred_pc3  = torch.argmax(proj_logits, dim=1) 
                    if isinstance(sem_pred_pc3, np.ndarray):
                        sem_pred_pc3 = torch.from_numpy(sem_pred_pc3).to(pc3.device)
                    else:
                        sem_pred_pc3 = sem_pred_pc3.to(pc3.device)
                    cylinder_current_semantic_pre = sem_pred_pc3[nn_idx_pc1]   
                    #originids = torch.where(region_mask)[0].cpu().numpy()  # Move to CPU before using np.where
                    #all_pre_sem = self.vote_semantic_labels(all_pre_sem, torch.where(region_mask)[0], cylinder_current_semantic_pre)                    
                    ids_np = torch.where(region_mask)[0].cpu().numpy()                 # (N_pc1,)
                    sem_np = cylinder_current_semantic_pre.cpu().numpy().astype(int)   # (N_pc1,)

                    np.add.at(votes_counter, (ids_np, sem_np), 1) 
                    t10 = time.time()                 
                    #########print(f"postprocessing 4: {(t10 - t5)*1000:.0f} ms") 
                if diag_recorder is not None and \
                        diag_recorder.should_record(region_idx):
                    try:
                        region_originids = pc3_indices.cpu().numpy()
                        if has_eval_ann:
                            region_gt_semantic = pts_semantic_gt_arr[region_originids]
                            region_gt_instance = pts_instance_gt_arr[region_originids]
                        else:
                            region_gt_semantic = None
                            region_gt_instance = None
                        diag_payload = build_region_qps_diagnostics(
                            region_idx=region_idx,
                            region_center_xy=region,
                            fps_mode=self.query_selector.fps_mode,
                            query_budget=self.query_point_num,
                            pc1_count=pc1.shape[0],
                            pc2_count=pc2.shape[0],
                            pc3_points=pc3,
                            inverse_mapping=inverse_mapping2,
                            bi_tree_prob=semantic_predictions_bi,
                            tree_indices=tree_indices,
                            selected_indices=selected_indices_case4,
                            decoder_retained_indices=decoder_retained_query_indices,
                            external_retained_indices=external_retained_query_indices,
                            decoder_scores=decoder_score_values,
                            external_scores=external_score_values,
                            da_ffn_diagnostics=da_ffn_diagnostics,
                            gt_semantic_point_labels=region_gt_semantic,
                            gt_instance_point_labels=region_gt_instance,
                            scene_small_instance_ids=diag_recorder.scene_small_instance_ids,
                            small_tree_ratio=diag_recorder.small_tree_ratio,
                            small_tree_height_threshold=diag_recorder.small_tree_height_threshold,
                            scene_max_tree_height=diag_recorder.scene_max_tree_height,
                            candidate_prob_threshold=tree_prob_thr,
                            max_missed_ids=diag_recorder.max_missed_ids)
                        diag_recorder.record_region(diag_payload)
                    except Exception:
                        # Diagnostics are optional; a failure here must not abort
                        # the (expensive) primary inference. Surface the full
                        # traceback so the error is not silently swallowed.
                        warnings.warn(
                            'QPS diagnostics failed for region '
                            f'{region_idx} of scene {current_filename}; '
                            'continuing inference without recording it.\n'
                            f'{traceback.format_exc()}',
                            RuntimeWarning,
                            stacklevel=2)
                del pc1, pc1_indices, pc2, pc2_indices, pc3, pc3_indices
                del embed_logits, offset_logits, bi_semantic_logits
                torch.cuda.empty_cache() 
                import gc
                gc.collect()
     
            # Post-processing step
            #final_semantic_labels = self.finalize_semantic_labels_old(all_pre_sem)
            #ground_mask = (final_semantic_labels == 0)

            final_semantic_labels = votes_counter.argmax(1)         # (N_total,)
            final_semantic_labels[votes_counter.sum(1) == 0] = -1  
            ground_mask = (final_semantic_labels == 0)

            all_pre_ins[ground_mask] = -1
            t11 = time.time()                 
            #print(f"postprocessing 5: {(t11 - t10)*1000:.0f} ms") 
            # Remove instances with fewer than 10 points
            #unique_instances, instance_counts = np.unique(all_pre_ins, return_counts=True)
            #small_instances = unique_instances[instance_counts < 10]
            #for instance in small_instances:
            #    all_pre_ins[all_pre_ins == instance] = -1
            t11 = time.time()     
            # Remove instances with fewer than 10 points  
            if not disable_small_instance_filter:
                uniq, cnt = np.unique(all_pre_ins, return_counts=True)
                to_kill   = np.isin(all_pre_ins, uniq[(cnt < min_inst_points) & (uniq != -1)])
                all_pre_ins[to_kill] = -1
            t12 = time.time()
            print(f"postprocessing 6: {(t12 - t11)*1000:.0f} ms")
            # Remove replaced old masks
            unique_best_masks = []
            for mask_points, instance_id, score in best_masks:
                if np.any(all_pre_ins[mask_points] == instance_id):
                    unique_best_masks.append((mask_points, instance_id, score))
            t13 = time.time()                 
            print(f"postprocessing 7: {(t13 - t12)*1000:.0f} ms")

            clean_all_pre_ins, merged_masks, merged_instance_scores = self.merge_overlapping_instances_by_score(all_pre_ins, unique_best_masks,overlap_threshold=score_th2)
            t14 = time.time()                 
            print(f"postprocessing 8: {(t14 - t13)*1000:.0f} ms")
            # Re-label instances to ensure continuous labeling
            unique_labels = np.unique(clean_all_pre_ins)
            unique_labels = unique_labels[unique_labels >= 0]  # Exclude background label (-1)
            relabel_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
            relabel_map[-1] = -1  # Keep background as -1
            clean_all_pre_ins = np.vectorize(relabel_map.get)(clean_all_pre_ins)
            t14 = time.time()                 
            ######print(f"postprocessing 8: {(t14 - t13)*1000:.0f} ms")
            # Save the final combined results
            region_path = os.path.join(output_path, f"{current_filename}.ply")

            if has_eval_ann:
                self.save_ply_withscore(
                    original_points.cpu().numpy(),
                    final_semantic_labels,
                    clean_all_pre_ins,
                    merged_instance_scores,
                    region_path,
                    pts_semantic_gt_arr,
                    pts_instance_gt_arr)
            else:
                self.save_ply_withscore(
                    original_points.cpu().numpy(),
                    final_semantic_labels,
                    clean_all_pre_ins,
                    merged_instance_scores,
                    region_path)
            if save_query_coords:
                self._save_scene_query_coord_records(
                    output_path, current_filename, query_coord_records)
            #self.save_predictions(original_points.cpu().numpy(), final_semantic_labels, clean_all_pre_ins, merged_instance_scores, region_path, pts_semantic_gt, pts_instance_gt)
            if diag_recorder is not None:
                try:
                    diag_recorder.finalize()
                except Exception:
                    warnings.warn(
                        'Failed to finalize/write QPS diagnostics for scene '
                        f'{current_filename}; predictions were still saved to '
                        f'{region_path}.\n{traceback.format_exc()}',
                        RuntimeWarning,
                        stacklevel=2)
            
            t15 = time.time()                 
            ######print(f"postprocessing 9: {(t15 - t14)*1000:.0f} ms")
            #for i, data_sample in enumerate(batch_data_samples):
            #    data_sample.pred_pts_seg = results_list[i]
            #    data_sample.pred_pts_seg['originids'] = originids
                #data_sample.originids = originids
            if last_results is not None and len(last_results)==len(batch_data_samples):                 # 本帧里至少有一个 region 得到了结果
                for i, data_sample in enumerate(batch_data_samples):
                    data_sample.pred_pts_seg = last_results[i]
                    data_sample.pred_pts_seg['originids'] = last_originids
            else:                                      
                for data_sample in batch_data_samples:
                    data_sample.pred_pts_seg = None
            return batch_data_samples
        else:
            coordinates, features, inverse_mapping, spatial_shape = self.collate(
                batch_inputs_dict['points'])
            x = spconv.SparseConvTensor(
                features, coordinates, spatial_shape, len(batch_data_samples))

            with self._pdnorm_context(batch_data_samples):
                x, source_xyzs = self._extract_feat_for_decoder(x)

            queries = []
            query_xyzs = [] if source_xyzs is not None else None
            for i in range(len(x)):
                max_len = min(self.query_point_num, len(x[i]))
                selected_indices = torch.arange(max_len, device=x[i].device)
                queries.append(x[i][selected_indices])
                if query_xyzs is not None:
                    query_xyzs.append(source_xyzs[i][selected_indices])

            x = self._run_decoder(
                x,
                queries,
                source_xyzs=source_xyzs,
                query_xyzs=query_xyzs)

            results_list = self.predict_by_feat(x, inverse_mapping)

            for i, data_sample in enumerate(batch_data_samples):
                data_sample.pred_pts_seg = results_list[i]

            return batch_data_samples

    def predict_by_feat(self, out, superpoints):
        """Predict instance, semantic, and panoptic masks for a single scene.

        Args:
            out (Dict): Decoder output, each value is List of len 1. Keys:
                `cls_preds` of shape (n_queries, n_instance_classes + 1),
                `masks` of shape (n_queries, n_points),
                `scores` of shape (n_queris, 1) or None.
            superpoints (Tensor): of shape (n_raw_points,).

        Returns:
            List[PointData]: of len 1 with `pts_semantic_mask`,
                `pts_instance_mask`, `instance_labels`, `instance_scores`.
        """
        #pred_labels = out['cls_preds'][0]
        pred_masks = out['masks'][0]
        pred_scores = out['scores'][0]

        #inst_res = self.pred_inst(pred_masks[:-self.test_cfg.num_sem_cls, :],
        #                          pred_scores[:-self.test_cfg.num_sem_cls, :],
        #                          #pred_labels[:-self.test_cfg.num_sem_cls, :],
        #                          superpoints, self.test_cfg.inst_score_thr)
        sem_res = self.pred_sem(pred_masks[-self.test_cfg.num_sem_cls:, :],
                                superpoints)
        
        inst_res = self.pred_inst_sem(pred_masks[:-self.test_cfg.num_sem_cls, :],
                                  pred_scores[:-self.test_cfg.num_sem_cls, :],
                                  superpoints, self.test_cfg.inst_score_thr, sem_res)
        pan_res = self.pred_pan(pred_masks, pred_scores, #pred_labels,
                                superpoints, sem_res)

        pts_semantic_mask = [sem_res.cpu().numpy(), pan_res[0].cpu().numpy()]
        pts_instance_mask = [inst_res[0].cpu().bool().numpy(),
                             pan_res[1].cpu().numpy()]

        return [
            PointData(
                pts_semantic_mask=pts_semantic_mask,
                pts_instance_mask=pts_instance_mask,
                instance_labels=inst_res[1].cpu().numpy(),
                instance_scores=inst_res[2].cpu().numpy())]

    def predict_by_feat_test(self, out, superpoints, coordinates, queries):
        """Predict instance, semantic, and panoptic masks for a single scene.

        Args:
            out (Dict): Decoder output, each value is List of len 1. Keys:
                `cls_preds` of shape (n_queries, n_instance_classes + 1),
                `masks` of shape (n_queries, n_points),
                `scores` of shape (n_queris, 1) or None.
            superpoints (Tensor): of shape (n_raw_points,).

        Returns:
            List[PointData]: of len 1 with `pts_semantic_mask`,
                `pts_instance_mask`, `instance_labels`, `instance_scores`.
        """
        #pred_labels = out['cls_preds'][0]
        pred_masks = out['masks'][0]
        pred_scores = out['scores'][0]

        #inst_res = self.pred_inst(pred_masks[:-self.test_cfg.num_sem_cls, :],
        #                          pred_scores[:-self.test_cfg.num_sem_cls, :],
        #                          #pred_labels[:-self.test_cfg.num_sem_cls, :],
        #                          superpoints, self.test_cfg.inst_score_thr)
        sem_res = self.pred_sem(pred_masks[-self.test_cfg.num_sem_cls:, :],
                                superpoints)
        
        # Calculate ground_z_max from coordinates of points classified as ground
        ground_points = coordinates[sem_res == 0]
        ground_z_max = ground_points[:, 2].max().item() if ground_points.size(0) > 0 else float('inf')

        
        inst_res = self.pred_inst_sem_test(pred_masks[:-self.test_cfg.num_sem_cls, :],
                                  pred_scores[:-self.test_cfg.num_sem_cls, :],
                                  superpoints, self.test_cfg.inst_score_thr, sem_res, coordinates, ground_z_max, queries)
        pan_res = self.pred_pan_sem(pred_masks, pred_scores, #pred_labels,
                                superpoints, sem_res, coordinates, ground_z_max, queries)

        pts_semantic_mask = [sem_res.cpu().numpy(), pan_res[0].cpu().numpy()]
        pts_instance_mask = [inst_res[0].cpu().bool().numpy(),
                             pan_res[1].cpu().numpy()]

        return [
            PointData(
                pts_semantic_mask=pts_semantic_mask,
                pts_instance_mask=pts_instance_mask,
                instance_labels=inst_res[1].cpu().numpy(),
                instance_scores=inst_res[2].cpu().numpy(),
                query_select_voxel_idx=inst_res[3].cpu().numpy(),
                query_select_voxel_idx2=pan_res[2].cpu().numpy())]

    def _apply_matrix_nms(self,
                          mask_pred_sigmoid,
                          labels,
                          scores):
        if not self.test_cfg.get('nms', None):
            keep_inds = torch.arange(
                scores.shape[0], device=scores.device, dtype=torch.long)
            return scores, labels, mask_pred_sigmoid, keep_inds

        kernel = self.test_cfg.matrix_nms_kernel
        sigma = self.test_cfg.get('matrix_nms_sigma', 2.0)
        return mask_matrix_nms(
            mask_pred_sigmoid,
            labels,
            scores,
            kernel=kernel,
            sigma=sigma)

    def pred_inst(self, pred_masks, pred_scores, #pred_labels,
                  superpoints, score_threshold):
        """Predict instance masks for a single scene.

        Args:
            pred_masks (Tensor): of shape (n_queries, n_points).
            pred_scores (Tensor): of shape (n_queris, 1).
            pred_labels (Tensor): of shape (n_queries, n_instance_classes + 1).
            superpoints (Tensor): of shape (n_raw_points,).
            score_threshold (float): minimal score for predicted object.

        Returns:
            Tuple:
                Tensor: mask_preds of shape (n_preds, n_raw_points),
                Tensor: labels of shape (n_preds,),
                Tensor: scors of shape (n_preds,).
        """
        #scores = F.softmax(pred_labels, dim=-1)[:, :-1]
        #scores *= pred_scores
        scores = pred_scores

        labels = torch.arange(
            1,
            device=scores.device).unsqueeze(0).repeat(
                self.decoder.num_queries - self.test_cfg.num_sem_cls,
                1).flatten(0, 1)
        
        scores, topk_idx = scores.flatten(0, 1).topk(
            self.test_cfg.topk_insts, sorted=False)
        labels = labels[topk_idx]

        topk_idx = torch.div(topk_idx, 1, rounding_mode='floor') #self.num_classes, rounding_mode='floor')
        mask_pred = pred_masks
        mask_pred = mask_pred[topk_idx]
        mask_pred_sigmoid = mask_pred.sigmoid()
        if self.test_cfg.get('obj_normalization', None):
            mask_pred_thr = mask_pred_sigmoid > \
                self.test_cfg.obj_normalization_thr
            mask_scores = (mask_pred_sigmoid * mask_pred_thr).sum(1) / \
                (mask_pred_thr.sum(1) + 1e-6)
            scores = scores * mask_scores

        scores, labels, mask_pred_sigmoid, _ = self._apply_matrix_nms(
            mask_pred_sigmoid, labels, scores)

        mask_pred = mask_pred_sigmoid > self.test_cfg.sp_score_thr
        mask_pred = mask_pred[:, superpoints]
        # score_thr
        score_mask = scores > score_threshold
        scores = scores[score_mask]
        labels = labels[score_mask]
        mask_pred = mask_pred[score_mask]

        # npoint_thr
        mask_pointnum = mask_pred.sum(1)
        npoint_mask = mask_pointnum > self.test_cfg.npoint_thr
        scores = scores[npoint_mask]
        labels = labels[npoint_mask]
        mask_pred = mask_pred[npoint_mask]

        return mask_pred, labels, scores
    
    def pred_inst_sem(self, pred_masks, pred_scores, #pred_labels,
                  superpoints, score_threshold, sem_res):
        """Predict instance masks for a single scene.

        Args:
            pred_masks (Tensor): of shape (n_queries, n_points).
            pred_scores (Tensor): of shape (n_queris, 1).
            pred_labels (Tensor): of shape (n_queries, n_instance_classes + 1).
            superpoints (Tensor): of shape (n_raw_points,).
            score_threshold (float): minimal score for predicted object.

        Returns:
            Tuple:
                Tensor: mask_preds of shape (n_preds, n_raw_points),
                Tensor: labels of shape (n_preds,),
                Tensor: scors of shape (n_preds,).
        """
        #scores = F.softmax(pred_labels, dim=-1)[:, :-1]
        #scores *= pred_scores
        scores = pred_scores

        labels = torch.arange(
            1,
            device=scores.device).unsqueeze(0).repeat(
                self.query_point_num,#203 - self.test_cfg.num_sem_cls, #self.decoder.num_queries - self.test_cfg.num_sem_cls,
                1).flatten(0, 1)
        
        scores, topk_idx = scores.flatten(0, 1).topk(
            self.test_cfg.topk_insts, sorted=False)
        labels = labels[topk_idx]

        topk_idx = torch.div(topk_idx, 1, rounding_mode='floor') #self.num_classes, rounding_mode='floor')
        mask_pred = pred_masks
        mask_pred = mask_pred[topk_idx]
        mask_pred_sigmoid = mask_pred.sigmoid()
        if self.test_cfg.get('obj_normalization', None):
            mask_pred_thr = mask_pred_sigmoid > \
                self.test_cfg.obj_normalization_thr
            mask_scores = (mask_pred_sigmoid * mask_pred_thr).sum(1) / \
                (mask_pred_thr.sum(1) + 1e-6)
            scores = scores * mask_scores

        scores, labels, mask_pred_sigmoid, _ = self._apply_matrix_nms(
            mask_pred_sigmoid, labels, scores)

        mask_pred = mask_pred_sigmoid > self.test_cfg.sp_score_thr
        mask_pred = mask_pred[:, superpoints]

        # Loop through each mask
        # Ensure stuff_cls is a tensor and move it to the same device as mask_sem_res
        stuff_cls_tensor = torch.tensor(self.test_cfg.stuff_cls, device=sem_res.device)
        #for i in range(mask_pred.size(0)):
        #    mask = mask_pred[i]
        #    # Get the semantic categories of the points within the mask
        #    mask_sem_res = sem_res[mask == 1]
        #    # Check if the majority of the points' semantic categories belong to stuff_cls
        #    if torch.isin(mask_sem_res, stuff_cls_tensor).sum().item() > mask_sem_res.size(0) / 2:
        #        # If true, set the corresponding score to 0
        #        scores[i] = 0

        # Compute the binary mask for stuff_cls
        is_stuff = torch.isin(sem_res, stuff_cls_tensor).float()
        # Multiply mask_pred by the binary mask and sum along the columns
        mask_scores = (mask_pred * is_stuff).sum(dim=1)
        # Calculate the number of points in each mask
        num_points_in_mask = mask_pred.sum(dim=1)
        # Set scores to 0 where the majority of points are stuff_cls
        scores[mask_scores > (num_points_in_mask / 2)] = 0

        # score_thr
        score_mask = scores > score_threshold
        scores = scores[score_mask]
        labels = labels[score_mask]
        mask_pred = mask_pred[score_mask]

        # npoint_thr
        mask_pointnum = mask_pred.sum(1)
        npoint_mask = mask_pointnum > self.test_cfg.npoint_thr
        scores = scores[npoint_mask]
        labels = labels[npoint_mask]
        mask_pred = mask_pred[npoint_mask]

        return mask_pred, labels, scores
    
    def pred_inst_sem_test(self, pred_masks, pred_scores, #pred_labels,
                  superpoints, score_threshold, sem_res, coordinates, ground_z_max, queries):
        """Predict instance masks for a single scene.

        Args:
            pred_masks (Tensor): of shape (n_queries, n_points).
            pred_scores (Tensor): of shape (n_queris, 1).
            pred_labels (Tensor): of shape (n_queries, n_instance_classes + 1).
            superpoints (Tensor): of shape (n_raw_points,).
            score_threshold (float): minimal score for predicted object.

        Returns:
            Tuple:
                Tensor: mask_preds of shape (n_preds, n_raw_points),
                Tensor: labels of shape (n_preds,),
                Tensor: scors of shape (n_preds,).
        """
        #scores = F.softmax(pred_labels, dim=-1)[:, :-1]
        #scores *= pred_scores
        scores = pred_scores

        labels = torch.arange(
            1,
            device=scores.device).unsqueeze(0).repeat(
                queries.shape[0],
                1).flatten(0, 1)
        
        scores, topk_idx = scores.flatten(0, 1).topk(
            min(self.test_cfg.topk_insts, queries.shape[0]), sorted=False)
        labels = labels[topk_idx]

        topk_idx = torch.div(topk_idx, 1, rounding_mode='floor') #self.num_classes, rounding_mode='floor')
        mask_pred = pred_masks
        mask_pred = mask_pred[topk_idx]
        mask_pred_sigmoid = mask_pred.sigmoid()

        queries_select = queries[topk_idx]
        if self.test_cfg.get('obj_normalization', None):
            mask_pred_thr = mask_pred_sigmoid > \
                self.test_cfg.obj_normalization_thr
            mask_scores = (mask_pred_sigmoid * mask_pred_thr).sum(1) / \
                (mask_pred_thr.sum(1) + 1e-6)
            scores = scores * mask_scores

        scores, labels, mask_pred_sigmoid, keep_inds = self._apply_matrix_nms(
            mask_pred_sigmoid,
            labels,
            scores)

        queries_select = queries_select[keep_inds]
        sp_score_thr = float(os.environ.get("FF3D_SP_SCORE_THR", self.test_cfg.sp_score_thr))
        mask_pred = mask_pred_sigmoid > sp_score_thr
        mask_pred = mask_pred[:, superpoints]

        # Loop through each mask
        # Ensure stuff_cls is a tensor and move it to the same device as mask_sem_res
        stuff_cls_tensor = torch.tensor(self.test_cfg.stuff_cls, device=sem_res.device)
        #for i in range(mask_pred.size(0)):
        #    mask = mask_pred[i]
        #    # Get the semantic categories of the points within the mask
        #    mask_sem_res = sem_res[mask == 1]
        #    # Check if the majority of the points' semantic categories belong to stuff_cls
        #    if torch.isin(mask_sem_res, stuff_cls_tensor).sum().item() > mask_sem_res.size(0) / 2:
        #        # If true, set the corresponding score to 0
        #        scores[i] = 0

        # Compute the binary mask for stuff_cls
        is_stuff = torch.isin(sem_res, stuff_cls_tensor).float()
        # Multiply mask_pred by the binary mask and sum along the columns
        mask_scores = (mask_pred * is_stuff).sum(dim=1)
        # Calculate the number of points in each mask
        num_points_in_mask = mask_pred.sum(dim=1)
        # Set scores to 0 where the majority of points are stuff_cls
        scores[mask_scores > (num_points_in_mask / 2)] = 0

        # Filter instances based on z values
        disable_suspend_filter = os.environ.get("FF3D_DISABLE_SUSPEND_FILTER", "0") == "1"
        suspend_z_margin = float(os.environ.get("FF3D_SUSPEND_Z_MARGIN", 5.0))
        if not disable_suspend_filter:
            for i in range(mask_pred.size(0)):
                mask = mask_pred[i]
                if mask.sum().item() == 0:
                    scores[i] = 0
                    continue
                z_values = coordinates[mask, 2]
                if z_values.numel() > 0 and z_values.min().item() > ground_z_max + suspend_z_margin:
                    scores[i] = 0

        # score_thr
        score_mask = scores > score_threshold
        scores = scores[score_mask]
        labels = labels[score_mask]
        mask_pred = mask_pred[score_mask]
        queries_select = queries_select[score_mask]

        # npoint_thr
        mask_pointnum = mask_pred.sum(1)
        npoint_thr = int(os.environ.get("FF3D_NPOINT_THR", self.test_cfg.npoint_thr))
        npoint_mask = mask_pointnum > npoint_thr
        scores = scores[npoint_mask]
        labels = labels[npoint_mask]
        mask_pred = mask_pred[npoint_mask]
        queries_select = queries_select[npoint_mask]

        return mask_pred, labels, scores, queries_select
   
    def pred_sem(self, pred_masks, superpoints):
        """Predict semantic masks for a single scene.

        Args:
            pred_masks (Tensor): of shape (n_points, n_semantic_classes).
            superpoints (Tensor): of shape (n_raw_points,).        

        Returns:
            Tensor: semantic preds of shape
                (n_raw_points, 1).
        """
        mask_pred = pred_masks.sigmoid()
        mask_pred = mask_pred[:, superpoints]
        seg_map = mask_pred.argmax(0)
        return seg_map

    def pred_pan(self, pred_masks, pred_scores, #pred_labels,
                 superpoints, sem_res):
        """Predict panoptic masks for a single scene.
        
        Args:
            pred_masks (Tensor): of shape (n_queries, n_points).
            pred_scores (Tensor): of shape (n_queris, 1).
            pred_labels (Tensor): of shape (n_queries, n_instance_classes + 1).
            superpoints (Tensor): of shape (n_raw_points,).
        
        Returns:
            Tuple:
                Tensor: semantic mask of shape (n_raw_points,),
                Tensor: instance mask of shape (n_raw_points,).
        """
        stuff_cls = pred_masks.new_tensor(self.test_cfg.stuff_cls).long()
        sem_map = self.pred_sem(
            pred_masks[-self.test_cfg.num_sem_cls + stuff_cls, :], superpoints)
        sem_map_src_mapping = stuff_cls[sem_map]

        n_cls = self.test_cfg.num_sem_cls
        thr = self.test_cfg.pan_score_thr
        mask_pred, labels, scores = self.pred_inst_sem(
            pred_masks[:-n_cls, :], pred_scores[:-n_cls, :],
            #pred_labels[:-n_cls, :], superpoints, thr)
            superpoints, thr, sem_res)
        
        thing_idxs = torch.zeros_like(labels)
        for thing_cls in self.test_cfg.thing_cls:
            thing_idxs = thing_idxs.logical_or(labels == thing_cls)
        
        mask_pred = mask_pred[thing_idxs]
        scores = scores[thing_idxs]
        labels = labels[thing_idxs]

        if mask_pred.shape[0] == 0:
            return sem_map_src_mapping, sem_map

        scores, idxs = scores.sort()
        labels = labels[idxs]
        mask_pred = mask_pred[idxs]

        inst_idxs = torch.arange(
            1, mask_pred.shape[0]+1, device=mask_pred.device).view(-1, 1)
        insts = inst_idxs * mask_pred
        things_inst_mask, idxs = insts.max(axis=0)
        things_sem_mask = labels[idxs]+1

        inst_idxs, num_pts = things_inst_mask.unique(return_counts=True)
        for inst, pts in zip(inst_idxs, num_pts):
            if pts <= self.test_cfg.npoint_thr and inst != 0:
                things_inst_mask[things_inst_mask == inst] = 0

        things_inst_mask = torch.unique(
            things_inst_mask, return_inverse=True)[1]
        things_inst_mask[things_inst_mask != 0] += len(stuff_cls) - 1
        things_sem_mask[things_inst_mask == 0] = 0
      
        sem_map_src_mapping[things_inst_mask != 0] = 0
        sem_map[things_inst_mask != 0] = 0
        sem_map += things_inst_mask
        sem_map_src_mapping += things_sem_mask
        return sem_map_src_mapping, sem_map
    
    def pred_pan_sem(self, pred_masks, pred_scores, #pred_labels,
                 superpoints, sem_res, coordinates, ground_z_max, queries):
        """Predict panoptic masks for a single scene.
        
        Args:
            pred_masks (Tensor): of shape (n_queries, n_points).
            pred_scores (Tensor): of shape (n_queris, 1).
            pred_labels (Tensor): of shape (n_queries, n_instance_classes + 1).
            superpoints (Tensor): of shape (n_raw_points,).
        
        Returns:
            Tuple:
                Tensor: semantic mask of shape (n_raw_points,),
                Tensor: instance mask of shape (n_raw_points,).
        """
        stuff_cls = pred_masks.new_tensor(self.test_cfg.stuff_cls).long()
        sem_map = self.pred_sem(
            pred_masks[-self.test_cfg.num_sem_cls + stuff_cls, :], superpoints)
        sem_map_src_mapping = stuff_cls[sem_map]

        n_cls = self.test_cfg.num_sem_cls
        thr = self.test_cfg.pan_score_thr
        mask_pred, labels, scores, queries_select = self.pred_inst_sem_test(
            pred_masks[:-n_cls, :], pred_scores[:-n_cls, :],
            #pred_labels[:-n_cls, :], superpoints, thr)
            superpoints, thr, sem_res, coordinates, ground_z_max, queries)
        
        thing_idxs = torch.zeros_like(labels)
        for thing_cls in self.test_cfg.thing_cls:
            thing_idxs = thing_idxs.logical_or(labels == thing_cls)
        
        mask_pred = mask_pred[thing_idxs]
        scores = scores[thing_idxs]
        labels = labels[thing_idxs]
        queries_select = queries_select[thing_idxs]

        if mask_pred.shape[0] == 0:
            return sem_map_src_mapping, sem_map, queries_select

        scores, idxs = scores.sort()
        labels = labels[idxs]
        mask_pred = mask_pred[idxs]
        queries_select = queries_select[idxs]

        inst_idxs = torch.arange(
            1, mask_pred.shape[0]+1, device=mask_pred.device).view(-1, 1)
        insts = inst_idxs * mask_pred
        things_inst_mask, idxs = insts.max(axis=0)
        things_sem_mask = labels[idxs]+1

        inst_idxs, num_pts = things_inst_mask.unique(return_counts=True)
        # Track which queries are kept
        queries_retained = torch.ones_like(queries_select, dtype=torch.bool)
        for inst, pts in zip(inst_idxs, num_pts):
            if pts <= self.test_cfg.npoint_thr and inst != 0:
                things_inst_mask[things_inst_mask == inst] = 0
                # Mark the corresponding query as removed
                queries_retained[inst-1] = False  # Note: inst-1 is used as inst_idxs starts from 1

        things_inst_mask = torch.unique(
            things_inst_mask, return_inverse=True)[1]
        things_inst_mask[things_inst_mask != 0] += len(stuff_cls) - 1
        things_sem_mask[things_inst_mask == 0] = 0
      
        sem_map_src_mapping[things_inst_mask != 0] = 0
        sem_map[things_inst_mask != 0] = 0
        sem_map += things_inst_mask
        sem_map_src_mapping += things_sem_mask

        # Return queries that were retained (those not deleted)
        queries_select = queries_select[queries_retained]
        return sem_map_src_mapping, sem_map, queries_select

    @staticmethod
    def get_voxel_instance_labels(pts_instance_mask, voxel_superpoints):
        """Aggregate instance labels for each voxel.
        
        Args:
            pts_instance_mask (Tensor): Instance labels for each point (n_raw_points,).
            voxel_superpoints (Tensor): Voxel indices for each point (n_raw_points,).
        
        Returns:
            voxel_instance_labels (Tensor): Aggregated instance labels for each voxel.
        """
        # Treat the background (-1) points as a new instance, for proper aggregation
        instance_mask_clone = pts_instance_mask.clone()
        background_label = None
        if torch.any(instance_mask_clone == -1):
            background_label = torch.max(instance_mask_clone) + 1
            instance_mask_clone[instance_mask_clone == -1] = background_label
        
        _, instance_mask_clone = torch.unique(instance_mask_clone, return_inverse=True, sorted=True)
        # Convert the instance labels to one-hot encoding
        one_hot_inst_mask = torch.nn.functional.one_hot(instance_mask_clone)

        _, inverse_indices = torch.unique(voxel_superpoints, return_inverse=True, sorted=True)

        # Use scatter_add to aggregate one-hot labels for each voxel
        voxel_instance_counts = scatter_add(one_hot_inst_mask.float(), inverse_indices, dim=0)
        
        # Determine the most frequent instance label in each voxel (argmax along the label dimension)
        voxel_instance_labels = torch.argmax(voxel_instance_counts, dim=-1)
        
        # Convert background label back to -1, if background_label exists
        if background_label is not None:
            voxel_instance_labels[voxel_instance_labels == background_label] = -1
        
        return voxel_instance_labels
    
    @staticmethod
    def get_voxel_vote_labels(vote_label, pts_instance_mask, voxel_superpoints, voxel_main_instance):
        """Aggregate vote labels (offsets) for each voxel based on the main instance.
        
        Args:
            vote_label (Tensor): Offset vectors for each point (n_raw_points, 3).
            pts_instance_mask (Tensor): Instance labels for each point (n_raw_points,).
            voxel_superpoints (Tensor): Voxel indices for each point (n_raw_points,).
            voxel_main_instance (Tensor): The main instance (majority) for each voxel.
        
        Returns:
            voxel_vote_labels (Tensor): Aggregated vote labels (offsets) for the main instance in each voxel.
        """
        _, voxel_superpoints = torch.unique(voxel_superpoints, return_inverse=True, sorted=True)
        _, pts_instance_mask = torch.unique(pts_instance_mask, return_inverse=True, sorted=True)

        
        # Create a unique key for (voxel_superpoints, pts_instance_mask) to distinguish different instances within each voxel
        combined_idx = voxel_superpoints * (pts_instance_mask.max() + 1) + pts_instance_mask
        
        # Sum vote_label offsets for each instance in each voxel
        vote_label_sum = scatter_add(vote_label, combined_idx, dim=0)
        
        # Count the number of points for each instance in each voxel
        instance_counts = scatter_add(torch.ones_like(pts_instance_mask.float()), combined_idx, dim=0)

        # Calculate the average vote_label for each instance in each voxel
        avg_vote_label = vote_label_sum / instance_counts.unsqueeze(-1).clamp(min=1)

        # Now map voxel_main_instance to the correct instance in each voxel
        # For each voxel, create a unique key for (voxel_superpoints, voxel_main_instance)
        voxel_main_idx = torch.arange(voxel_superpoints.max() + 1).to(voxel_main_instance.device) * (pts_instance_mask.max() + 1) + voxel_main_instance

        # Select the average vote label for the main instance in each voxel
        voxel_vote_labels = avg_vote_label[voxel_main_idx]

        return voxel_vote_labels

    @staticmethod
    def get_gt_semantic_masks(mask_src, sp_pts_mask, num_classes):    
        """Create ground truth semantic masks.
        
        Args:
            mask_src (Tensor): of shape (n_raw_points, 1).
            sp_pts_mask (Tensor): of shape (n_raw_points, 1).
            num_classes (Int): number of classes.
        
        Returns:
            sp_masks (Tensor): semantic mask of shape (num_classes, n_points).
        """

        # Convert mask_src to one-hot encoding
        mask = torch.nn.functional.one_hot(mask_src, num_classes=num_classes).float()

        # Aggregate class counts for each voxel
        sp_masks = scatter_add(mask, sp_pts_mask, dim=0)

        # Determine the class with the maximum count in each voxel
        sp_masks = sp_masks.argmax(dim=-1)

        # Convert the result back to one-hot encoding
        sp_masks = torch.nn.functional.one_hot(sp_masks, num_classes=num_classes).float()

        # Transpose to get the shape (num_classes, n_points)
        sp_masks = sp_masks.T

        # Ensure the output dimensions match the expected shape
        assert sp_masks.shape == (num_classes, sp_pts_mask.max().item() + 1)

        return sp_masks

    @staticmethod
    def get_gt_inst_masks(mask_src, sp_pts_mask):
        """Create ground truth instance masks.
        
        Args:
            mask_src (Tensor): of shape (n_raw_points, 1).
            sp_pts_mask (Tensor): of shape (n_raw_points, 1).
        
        Returns:
            sp_masks (Tensor): semantic mask of shape (n_points, num_inst_obj).
        """
        mask = mask_src.clone()
        if torch.sum(mask == -1) != 0:
            mask[mask == -1] = torch.max(mask) + 1
            mask = torch.nn.functional.one_hot(mask)[:, :-1]
        else:
            mask = torch.nn.functional.one_hot(mask)

        mask = mask.T
        sp_masks = scatter_mean(mask, sp_pts_mask, dim=-1)
        sp_masks = sp_masks > 0.5

        return sp_masks
    
    @staticmethod
    def filter_stuff_masks(batch_data_samples_i, stuff_classes, ratio_inspoint):
        labels_3d = batch_data_samples_i.labels_3d
        sp_inst_masks = batch_data_samples_i.sp_inst_masks

        stuff_classes_tensor = torch.tensor(stuff_classes, device=labels_3d.device)

        mask = torch.isin(labels_3d, stuff_classes_tensor)
        indices_to_keep = ~mask

        filtered_labels_3d = labels_3d[indices_to_keep]

        filtered_sp_inst_masks = sp_inst_masks[indices_to_keep]

        ratio_tensor = torch.zeros(len(labels_3d), device=labels_3d.device)
        for i, idx in enumerate(labels_3d):
            ratio_tensor[i] = ratio_inspoint[i]
        ratio_subset = ratio_tensor[indices_to_keep]

        return filtered_labels_3d, filtered_sp_inst_masks, ratio_subset
    
    @staticmethod
    def generate_cylindrical_regions(points, radius, step_size):
        x_coords = points[:, 0].cpu()  
        y_coords = points[:, 1].cpu() 

        x_min, x_max = x_coords.min().item(), x_coords.max().item()
        y_min, y_max = y_coords.min().item(), y_coords.max().item()

        regions = []
        x = x_min
        while x <= x_max:
            y = y_min
            while y <= y_max:
                regions.append((x, y))
                y += step_size
            x += step_size

        return regions

    @staticmethod
    def grid_sample_old(points, indices, grid_size):
        scaled_points = points / grid_size
        grid_points = torch.floor(scaled_points).int()
        
        # Use unique to find indices of each voxel
        unique_grid_points, inverse_indices = torch.unique(grid_points, return_inverse=True, dim=0)

        # Calculate the mean coordinates for each voxel
        unique_points = torch.zeros((len(unique_grid_points), points.size(1)), dtype=points.dtype, device=points.device)
        unique_indices = torch.zeros(len(unique_grid_points), dtype=indices.dtype, device=indices.device)
        for i in range(len(unique_grid_points)):
            mask = (inverse_indices == i)
            unique_points[i] = points[mask].mean(dim=0)
            unique_indices[i] = indices[mask][0]  # Just pick one of the indices in the voxel

        return unique_points, unique_indices

    @staticmethod
    def grid_sample(points: torch.Tensor,
                    indices: torch.Tensor,
                    grid_size: float):
        """
        Voxel‑downsample point cloud by averaging points in each voxel.

        Args
        ----
        points  : (N, 3)  xyz or xyzf  GPU tensor
        indices : (N,)    original indices (int64 / int32) GPU tensor
        grid_size : float voxel size

        Returns
        -------
        vox_points  : (M, 3)   averaged coords per voxel (same dtype/device)
        vox_indices : (M,)     one representative original index per voxel
        """
        # 1. voxel coordinate (int32)
        voxel = torch.floor(points / grid_size).to(torch.int32)          # (N,3)

        # 2. find unique voxels
        uniq, inverse = torch.unique(voxel, return_inverse=True, dim=0)   # (N,) inverse ∈ [0,M)

        M = uniq.size(0)

        # 3. scatter‑add coords  (sum / count → mean)
        ones   = torch.ones_like(inverse, dtype=points.dtype)             # (N,)

        sum_xyz = torch.zeros((M, points.size(1)), device=points.device, dtype=points.dtype)
        cnt_xyz = torch.zeros(M, device=points.device, dtype=points.dtype)

        sum_xyz.index_add_(0, inverse, points)        # Σ xyz
        cnt_xyz.index_add_(0, inverse, ones)          # Σ 1

        vox_points = sum_xyz / cnt_xyz.unsqueeze(1)   # mean

        # 4. pick a representative original index  
        vox_indices = torch.full((M,), -1, device=indices.device, dtype=indices.dtype)
        vox_indices.index_copy_(0, inverse, indices)

        return vox_points, vox_indices


    @staticmethod
    def points_random_sampling(points, indices, num_points):
        choices = np.random.choice(len(points), num_points, replace=False)
        sampled_points = points[choices]
        sampled_indices = indices[choices]
        return sampled_points, sampled_indices

    @staticmethod
    def nearest_neighbor_mapping(pc1 : torch.Tensor,
                             pc3 : torch.Tensor,
                             preds: torch.Tensor | np.ndarray,
                             chunk: int = 20_000) -> torch.Tensor:
        # GPU Tensor
        if isinstance(preds, np.ndarray):
            preds = torch.from_numpy(preds).to(pc3.device, non_blocking=True)

        if preds.ndim == 1:
            preds = preds.unsqueeze(0)            # (1,N3)

        K, N3  = preds.shape
        N1     = pc1.size(0)
        out    = torch.empty((K, N1), dtype=preds.dtype, device=preds.device)

        for s in range(0, N1, chunk):
            e   = min(s + chunk, N1)
            nn  = torch.cdist(pc1[s:e].float(), pc3.float()).argmin(dim=1)  # (c,)
            out[:, s:e] = preds[:, nn]     # (K,c)

        return out.squeeze(0) if K == 1 else out

    @staticmethod
    def nearest_neighbor_mapping_2(pc1: torch.Tensor,
                               pc3: torch.Tensor,
                               preds: torch.Tensor,
                               chunk: int = 20_000) -> torch.Tensor:

        if isinstance(preds, np.ndarray):                     # keep downstream happy
            preds = torch.as_tensor(preds, device=pc3.device)

        if preds.dim() == 1:                                  # → (1, N3)
            preds = preds.unsqueeze(0)

        K, N3 = preds.shape
        N1    = pc1.shape[0]
        out   = torch.empty((K, N1), dtype=preds.dtype, device=preds.device)

        for s in range(0, N1, chunk):
            e   = min(s + chunk, N1)
            # (c, 3) × (N3, 3) → (c, N3)
            d   = torch.cdist(pc1[s:e].float(), pc3.float())   # fits in GPU
            nn  = d.argmin(dim=1)                              # (c,)
            out[:, s:e] = preds[:, nn]                         # gather once

        return out.squeeze(0) if K == 1 else out


    @staticmethod
    def vote_semantic_labels(all_votes: list,
                              ids:    torch.Tensor | np.ndarray,
                              sem:    torch.Tensor | np.ndarray):
        """
        all_votes : List[List[int]] len == N_total
        ids, sem  : (N_pts,)
        """
        if torch.is_tensor(ids):
            ids = ids.cpu().numpy()
        if torch.is_tensor(sem):
            sem = sem.cpu().numpy()

        for idx, lab in zip(ids, sem):
            all_votes[int(idx)].append(int(lab))
        return all_votes

    @staticmethod
    def region_merging(all_pre_ins, max_instance, pre_ins, originids):
        idx = np.argwhere(all_pre_ins[originids] != -1)  # has label
        idx2 = np.argwhere(all_pre_ins[originids] == -1)  # no label

        if len(idx) == 0:
            mask_valid = pre_ins != -1
            all_pre_ins[originids[mask_valid]] = pre_ins[mask_valid] + max_instance
            max_instance = max_instance + len(np.unique(pre_ins[mask_valid]))
        elif len(idx2) == 0:
            return all_pre_ins, max_instance
        else:
            new_label = pre_ins.reshape(-1)
            unique_labels = np.unique(new_label)
        
            # Ignore the background label (-1)
            unique_labels = unique_labels[unique_labels != -1]
            
            for ii_idx in unique_labels:
            #for ii_idx in np.unique(new_label):
                new_label_ii_idx = originids[np.argwhere(new_label == ii_idx).reshape(-1)]
                #new_has_old_idx = new_label_ii_idx[np.argwhere(all_pre_ins[new_label_ii_idx] != -1)]
                #new_not_old_idx = new_label_ii_idx[np.argwhere(all_pre_ins[new_label_ii_idx] == -1)]

                new_has_old_idx = new_label_ii_idx[all_pre_ins[new_label_ii_idx] != -1]
                new_not_old_idx = new_label_ii_idx[all_pre_ins[new_label_ii_idx] == -1]

                #has_old_idx_mask = all_pre_ins[new_label_ii_idx] != -1
                #new_has_old_idx = new_label_ii_idx[has_old_idx_mask]
                #new_not_old_idx = new_label_ii_idx[~has_old_idx_mask]

                if len(new_has_old_idx) == 0:
                    all_pre_ins[new_not_old_idx] = max_instance
                    max_instance += 1
                elif len(new_not_old_idx) == 0:
                    continue
                else:
                    old_labels_ii = all_pre_ins[new_has_old_idx]
                    un = np.unique(old_labels_ii)
                    max_iou_ii = 0
                    max_iou_ii_oldlabel = 0
                    for g in un:
                        #idx_old_all = originids[np.argwhere(all_pre_ins[originids] == g).reshape(-1)]
                        idx_old_all = np.argwhere(all_pre_ins == g).reshape(-1)
                        inter_label_idx = np.intersect1d(idx_old_all, new_label_ii_idx)
                        #union_label_idx = np.union1d(idx_old_all, new_label_ii_idx)
                        iou1 = float(inter_label_idx.size) / float(idx_old_all.size)
                        iou2 = float(inter_label_idx.size) / float(new_label_ii_idx.size)
                        iou = max(iou1, iou2)
                        #iou = float(inter_label_idx.size) / float(union_label_idx.size)

                        if iou > max_iou_ii:
                            max_iou_ii = iou
                            max_iou_ii_oldlabel = g

                    if max_iou_ii > 0.3:
                        all_pre_ins[new_not_old_idx] = max_iou_ii_oldlabel
                    else:
                        all_pre_ins[new_not_old_idx] = max_instance
                        max_instance += 1

        return all_pre_ins, max_instance

    @staticmethod
    def save_ply(points, semantic_pred, instance_pred, filename, semantic_gt=None, instance_gt=None):
        from plyfile import PlyData, PlyElement
        output_dir = os.path.dirname(filename)
        os.makedirs(output_dir, exist_ok=True)
        
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), 
                ('semantic_pred', 'i4'), ('instance_pred', 'i4')]
        
        if semantic_gt is not None and instance_gt is not None:
            dtype += [('semantic_gt', 'i4'), ('instance_gt', 'i4')]
            vertex = np.array([tuple(points[i]) + (semantic_pred[i], instance_pred[i], semantic_gt[i], instance_gt[i]) for i in range(points.shape[0])],
                            dtype=dtype)
        else:
            vertex = np.array([tuple(points[i]) + (semantic_pred[i], instance_pred[i]) for i in range(points.shape[0])],
                            dtype=dtype)

        el = PlyElement.describe(vertex, 'vertex')
        PlyData([el], text=True).write(filename)
    
    @staticmethod
    def save_ply_2(points, instance_pred, filename):
        from plyfile import PlyData, PlyElement
        output_dir = os.path.dirname(filename)
        os.makedirs(output_dir, exist_ok=True)
        
        # Filter out points with instance_pred == -1
        valid_mask = instance_pred != -1
        valid_points = points[valid_mask]
        valid_instance_pred = instance_pred[valid_mask]
        
        # Define the dtype for the vertex elements
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('instance_pred', 'i4')]
        
        # Create an array of vertices
        vertex = np.array([tuple(valid_points[i]) + (valid_instance_pred[i],) for i in range(valid_points.shape[0])], dtype=dtype)

        # Describe the elements and save the ply file
        el = PlyElement.describe(vertex, 'vertex')
        PlyData([el], text=True).write(filename)

    @staticmethod
    def save_ply_2_withscore(points, instance_pred, filename, scores):
        from plyfile import PlyData, PlyElement
        output_dir = os.path.dirname(filename)
        os.makedirs(output_dir, exist_ok=True)
        
        # Filter out points with instance_pred == -1
        valid_mask = instance_pred != -1
        valid_points = points[valid_mask]
        valid_instance_pred = instance_pred[valid_mask]
        valid_scores = scores[valid_mask]
        
        # Define the dtype for the vertex elements
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('instance_pred', 'i4'), ('score', 'f4')]
        
        # Create an array of vertices
        vertex = np.array([tuple(valid_points[i]) + (valid_instance_pred[i], valid_scores[i]) for i in range(valid_points.shape[0])], dtype=dtype)

        # Describe the elements and save the ply file
        el = PlyElement.describe(vertex, 'vertex')
        PlyData([el], text=True).write(filename)
    
    @staticmethod
    def compute_mean_cov(features, labels):
        # features: NxD tensor, where N is the number of points, D is the embedding dimension
        # labels: N tensor, the instance label for each point
        unique_labels = torch.unique(labels)
        mean_cov_dict = {}
        
        for label in unique_labels:
            # Get the points belonging to this instance
            instance_points = features[labels == label]
            
            if instance_points.shape[0] > 1:
                # Calculate the mean vector (mu)
                mu = instance_points.mean(dim=0)
                
                # Calculate the covariance matrix (Sigma)
                cov = torch.cov(instance_points.T)
            else:
                # If only one point, set cov as a zero matrix
                mu = instance_points[0]
                cov = torch.zeros((features.shape[1], features.shape[1]), device=features.device)
            mean_cov_dict[label.item()] = (mu, cov)

        return mean_cov_dict

    
    @staticmethod
    def compute_mahalanobis_distances(features, labels, mean_cov_dict):
        num_points = features.shape[0]
        distances = torch.zeros(num_points, device=features.device)
        
        # Retrieve the mean and covariance matrix for each label and batch them
        unique_labels = torch.unique(labels)
        num_labels = unique_labels.size(0)
        
        mu_list = []
        cov_inv_list = []
        
        # Preprocessing: compute the inverse of all covariance matrices
        for label in unique_labels:
            mu, cov = mean_cov_dict[label.item()]
            
            # Add a small diagonal matrix to prevent singular matrix issues
            cov += torch.eye(cov.shape[0]).to(cov.device) * 1e-6
            
            # Compute the inverse matrix
            cov_inv = torch.inverse(cov)
            
            mu_list.append(mu)
            cov_inv_list.append(cov_inv)
        
        # Convert lists to tensors
        mu_tensor = torch.stack(mu_list)  # (num_labels, D)
        cov_inv_tensor = torch.stack(cov_inv_list)  # (num_labels, D, D)
        
        # Find the corresponding mean and inverse covariance matrix for each point based on its label
        label_indices = torch.searchsorted(unique_labels, labels)
        
        # Get the mean and inverse covariance matrix for each point
        mu_for_points = mu_tensor[label_indices]  # (N, D)
        cov_inv_for_points = cov_inv_tensor[label_indices]  # (N, D, D)
        
        # Compute (q_i - mu)
        delta = features - mu_for_points  # (N, D)
        
        # Compute Mahalanobis distance using batch operations
        distances = torch.einsum('nd,ndd,nd->n', delta, cov_inv_for_points, delta)  # (N,)
        
        # Ensure distances are non-negative
        distances = torch.clamp(distances, min=0)
        
        return torch.sqrt(distances)

    @staticmethod
    def compute_scores(distances):
        # Compute the scores based on Mahalanobis distance
        scores = torch.exp(-distances**2)
        return scores
    
    @staticmethod
    def compute_mean(embed_logits, labels):
        """
        Compute the mean vector (mu) for each instance.
        :param embed_logits: N x D tensor, where N is the number of points and D is the feature dimension
        :param labels: N tensor, where each value is the instance label for each point
        :return: Mean vector for each instance
        """
        num_classes = labels.max().item() + 1
        one_hot_labels = torch.nn.functional.one_hot(labels, num_classes=num_classes).float()  # (N, num_labels)

        # One-hot encode the labels
        #one_hot_labels = torch.nn.functional.one_hot(labels, num_classes=num_labels).float()  # (N, num_labels)
        
        # Count the number of points per label
        count_per_label = one_hot_labels.sum(dim=0).unsqueeze(-1)  # (num_labels, 1)
        
        # Sum the feature vectors for each label
        sum_per_label = torch.matmul(one_hot_labels.T, embed_logits)  # Equivalent to einsum

        #sum_per_label = torch.einsum('nd,nl->ld', embed_logits, one_hot_labels)  # (num_labels, D)
        
        # Calculate the mean vector for each instance
        mean_per_label = sum_per_label / count_per_label  # (num_labels, D)
        
        return mean_per_label, torch.unique(labels)

    @staticmethod
    def compute_euclidean_distances(embed_logits, labels, mean_per_label, unique_labels):
        """
        Compute the Euclidean distance between each point's feature vector and its corresponding instance mean vector.
        :param embed_logits: N x D tensor of feature vectors
        :param labels: N tensor of instance labels
        :param mean_per_label: Mean vector for each instance
        :param unique_labels: Unique labels for each instance
        :return: Euclidean distance for each point
        """
        # Convert labels to indices corresponding to the unique labels
        label_indices = torch.searchsorted(unique_labels, labels)
        
        # Retrieve the mean vector for each point based on its label
        mu_for_points = mean_per_label[label_indices]  # (N, D)
        
        # Compute the Euclidean distance between each point and the corresponding mean vector
        distances = torch.norm(embed_logits - mu_for_points, dim=-1)  # (N,)
        
        return distances

    @staticmethod
    def compute_scores_2(distances):
        """
        Convert Euclidean distances to scores, where a smaller distance results in a higher score.
        :param distances: Euclidean distance for each point
        :return: Scores in the range [0, 1]
        """
        return torch.exp(-distances)  # The smaller the distance, the closer the score is to 1

    @staticmethod
    def normalize_scores_per_instance(scores, labels):
        """
        Normalize the scores for each instance separately to the range [0, 1].
        :param scores: N tensor of scores for each point.
        :param labels: N tensor of instance labels for each point.
        :return: Normalized scores in the range [0, 1].
        """
        unique_labels = torch.unique(labels)
        
        for label in unique_labels:
            # Get the mask for points belonging to the current instance
            mask = labels == label
            
            # Get the scores for the current instance
            instance_scores = scores[mask]
            
            # Min-max normalization: (score - min) / (max - min)
            min_score = instance_scores.min()
            max_score = instance_scores.max()
            
            if max_score > min_score:
                # Normalize if there is a range
                scores[mask] = (instance_scores - min_score) / (max_score - min_score)
            else:
                # If all scores are the same, set them to 1 (since all distances are the same)
                scores[mask] = 1.0
        
        return scores
    
    @staticmethod
    def save_ply_with_logits(points, offset_logits, embed_logits, bi_semantic_logits, semantic_logits, voxel_instance_labels, voxel_semantic_labels, scores_embed, qscore_logits, filename):
        from plyfile import PlyData, PlyElement
        output_dir = os.path.dirname(filename)
        os.makedirs(output_dir, exist_ok=True)
        
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),  
                ('offset_x', 'f4'), ('offset_y', 'f4'), ('offset_z', 'f4'),  
                ('embed_0', 'f4'), ('embed_1', 'f4'), ('embed_2', 'f4'), ('embed_3', 'f4'), ('embed_4', 'f4'),
                ('bi_semantic_0', 'f4'), ('bi_semantic_1', 'f4'),  
                ('semantic_0', 'f4'), ('semantic_1', 'f4'), ('semantic_2', 'f4'),
                ('ins_label', 'f4'), ('sem_label', 'f4'), ('score_embed', 'f4'), ('score_pre', 'f4')] 

        vertex = np.array([
            tuple(points[i]) + 
            tuple(offset_logits[i]) + 
            tuple(embed_logits[i]) + 
            tuple(bi_semantic_logits[i]) + 
            tuple(semantic_logits[i]) +
            (voxel_instance_labels[i].item(),) +
            (voxel_semantic_labels[i].item(),) +
            (scores_embed[i].item(),) +
            (qscore_logits[i].item(),)
            for i in range(points.shape[0])
        ], dtype=dtype)

        el = PlyElement.describe(vertex, 'vertex')
        PlyData([el], text=True).write(filename)

    @staticmethod
    def save_ply_withscore(points, semantic_pred, instance_pred, scores, filename, semantic_gt=None, instance_gt=None):
        from plyfile import PlyData, PlyElement
        output_dir = os.path.dirname(filename)
        os.makedirs(output_dir, exist_ok=True)
        
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), 
                ('semantic_pred', 'i4'), ('instance_pred', 'i4'), ('score', 'f4')]
        
        if semantic_gt is not None and instance_gt is not None:
            dtype += [('semantic_gt', 'i4'), ('instance_gt', 'i4')]
            vertex = np.array([tuple(points[i]) + (semantic_pred[i], instance_pred[i], scores[i], semantic_gt[i], instance_gt[i]) for i in range(points.shape[0])],
                            dtype=dtype)
        else:
            vertex = np.array([tuple(points[i]) + (semantic_pred[i], instance_pred[i], scores[i]) for i in range(points.shape[0])],
                            dtype=dtype)

        el = PlyElement.describe(vertex, 'vertex')
        PlyData([el], text=True).write(filename)

    @staticmethod
    def save_predictions(points, semantic_pred, instance_pred, scores, filename, semantic_gt=None, instance_gt=None):
        from plyfile import PlyData, PlyElement

        output_dir = os.path.dirname(filename)
        os.makedirs(output_dir, exist_ok=True)
        
        # Extract base filename and index
        match = re.search(r'_(\d+)\.ply$', filename)
        if match:
            num = int(match.group(1)) + 1
            base_name = filename[:match.start(1)]
        else:
            num = 1
            base_name = filename.replace('.ply', '')
            #if not base_name.endswith('_'):
            #    base_name += '_'

        # Ensure "predictions" does not get repeated in filename
        if "predictions" in base_name:
            base_name = re.sub(r'_predictions_', '', base_name)  # Remove trailing "_predictions" if it exists

        new_filename = f"{base_name}_{num}.ply"
        new_filename_filtered = f"{base_name}_predictions_{num}.ply"

        # Determine previous predictions file
        prev_predictions_filename = f"{base_name}_predictions_{num-1}.ply"

        # If previous predictions file exists, load its semantic_pred
        if os.path.exists(prev_predictions_filename):
            print(f"Loading semantic_pred from {prev_predictions_filename}")
            plydata = PlyData.read(prev_predictions_filename)
            prev_semantic_pred = np.array(plydata['vertex']['semantic_pred'])  # 读取存储的 semantic_pred
            semantic_pred = prev_semantic_pred  # Override input semantic_pred

        # Filter points that meet the condition
        mask = (semantic_pred != 0) & (instance_pred == -1)
        points_filtered = points[mask]
        semantic_pred_filtered = semantic_pred[mask]  # 也保存 semantic_pred
        semantic_gt_filtered = semantic_gt[mask] if semantic_gt is not None else None
        instance_gt_filtered = instance_gt[mask] if instance_gt is not None else None

        # Keep points that do not meet the condition
        points_remain = points[~mask]
        semantic_pred_remain = semantic_pred[~mask]
        instance_pred_remain = instance_pred[~mask]
        scores_remain = scores[~mask]
        semantic_gt_remain = semantic_gt[~mask] if semantic_gt is not None else None
        instance_gt_remain = instance_gt[~mask] if instance_gt is not None else None

        # Save the unfiltered point cloud only if it contains points
        if points_remain.shape[0] > 0:
            dtype_remain = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                            ('semantic_pred', 'i4'), ('instance_pred', 'i4'), ('score', 'f4')]
            if semantic_gt is not None and instance_gt is not None:
                dtype_remain += [('semantic_gt', 'i4'), ('instance_gt', 'i4')]
                vertex_remain = np.array(
                    [tuple(points_remain[i]) + (semantic_pred_remain[i], instance_pred_remain[i], scores_remain[i], semantic_gt_remain[i], instance_gt_remain[i])
                    for i in range(points_remain.shape[0])], dtype=dtype_remain)
            else:
                vertex_remain = np.array(
                    [tuple(points_remain[i]) + (semantic_pred_remain[i], instance_pred_remain[i], scores_remain[i])
                    for i in range(points_remain.shape[0])], dtype=dtype_remain)

            el_remain = PlyElement.describe(vertex_remain, 'vertex')
            PlyData([el_remain], text=False).write(new_filename)

        # Save the filtered point cloud (with semantic_pred)
        if points_filtered.shape[0] > 0:
            dtype_filtered = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                            ('semantic_pred', 'i4'), ('semantic_seg', 'i4'), ('treeID', 'i4')]  # 添加 semantic_pred
            vertex_filtered = np.array(
                [tuple(points_filtered[i]) + (semantic_pred_filtered[i], semantic_gt_filtered[i]+1, instance_gt_filtered[i])
                for i in range(points_filtered.shape[0])], dtype=dtype_filtered)

            el_filtered = PlyElement.describe(vertex_filtered, 'vertex')
            PlyData([el_filtered], text=False).write(new_filename_filtered)


    @staticmethod
    def finalize_semantic_labels_old(all_pre_sem):
        from collections import Counter
        final_semantic_labels = np.full(len(all_pre_sem), -1)
        for i, labels in enumerate(all_pre_sem):
            if labels:
                final_semantic_labels[i] = Counter(labels).most_common(1)[0][0]
        return final_semantic_labels

    @staticmethod
    def finalize_semantic_labels(all_pre_sem: list[list[int]]) -> np.ndarray:

        lens = np.fromiter((len(v) for v in all_pre_sem), dtype=np.int32,
                        count=len(all_pre_sem))                 # (N,)

        if lens.max() == 0:                                        
            return np.full(len(all_pre_sem), -1, dtype=np.int32)

        offsets = np.cumsum(lens, dtype=np.int64)                  # (N,)
        flat    = np.fromiter((lab for sub in all_pre_sem for lab in sub),
                            dtype=np.int32,
                            count=lens.sum())                    # (ΣL,)

        starts = np.empty_like(offsets)
        starts[0] = 0
        starts[1:] = offsets[:-1]

        out = np.full(len(all_pre_sem), -1, dtype=np.int32)
        for idx, (s, e) in enumerate(zip(starts, offsets)):
            if s == e:         
                continue
            slice_vals = flat[s:e]
            binc = np.bincount(slice_vals)
            out[idx] = binc.argmax()

        return out

    
    @staticmethod
    def merge_overlapping_instances(all_pre_ins, best_masks, iou_threshold=0.6):
        """
        Merge overlapping instances based on IoU.

        Args:
            all_pre_ins (numpy.ndarray): Array containing instance labels for each point.
            best_masks (list): List of tuples, each containing (mask_points, instance_id).
            iou_threshold (float): IoU threshold for merging instances.

        Returns:
            numpy.ndarray: Array containing the merged instance labels for each point.
        """
        from scipy.sparse import csr_matrix

        # Create a sparse matrix for each mask using csr_matrix
        num_points = all_pre_ins.shape[0]
        num_masks = len(best_masks)
        data = []
        row_indices = []
        col_indices = []

        for idx, (mask_points, instance_id, score) in enumerate(best_masks):
            data.extend([1] * len(mask_points))
            row_indices.extend(mask_points)
            col_indices.extend([idx] * len(mask_points))

        mask_matrix = csr_matrix((data, (row_indices, col_indices)), shape=(num_points, num_masks), dtype=np.float32)

        # Compute the IoU between masks
        intersection = mask_matrix.T @ mask_matrix
        mask_sizes = mask_matrix.sum(axis=0).A1
        union = mask_sizes[:, None] + mask_sizes - intersection

        # Ensure no division by zero
        union[union == 0] = 1

        iou = intersection / union

        print(f"Computed IoU matrix:\n{iou}")

        # Use Union-Find to manage merging of masks
        uf = UnionFind(num_masks)
        for i in range(num_masks):
            for j in range(i + 1, num_masks):
                if iou[i, j] > iou_threshold:
                    print(f"Merging instances {best_masks[i][1]} and {best_masks[j][1]} with IoU {iou[i, j]}")
                    uf.union(i, j)

        # Map each mask to its root
        #merged_instance_labels = np.copy(all_pre_ins)
        #for i in range(num_masks):
        #    root = uf.find(i)
        #    instance_id_root = best_masks[root][1]
        #    instance_id_i = best_masks[i][1]
        #    merged_instance_labels[merged_instance_labels == instance_id_i] = instance_id_root
        #return merged_instance_labels

        # Update masks dynamically after merging
        merged_masks = []
        merged_instance_labels = np.copy(all_pre_ins)

        for i in range(num_masks):
            root = uf.find(i)
            if root == i:  # If this is the root, create a new merged mask
                merged_points = np.unique(np.concatenate([best_masks[k][0] for k in range(num_masks) if uf.find(k) == i]))
                merged_instance_id = best_masks[i][1]  # Use the instance_id of the root
                merged_score = max([best_masks[k][2] for k in range(num_masks) if uf.find(k) == i])  # Take the max score
                merged_masks.append((merged_points, merged_instance_id, merged_score))

                # Update point-wise labels
                merged_instance_labels[merged_points] = merged_instance_id

        return merged_instance_labels, merged_masks

    @staticmethod
    def merge_overlapping_instances_by_score(all_pre_ins,
                                            best_masks,
                                            overlap_threshold=0.30):

        N = all_pre_ins.shape[0]

        merged_instance_labels  = np.full(N, -1, dtype=int)
        merged_instance_scores  = np.full(N, -1.0, dtype=float)

        if not best_masks:
            return merged_instance_labels, [], merged_instance_scores

        best_masks = sorted(best_masks, key=lambda x: -x[2])

        taken_flag = np.zeros(N, dtype=np.bool_)        
        kept_masks = []

        for pts_idx, inst_id, score in best_masks:
            pts_idx = np.asarray(pts_idx, dtype=int)   # 防止 list 进来
            overlap = taken_flag[pts_idx].mean()       # == ratio

            if overlap > overlap_threshold:
                continue          # 丢弃低分

            # 保留 & 写入
            kept_masks.append((pts_idx, inst_id, score))

            merged_instance_labels[pts_idx] = inst_id
            merged_instance_scores[pts_idx] = score
            taken_flag[pts_idx]             = True

        return merged_instance_labels, kept_masks, merged_instance_scores
        
