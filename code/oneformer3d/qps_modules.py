import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_cluster import fps


class OffsetGuidedResidualDistance(nn.Module):
    """Learnable residual fusion: embed + alpha * proj(offset)."""

    def __init__(self, embed_dim=5, offset_dim=3, alpha_init=0.1, norm_eps=1e-6):
        super().__init__()
        self.proj = nn.Linear(offset_dim, embed_dim, bias=False)
        nn.init.xavier_uniform_(self.proj.weight, gain=0.01)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.norm_eps = float(norm_eps)

    def forward(self, embed_feat, offset_feat):
        embed_norm = F.normalize(embed_feat, p=2, dim=-1, eps=self.norm_eps)
        offset_norm = F.normalize(offset_feat, p=2, dim=-1, eps=self.norm_eps)
        fused = embed_norm + self.alpha * self.proj(offset_norm)
        return F.normalize(fused, p=2, dim=-1, eps=self.norm_eps)


def build_centroid_offset_targets(voxel_coords, voxel_instance_labels, voxel_size=None):
    """Build per-voxel centroid offset targets.

    Args:
        voxel_coords (Tensor): shape (N, 3). Can be voxel indices or metric coords.
        voxel_instance_labels (Tensor): shape (N,).
        voxel_size (float | None): If provided, `voxel_coords` will be scaled by
            voxel_size to recover metric coordinates from voxel indices.

    Returns:
        Tuple[Tensor, Tensor]:
            - offset targets with shape (N, 3)
            - foreground mask with shape (N,)
    """
    voxel_coords = voxel_coords.float()
    if voxel_size is not None:
        voxel_coords = voxel_coords * float(voxel_size)

    centroid_offset_labels = torch.zeros_like(voxel_coords)
    unique_instances = torch.unique(voxel_instance_labels)
    for inst_id in unique_instances:
        if inst_id < 0:
            continue
        inst_mask = voxel_instance_labels == inst_id
        if inst_mask.any():
            inst_coords = voxel_coords[inst_mask]
            centroid = inst_coords.mean(dim=0)
            centroid_offset_labels[inst_mask] = centroid - inst_coords

    fg_mask = voxel_instance_labels >= 0
    return centroid_offset_labels, fg_mask



class QueryPointSelector(nn.Module):
    """Offset-Guided Residual-Distance (OGRD) query-point selector.

    This is the TAQS sampling space used in the paper: instance embeddings are
    fused with learnable centre-offset residuals, and farthest-point sampling is
    run in that fused space to pick the query points.
    """

    def __init__(self, query_point_num, ogrd_alpha=0.1):
        super().__init__()
        self.query_point_num = query_point_num
        # Kept as an attribute for downstream diagnostics/logging.
        self.fps_mode = 'ogrd'
        self.ogrd_alpha_init = float(ogrd_alpha)
        self.ogrd_fusion = OffsetGuidedResidualDistance(
            embed_dim=5, offset_dim=3, alpha_init=self.ogrd_alpha_init)

    def _fps_by_budget(self, feat, budget):
        if feat.numel() == 0:
            return feat.new_zeros((0,), dtype=torch.long)
        n_points = feat.size(0)
        if budget <= 0:
            return torch.zeros((0,), dtype=torch.long, device=feat.device)
        if n_points <= budget:
            return torch.arange(n_points, device=feat.device)
        ratio = min(float(budget) / float(n_points), 1.0)
        batch_tensor = torch.zeros(
            n_points, dtype=torch.long, device=feat.device)
        sampled = fps(feat, batch_tensor, ratio=ratio)
        if sampled.numel() > budget:
            sampled = sampled[:budget]
        return sampled

    def build_ogrd_features(self, embed_feats, offset_feats):
        return self.ogrd_fusion(embed_feats, offset_feats)

    def select_indices(self, candidate_indices, embed_logits, offset_logits):
        if candidate_indices.numel() <= 1:
            return candidate_indices
        embed_feats = embed_logits[candidate_indices]
        offset_feats = offset_logits[candidate_indices]
        fps_input = self.build_ogrd_features(embed_feats, offset_feats)
        local_indices = self._fps_by_budget(fps_input, self.query_point_num)
        return candidate_indices[local_indices]
