import torch
import torch.nn as nn

from mmengine.model import BaseModule
from mmdet3d.registry import MODELS

from .disc_ffn import build_disc_ffn_layer
from .query_decoder import SelfAttentionLayer


class FARSCrossAttentionLayer(BaseModule):
    """Baseline cross-attention with an optional geometry bias."""

    def __init__(self,
                 d_model,
                 num_heads,
                 dropout,
                 fix=False,
                 num_semantic_queries=0,
                 forest_rpe_enabled=False,
                 forest_rpe_rho_bins=40,
                 forest_rpe_z_bins=48,
                 forest_rpe_r_bins=48,
                 forest_rpe_rho_step=0.5,
                 forest_rpe_z_step=0.5,
                 forest_rpe_r_step=0.5,
                 fars_max_points_for_geo_bias=50000,
                 fars_geo_query_chunk_size=32):
        super().__init__()
        self.fix = fix
        self.num_heads = int(num_heads)
        self.num_semantic_queries = int(num_semantic_queries)
        self.forest_rpe_enabled = bool(forest_rpe_enabled)
        self.fars_max_points_for_geo_bias = int(fars_max_points_for_geo_bias)

        self.forest_rpe_rho_bins = int(forest_rpe_rho_bins)
        self.forest_rpe_z_bins = int(forest_rpe_z_bins)
        self.forest_rpe_r_bins = int(forest_rpe_r_bins)
        self.forest_rpe_rho_step = float(forest_rpe_rho_step)
        self.forest_rpe_z_step = float(forest_rpe_z_step)
        self.forest_rpe_r_step = float(forest_rpe_r_step)
        self.fars_geo_query_chunk_size = max(1, int(fars_geo_query_chunk_size))

        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Lightweight dual-branch geometry bias: only QxN scalar terms are
        # materialized to keep the decoder close to the baseline cost scale.
        self.cart_weight = nn.Parameter(torch.empty(4, dtype=torch.float32))
        self.cyl_weight = nn.Parameter(torch.empty(4, dtype=torch.float32))
        self.gate_proj = nn.Linear(d_model, 2)
        self.geo_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.eps = 1e-6
        self.init_weights()

    def init_weights(self):
        """Init weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.cart_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cyl_weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate_proj.bias)
        nn.init.zeros_(self.geo_scale)

    def _build_hard_mask_bias(self, mask_prior, dtype):
        if mask_prior.dtype == torch.bool:
            hard_mask = mask_prior.clone()
        else:
            hard_mask = mask_prior < 0.5
        if hard_mask.numel() == 0:
            return hard_mask.to(dtype=dtype)
        full_mask_rows = hard_mask.sum(-1) == hard_mask.shape[-1]
        if full_mask_rows.any():
            hard_mask = hard_mask.clone()
            hard_mask[full_mask_rows] = False
        mask_bias = torch.zeros(
            hard_mask.shape, device=hard_mask.device, dtype=dtype)
        mask_bias.masked_fill_(hard_mask, -1e4)
        return mask_bias

    def _get_num_inst_queries(self, num_queries, query_xyz):
        if query_xyz is not None:
            num_inst_queries = min(int(query_xyz.shape[0]), num_queries)
        elif self.num_semantic_queries > 0:
            num_inst_queries = max(num_queries - self.num_semantic_queries, 0)
        else:
            num_inst_queries = num_queries
        return max(0, min(num_inst_queries, num_queries))

    def _should_use_geometry(self,
                             num_inst_queries,
                             source_xyz,
                             query_xyz,
                             num_points):
        if not self.forest_rpe_enabled:
            return False
        if num_inst_queries == 0:
            return False
        if source_xyz is None or query_xyz is None:
            return False
        if num_points > self.fars_max_points_for_geo_bias:
            return False
        return True

    def _accumulate_geometry_bias(self, attn_bias, query, source_xyz, query_xyz):
        if (attn_bias is None or query.numel() == 0 or source_xyz.numel() == 0 or
                query_xyz.numel() == 0):
            return

        source_xyz = source_xyz.float()
        query_xyz = query_xyz.float()
        query_gate_all = torch.sigmoid(self.gate_proj(query.float()))
        chunk_size = self.fars_geo_query_chunk_size
        rho_step = max(self.forest_rpe_rho_step, self.eps)
        z_step = max(self.forest_rpe_z_step, self.eps)
        r_step = max(self.forest_rpe_r_step, self.eps)

        cart_weight = self.cart_weight.to(device=query.device, dtype=torch.float32)
        cyl_weight = self.cyl_weight.to(device=query.device, dtype=torch.float32)
        geo_scale = self.geo_scale.to(device=query.device, dtype=torch.float32)

        for start in range(0, query.shape[0], chunk_size):
            end = min(start + chunk_size, query.shape[0])
            delta = source_xyz.unsqueeze(0) - query_xyz[start:end].unsqueeze(1)
            dx, dy, dz = delta.unbind(-1)
            rho = torch.sqrt(dx.square() + dy.square() + self.eps)
            r = torch.sqrt(rho.square() + dz.square() + self.eps)

            dx_term = torch.tanh(dx / rho_step)
            dy_term = torch.tanh(dy / rho_step)
            dz_term = torch.tanh(dz / z_step)
            r_term = torch.tanh(r / r_step)
            rho_term = torch.tanh(rho / rho_step)
            sin_term = dy / (rho + self.eps)
            cos_term = dx / (rho + self.eps)

            cart_bias = (
                cart_weight[0] * dx_term +
                cart_weight[1] * dy_term +
                cart_weight[2] * dz_term +
                cart_weight[3] * r_term)
            cyl_bias = (
                cyl_weight[0] * rho_term +
                cyl_weight[1] * sin_term +
                cyl_weight[2] * cos_term +
                cyl_weight[3] * dz_term)

            query_gate = query_gate_all[start:end]
            gate_cart = 1.0 + query_gate[:, 0:1]
            gate_cyl = 1.0 + query_gate[:, 1:2]
            geom_bias = geo_scale * (gate_cart * cart_bias + gate_cyl * cyl_bias)
            attn_bias[start:end].add_(geom_bias.to(dtype=attn_bias.dtype))

    def _build_attn_bias(self,
                         source,
                         query,
                         mask_prior,
                         source_xyz=None,
                         query_xyz=None):
        num_queries = int(query.shape[0])
        num_points = int(source.shape[0])
        if num_queries == 0 or num_points == 0:
            return None

        num_inst_queries = self._get_num_inst_queries(num_queries, query_xyz)
        use_geometry = self._should_use_geometry(
            num_inst_queries, source_xyz, query_xyz, num_points)

        if mask_prior is None and not use_geometry:
            return None

        if mask_prior is not None and mask_prior.dtype == torch.bool and not use_geometry:
            return mask_prior

        if mask_prior is not None:
            attn_bias = self._build_hard_mask_bias(mask_prior, source.dtype)
        else:
            attn_bias = source.new_zeros((num_queries, num_points))

        if not use_geometry:
            return attn_bias

        attn_bias = attn_bias.to(dtype=source.dtype)
        self._accumulate_geometry_bias(
            attn_bias[:num_inst_queries],
            query[:num_inst_queries],
            source_xyz,
            query_xyz[:num_inst_queries])
        return attn_bias

    def forward(self,
                sources,
                queries,
                attn_masks=None,
                source_xyzs=None,
                query_xyzs=None):
        """Forward pass."""
        outputs = []
        for i in range(len(sources)):
            source = sources[i]
            query = queries[i]
            attn_mask = attn_masks[i] if attn_masks is not None else None
            source_xyz = None if source_xyzs is None else source_xyzs[i]
            query_xyz = None
            if query_xyzs is not None and i < len(query_xyzs):
                query_xyz = query_xyzs[i]
            attn_mask = self._build_attn_bias(
                source,
                query,
                attn_mask,
                source_xyz=source_xyz,
                query_xyz=query_xyz)
            output, _ = self.attn(query, source, source, attn_mask=attn_mask)
            if self.fix:
                output = self.dropout(output)
            output = output + query
            if self.fix:
                output = self.norm(output)
            outputs.append(output)
        return outputs


@MODELS.register_module()
class SylvaSeg3DFARSQueryDecoder_XAwarequery(BaseModule):
    """Baseline decoder with geometry-biased cross-attention."""

    requires_query_geometry = True

    def __init__(self, num_layers, num_instance_queries, num_semantic_queries,
                 num_classes, in_channels, d_model, num_heads, hidden_dim,
                 dropout, activation_fn, iter_pred, attn_mask, fix_attention,
                 objectness_flag,
                 forest_rpe_enabled=False,
                 forest_rpe_rho_bins=40,
                 forest_rpe_z_bins=48,
                 forest_rpe_r_bins=48,
                 forest_rpe_rho_step=0.5,
                 forest_rpe_z_step=0.5,
                 forest_rpe_r_step=0.5,
                 fars_max_points_for_geo_bias=50000,
                 fars_geo_query_chunk_size=32,
                 disc_ffn_variant='bsdr',
                 disc_ffn_lambda_init=0.0,
                 disc_ffn_tau_init=1.0,
                 disc_ffn_alpha_p_init=0.0,
                 disc_ffn_proto_min_inst_queries=4,
                 disc_ffn_min_inst_queries=32,
                 disc_ffn_lambda_max=0.5,
                 disc_ffn_alpha_max=0.5,
                 disc_ffn_gate_scale_min=0.5,
                 disc_ffn_gate_scale_max=1.5,
                 disc_ffn_d_hidden_disc=256,
                 **kwargs):
        super().__init__()
        self.objectness_flag = objectness_flag
        self.num_semantic_queries = int(num_semantic_queries)
        self.forest_rpe_enabled = bool(forest_rpe_enabled)
        self.requires_query_geometry = self.forest_rpe_enabled
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, d_model), nn.LayerNorm(d_model), nn.ReLU())
        if num_instance_queries > 0:
            self.query = nn.Embedding(
                num_instance_queries + num_semantic_queries, d_model)
        if num_instance_queries == 0:
            self.query_proj = nn.Sequential(
                nn.Linear(in_channels, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model))
            self.semantic_queries = nn.Embedding(
                num_semantic_queries, in_channels)
        self.cross_attn_layers = nn.ModuleList([])
        self.self_attn_layers = nn.ModuleList([])
        self.ffn_layers = nn.ModuleList([])
        for _ in range(num_layers):
            self.cross_attn_layers.append(
                FARSCrossAttentionLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                    fix=fix_attention,
                    num_semantic_queries=self.num_semantic_queries,
                    forest_rpe_enabled=forest_rpe_enabled,
                    forest_rpe_rho_bins=forest_rpe_rho_bins,
                    forest_rpe_z_bins=forest_rpe_z_bins,
                    forest_rpe_r_bins=forest_rpe_r_bins,
                    forest_rpe_rho_step=forest_rpe_rho_step,
                    forest_rpe_z_step=forest_rpe_z_step,
                    forest_rpe_r_step=forest_rpe_r_step,
                    fars_max_points_for_geo_bias=fars_max_points_for_geo_bias,
                    fars_geo_query_chunk_size=fars_geo_query_chunk_size))
            self.self_attn_layers.append(
                SelfAttentionLayer(d_model, num_heads, dropout))
            self.ffn_layers.append(
                build_disc_ffn_layer(
                    d_model=d_model,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    activation_fn=activation_fn,
                    num_semantic_queries=self.num_semantic_queries,
                    disc_ffn_variant=disc_ffn_variant,
                    disc_ffn_lambda_init=disc_ffn_lambda_init,
                    disc_ffn_tau_init=disc_ffn_tau_init,
                    disc_ffn_alpha_p_init=disc_ffn_alpha_p_init,
                    disc_ffn_min_inst_queries=disc_ffn_min_inst_queries,
                    disc_ffn_lambda_max=disc_ffn_lambda_max,
                    disc_ffn_alpha_max=disc_ffn_alpha_max,
                    disc_ffn_gate_scale_min=disc_ffn_gate_scale_min,
                    disc_ffn_gate_scale_max=disc_ffn_gate_scale_max,
                    disc_ffn_d_hidden_disc=disc_ffn_d_hidden_disc,
                    disc_ffn_proto_min_inst_queries=
                    disc_ffn_proto_min_inst_queries))
        self.out_norm = nn.LayerNorm(d_model)
        if objectness_flag:
            self.out_score = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.x_mask = nn.Sequential(
            nn.Linear(in_channels, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model))
        self.iter_pred = iter_pred
        self.attn_mask = attn_mask

    def _get_queries(self, queries=None, batch_size=None):
        if batch_size is None:
            batch_size = len(queries)

        if hasattr(self, 'semantic_queries'):
            device = self.semantic_queries.weight.device
            empty_dim = self.semantic_queries.embedding_dim
        elif hasattr(self, 'query'):
            device = self.query.weight.device
            empty_dim = self.input_proj[0].in_features
        else:
            device = self.input_proj[0].weight.device
            empty_dim = self.input_proj[0].in_features

        result_queries = []
        for i in range(batch_size):
            if len(queries[i]) != 0:
                device = queries[i].device

        for i in range(batch_size):
            result_query = []
            if hasattr(self, 'query'):
                result_query.append(self.query.weight)
            if queries is not None and hasattr(self, 'query_proj'):
                current_queries = queries[i]
                if len(current_queries) == 0:
                    current_queries = torch.empty(
                        0, empty_dim, device=device)
                if hasattr(self, 'semantic_queries'):
                    semantic_queries = self.semantic_queries.weight.to(
                        current_queries.device)
                    current_queries = torch.cat(
                        (current_queries, semantic_queries), dim=0)
                result_query.append(self.query_proj(current_queries))
            result_queries.append(torch.cat(result_query))
        return result_queries

    def _forward_head(self, queries, mask_feats):
        pred_scores, pred_masks, attn_masks = [], [], []
        for i in range(len(queries)):
            norm_query = self.out_norm(queries[i])
            pred_score = self.out_score(norm_query) if self.objectness_flag \
                else None
            pred_scores.append(pred_score)
            pred_mask = torch.einsum('nd,md->nm', norm_query, mask_feats[i])
            if self.attn_mask:
                attn_mask = (pred_mask.sigmoid() < 0.5).bool()
                attn_mask[torch.where(
                    attn_mask.sum(-1) == attn_mask.shape[-1])] = False
                attn_mask = attn_mask.detach()
                attn_masks.append(attn_mask)
            pred_masks.append(pred_mask)
        attn_masks = attn_masks if self.attn_mask else None
        return pred_scores, pred_masks, attn_masks

    def forward_simple(self, x, queries, source_xyzs=None, query_xyzs=None):
        inst_feats = [self.input_proj(y) for y in x]
        mask_feats = [self.x_mask(y) for y in x]
        queries = self._get_queries(queries, len(x))
        for i in range(len(self.cross_attn_layers)):
            queries = self.cross_attn_layers[i](
                inst_feats,
                queries,
                source_xyzs=source_xyzs,
                query_xyzs=query_xyzs)
            queries = self.self_attn_layers[i](queries)
            queries = self.ffn_layers[i](queries)
        pred_scores, pred_masks, _ = self._forward_head(queries, mask_feats)
        return dict(masks=pred_masks, scores=pred_scores)

    def forward_iter_pred(self, x, queries, source_xyzs=None, query_xyzs=None):
        pred_scores, pred_masks = [], []
        inst_feats = [self.input_proj(y) for y in x]
        mask_feats = [self.x_mask(y) for y in x]
        queries = self._get_queries(queries, len(x))
        pred_score, pred_mask, attn_mask = self._forward_head(
            queries, mask_feats)
        pred_scores.append(pred_score)
        pred_masks.append(pred_mask)
        for i in range(len(self.cross_attn_layers)):
            queries = self.cross_attn_layers[i](
                inst_feats,
                queries,
                attn_mask,
                source_xyzs=source_xyzs,
                query_xyzs=query_xyzs)
            queries = self.self_attn_layers[i](queries)
            queries = self.ffn_layers[i](queries)
            pred_score, pred_mask, attn_mask = self._forward_head(
                queries, mask_feats)
            pred_scores.append(pred_score)
            pred_masks.append(pred_mask)

        aux_outputs = [
            {'masks': masks, 'scores': scores}
            for scores, masks in zip(pred_scores[:-1], pred_masks[:-1])]
        return dict(
            masks=pred_masks[-1],
            scores=pred_scores[-1],
            aux_outputs=aux_outputs)

    def forward(self, x, queries=None, source_xyzs=None, query_xyzs=None):
        if self.iter_pred:
            return self.forward_iter_pred(
                x,
                queries,
                source_xyzs=source_xyzs,
                query_xyzs=query_xyzs)
        return self.forward_simple(
            x,
            queries,
            source_xyzs=source_xyzs,
            query_xyzs=query_xyzs)
