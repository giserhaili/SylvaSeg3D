import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.model import BaseModule


def _get_num_inst_queries(num_queries, num_semantic_queries):
    if num_queries <= 0:
        return 0
    if num_semantic_queries <= 0:
        return num_queries
    return max(0, min(num_queries, num_queries - int(num_semantic_queries)))


def _sanitize_tensor(x, default=0.0, posinf=None, neginf=None):
    if posinf is None:
        posinf = default
    if neginf is None:
        neginf = default
    return torch.nan_to_num(x, nan=default, posinf=posinf, neginf=neginf)


def _safe_rms_normalize(x, eps=1e-6):
    """Cheap non-parametric normalization for the prototype path."""
    x_float = _sanitize_tensor(x.float(), default=0.0)
    rms = x_float.square().mean().add(eps).sqrt()
    return (x_float / rms).to(dtype=x.dtype)


def _diag_is_enabled():
    return os.environ.get('FF3D_DA_FFN_DIAG', '0') == '1'


def _diag_save_vectors():
    return os.environ.get('FF3D_DA_FFN_DIAG_SAVE_VECTORS', '0') == '1'


def _scalar(x):
    if isinstance(x, torch.Tensor):
        return float(x.detach().float().cpu().reshape(-1)[0].item())
    return float(x)


def _tensor_summary(x):
    x = _sanitize_tensor(x.detach().float(), default=0.0).reshape(-1)
    if x.numel() == 0:
        return {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
    return {
        'mean': float(x.mean().item()),
        'std': float(x.std(unbiased=False).item()),
        'min': float(x.min().item()),
        'max': float(x.max().item()),
    }


def _offdiag_values(matrix):
    if matrix.numel() == 0 or matrix.shape[0] < 2:
        return matrix.new_empty((0,))
    keep = ~torch.eye(
        matrix.shape[0], device=matrix.device, dtype=torch.bool)
    return matrix[keep]


class SpectralDecoupledRefinementFFNLayer(BaseModule):
    """Dirichlet-energy based instance-query FFN refinement."""

    variant_name = 'sdr'

    def __init__(self,
                 d_model,
                 hidden_dim,
                 dropout,
                 activation_fn,
                 num_semantic_queries=0,
                 disc_ffn_d_hidden_disc=256,
                 **kwargs):
        super().__init__()
        self.num_semantic_queries = int(num_semantic_queries)
        self.eps = 1e-6

        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.disc_fc1 = nn.Linear(d_model, int(disc_ffn_d_hidden_disc))
        self.disc_fc2 = nn.Linear(int(disc_ffn_d_hidden_disc), d_model)
        self.share_scale = nn.Parameter(torch.ones(d_model))

        self.tau_param = nn.Parameter(torch.zeros(1))
        self.beta_disc = nn.Parameter(torch.zeros(1))
        self.beta_share = nn.Parameter(torch.zeros(1))

        self.sem_fc1 = nn.Linear(d_model, hidden_dim)
        self.sem_fc2 = nn.Linear(hidden_dim, d_model)

        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.norm_sem = nn.LayerNorm(d_model)
        self.last_inference_stats = []

    def _main_branch(self, q):
        z = self.fc2(self.dropout(self.act(self.fc1(q))))
        return self.dropout(z)

    def _semantic_branch(self, q):
        z = self.sem_fc2(self.dropout(self.act(self.sem_fc1(q))))
        return self.dropout(z)

    def _build_weight_matrix(self, q_stat, return_aux=False):
        q_norm = F.normalize(q_stat, dim=-1, eps=self.eps)
        sim = q_norm @ q_norm.t()
        sim_pos = sim.clamp(min=0.0)
        eye = torch.eye(
            q_stat.shape[0], device=q_stat.device, dtype=q_stat.dtype)
        weight = sim_pos * (1.0 - eye)
        if return_aux:
            return weight, {'sim_pos': sim_pos}
        return weight

    def _dirichlet_energy(self, q_inst, return_aux=False):
        q_stat = _sanitize_tensor(q_inst.detach().float(), default=0.0)
        if return_aux:
            weight, aux = self._build_weight_matrix(q_stat, return_aux=True)
        else:
            weight = self._build_weight_matrix(q_stat)
            aux = None
        degree = weight.sum(dim=1)
        weight_q = weight @ q_stat
        term1 = (degree.unsqueeze(-1) * q_stat.square()).sum(dim=0)
        term2 = (q_stat * weight_q).sum(dim=0)
        energy = _sanitize_tensor(term1 - term2, default=0.0)
        if return_aux:
            aux.update({'weight': weight, 'degree': degree})
            return energy, aux
        return energy

    def _channel_partition(self, q_inst, return_aux=False):
        if return_aux:
            energy, aux = self._dirichlet_energy(q_inst, return_aux=True)
        else:
            energy = self._dirichlet_energy(q_inst)
            aux = None
        energy = _sanitize_tensor(energy, default=0.0)
        energy_norm = (
            (energy - energy.mean()) /
            (energy.std(unbiased=False) + self.eps))
        energy_norm = _sanitize_tensor(energy_norm, default=0.0)
        tau = 1.0 + F.softplus(self.tau_param.float())
        alpha_logits = _sanitize_tensor(tau * energy_norm, default=0.0)
        alpha_disc = torch.sigmoid(alpha_logits)
        alpha_disc = _sanitize_tensor(alpha_disc, default=0.5).to(q_inst.dtype)
        alpha_share = _sanitize_tensor(
            1.0 - alpha_disc, default=0.5).to(q_inst.dtype)
        if return_aux:
            aux.update({
                'energy': energy,
                'energy_norm': energy_norm,
                'tau': tau,
            })
            return alpha_disc, alpha_share, aux
        return alpha_disc, alpha_share

    def _extra_diag_params(self):
        return {}

    def _build_inference_diag(
            self,
            q_inst,
            spectral_enabled,
            aux=None,
            alpha_disc=None,
            alpha_share=None):
        payload = {
            'variant': self.variant_name,
            'num_inst_queries': int(q_inst.shape[0]),
            'spectral_enabled': bool(spectral_enabled),
            'tau': _scalar(1.0 + F.softplus(self.tau_param.float())),
            'beta_disc': _scalar(self.beta_disc),
            'beta_share': _scalar(self.beta_share),
        }
        payload.update(self._extra_diag_params())
        if not spectral_enabled or aux is None:
            return payload

        sim_values = _offdiag_values(aux['sim_pos'])
        weight_values = _offdiag_values(aux['weight'])
        alpha_disc_f = alpha_disc.detach().float()
        payload['summary'] = {
            'alpha_disc': _tensor_summary(alpha_disc_f),
            'similarity_pos_offdiag': {
                'mean': _tensor_summary(sim_values)['mean'],
            },
            'weight_offdiag': {
                'mean': _tensor_summary(weight_values)['mean'],
            },
            'disc_channel_ratio_gt_0_5': float(
                (alpha_disc_f > 0.5).float().mean().item()),
            'disc_channel_count_gt_0_5': int(
                (alpha_disc_f > 0.5).sum().item()),
        }
        payload['_alpha_disc_for_scene'] = alpha_disc_f.cpu().tolist()
        if _diag_save_vectors():
            payload['alpha_disc'] = alpha_disc_f.cpu().tolist()
        return payload

    def _forward_inst(self, q_inst, collect_diag=False):
        q_inst = _sanitize_tensor(q_inst, default=0.0)
        z_main = _sanitize_tensor(self._main_branch(q_inst), default=0.0)
        if q_inst.shape[0] < 4:
            residual = _sanitize_tensor(q_inst + z_main, default=0.0)
            out = self.norm(residual)
            diag = self._build_inference_diag(
                q_inst, spectral_enabled=False) if collect_diag else None
            return out, diag

        if collect_diag:
            alpha_disc, alpha_share, aux = self._channel_partition(
                q_inst, return_aux=True)
        else:
            alpha_disc, alpha_share = self._channel_partition(q_inst)
            aux = None
        z_disc = self.disc_fc2(
            self.dropout(self.act(self.disc_fc1(q_inst * alpha_disc))))
        z_disc = _sanitize_tensor(self.dropout(z_disc), default=0.0)
        share_scale = _sanitize_tensor(self.share_scale, default=1.0)
        beta_disc = _sanitize_tensor(self.beta_disc, default=0.0)
        beta_share = _sanitize_tensor(self.beta_share, default=0.0)
        z_share = _sanitize_tensor(
            (q_inst * alpha_share) * share_scale, default=0.0)
        z = _sanitize_tensor(
            z_main + beta_disc * z_disc + beta_share * z_share, default=0.0)
        residual = _sanitize_tensor(q_inst + z, default=0.0)
        out = self.norm(residual)
        diag = None
        if collect_diag:
            diag = self._build_inference_diag(
                q_inst,
                spectral_enabled=True,
                aux=aux,
                alpha_disc=alpha_disc,
                alpha_share=alpha_share)
        return out, diag

    def _forward_sem(self, q_sem):
        q_sem = _sanitize_tensor(q_sem, default=0.0)
        z_sem = _sanitize_tensor(self._semantic_branch(q_sem), default=0.0)
        residual = _sanitize_tensor(q_sem + z_sem, default=0.0)
        return self.norm_sem(residual)

    def _forward_single(self, y, collect_diag=False):
        num_inst_queries = _get_num_inst_queries(
            int(y.shape[0]), self.num_semantic_queries)
        out_inst, diag = self._forward_inst(
            y[:num_inst_queries], collect_diag=collect_diag)
        out_sem = self._forward_sem(y[num_inst_queries:])
        return torch.cat((out_inst, out_sem), dim=0), diag

    def forward(self, x):
        collect_diag = (not self.training) and _diag_is_enabled()
        self.last_inference_stats = []
        out = []
        for y in x:
            z, diag = self._forward_single(y, collect_diag=collect_diag)
            out.append(z)
            if collect_diag:
                self.last_inference_stats.append(diag)
        return out


class BSDRFFNLayer(SpectralDecoupledRefinementFFNLayer):
    """Band-pass Spectral Decoupled Refinement FFN."""

    variant_name = 'bsdr'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mu_param = nn.Parameter(torch.zeros(1))
        self.sigma_param = nn.Parameter(torch.zeros(1))

    def _get_bandpass_params(self):
        mu = 0.1 + 0.8 * torch.sigmoid(self.mu_param.float())
        sigma_w = 0.1 + 0.4 * torch.sigmoid(self.sigma_param.float())
        return mu, sigma_w

    def _extra_diag_params(self):
        mu, sigma_w = self._get_bandpass_params()
        return {
            'mu': _scalar(mu),
            'sigma_w': _scalar(sigma_w),
        }

    def _build_weight_matrix(self, q_stat, return_aux=False):
        q_norm = F.normalize(q_stat, dim=-1, eps=self.eps)
        sim = q_norm @ q_norm.t()
        sim_pos = sim.clamp(min=0.0)
        mu, sigma_w = self._get_bandpass_params()
        weight = torch.exp(
            -((sim_pos - mu).pow(2)) /
            (2.0 * sigma_w.pow(2) + self.eps))
        eye = torch.eye(
            q_stat.shape[0], device=q_stat.device, dtype=q_stat.dtype)
        weight = weight * (1.0 - eye)
        if return_aux:
            return weight, {'sim_pos': sim_pos}
        return weight


def build_disc_ffn_layer(d_model,
                         hidden_dim,
                         dropout,
                         activation_fn,
                         num_semantic_queries=0,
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
                         disc_ffn_d_hidden_disc=256):
    variant = str(disc_ffn_variant).lower()
    common_kwargs = dict(
        d_model=d_model,
        hidden_dim=hidden_dim,
        dropout=dropout,
        activation_fn=activation_fn,
        num_semantic_queries=num_semantic_queries,
        disc_ffn_lambda_init=disc_ffn_lambda_init,
        disc_ffn_tau_init=disc_ffn_tau_init,
        disc_ffn_alpha_p_init=disc_ffn_alpha_p_init,
        disc_ffn_proto_min_inst_queries=disc_ffn_proto_min_inst_queries,
        disc_ffn_min_inst_queries=disc_ffn_min_inst_queries,
        disc_ffn_lambda_max=disc_ffn_lambda_max,
        disc_ffn_alpha_max=disc_ffn_alpha_max,
        disc_ffn_gate_scale_min=disc_ffn_gate_scale_min,
        disc_ffn_gate_scale_max=disc_ffn_gate_scale_max,
        disc_ffn_d_hidden_disc=disc_ffn_d_hidden_disc)

    if variant == 'bsdr':
        return BSDRFFNLayer(**common_kwargs)
    raise ValueError(f'Unsupported disc_ffn_variant: {disc_ffn_variant}')
