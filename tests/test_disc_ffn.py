import pytest
import torch


@pytest.fixture
def disc_ffn(load_source_module, monkeypatch):
    module = load_source_module('disc_ffn')
    monkeypatch.delenv('FF3D_DA_FFN_DIAG', raising=False)
    monkeypatch.delenv('FF3D_DA_FFN_DIAG_SAVE_VECTORS', raising=False)
    return module


@pytest.mark.parametrize(
    ('total', 'semantic', 'expected'),
    [
        (0, 3, 0),
        (5, 0, 5),
        (5, -1, 5),
        (5, 2, 3),
        (5, 9, 0),
    ],
)
def test_instance_query_count_is_bounded(
        disc_ffn, total, semantic, expected):
    assert disc_ffn._get_num_inst_queries(total, semantic) == expected


def test_tensor_helpers_sanitize_and_summarize_values(disc_ffn):
    values = torch.tensor([float('nan'), float('inf'), -float('inf'), 2.0])

    sanitized = disc_ffn._sanitize_tensor(
        values, default=1.0, posinf=3.0, neginf=-3.0)
    normalized = disc_ffn._safe_rms_normalize(values)
    summary = disc_ffn._tensor_summary(torch.tensor([1.0, 3.0]))

    torch.testing.assert_close(
        sanitized, torch.tensor([1.0, 3.0, -3.0, 2.0]))
    assert torch.isfinite(normalized).all()
    assert summary == {'mean': 2.0, 'std': 1.0, 'min': 1.0, 'max': 3.0}
    assert disc_ffn._tensor_summary(torch.empty(0)) == {
        'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
    assert disc_ffn._scalar(torch.tensor([2.5])) == 2.5
    assert disc_ffn._scalar(3) == 3.0


def test_offdiagonal_values_handle_small_and_square_matrices(disc_ffn):
    assert disc_ffn._offdiag_values(torch.empty((0, 0))).numel() == 0
    assert disc_ffn._offdiag_values(torch.ones((1, 1))).numel() == 0
    torch.testing.assert_close(
        disc_ffn._offdiag_values(torch.tensor([[1, 2], [3, 4]])),
        torch.tensor([2, 3]),
    )


def test_diagnostic_flags_follow_environment(disc_ffn, monkeypatch):
    assert not disc_ffn._diag_is_enabled()
    assert not disc_ffn._diag_save_vectors()

    monkeypatch.setenv('FF3D_DA_FFN_DIAG', '1')
    monkeypatch.setenv('FF3D_DA_FFN_DIAG_SAVE_VECTORS', '1')

    assert disc_ffn._diag_is_enabled()
    assert disc_ffn._diag_save_vectors()


def test_spectral_layer_preserves_batch_shapes_and_finite_values(disc_ffn):
    layer = disc_ffn.SpectralDecoupledRefinementFFNLayer(
        d_model=4,
        hidden_dim=8,
        dropout=0.0,
        activation_fn='gelu',
        num_semantic_queries=2,
        disc_ffn_d_hidden_disc=6,
    )
    inputs = [torch.randn((7, 4)), torch.randn((3, 4))]

    outputs = layer(inputs)

    assert [output.shape for output in outputs] == [(7, 4), (3, 4)]
    assert all(torch.isfinite(output).all() for output in outputs)
    assert layer.last_inference_stats == []


def test_eval_diagnostics_cover_spectral_and_fallback_paths(
        disc_ffn, monkeypatch):
    layer = disc_ffn.BSDRFFNLayer(
        d_model=4,
        hidden_dim=8,
        dropout=0.0,
        activation_fn='gelu',
        num_semantic_queries=1,
        disc_ffn_d_hidden_disc=6,
    )
    layer.eval()
    monkeypatch.setenv('FF3D_DA_FFN_DIAG', '1')
    monkeypatch.setenv('FF3D_DA_FFN_DIAG_SAVE_VECTORS', '1')

    outputs = layer([torch.randn((6, 4)), torch.randn((3, 4))])

    assert [output.shape for output in outputs] == [(6, 4), (3, 4)]
    spectral, fallback = layer.last_inference_stats
    assert spectral['variant'] == 'bsdr'
    assert spectral['spectral_enabled']
    assert spectral['num_inst_queries'] == 5
    assert 'summary' in spectral
    assert 'alpha_disc' in spectral
    assert not fallback['spectral_enabled']
    assert fallback['num_inst_queries'] == 2


def test_weight_matrices_are_symmetric_with_zero_diagonal(disc_ffn):
    inputs = torch.tensor([
        [1.0, 0.0],
        [0.5, 0.5],
        [-1.0, 0.0],
        [0.0, 1.0],
    ])
    spectral = disc_ffn.SpectralDecoupledRefinementFFNLayer(
        d_model=2, hidden_dim=4, dropout=0.0, activation_fn='gelu')
    bandpass = disc_ffn.BSDRFFNLayer(
        d_model=2, hidden_dim=4, dropout=0.0, activation_fn='gelu')

    assert spectral._extra_diag_params() == {}
    for layer in (spectral, bandpass):
        weights = layer._build_weight_matrix(inputs)
        weights_with_auxiliary, auxiliary = layer._build_weight_matrix(
            inputs, return_aux=True)
        torch.testing.assert_close(weights, weights_with_auxiliary)
        torch.testing.assert_close(weights, weights.T)
        torch.testing.assert_close(
            weights.diag(), torch.zeros(weights.shape[0]))
        assert auxiliary['sim_pos'].shape == weights.shape


def test_builder_selects_supported_variant_and_rejects_unknown(disc_ffn):
    layer = disc_ffn.build_disc_ffn_layer(
        d_model=4,
        hidden_dim=8,
        dropout=0.0,
        activation_fn='gelu',
        disc_ffn_variant='BSDR',
    )
    assert isinstance(layer, disc_ffn.BSDRFFNLayer)

    with pytest.raises(ValueError, match='Unsupported'):
        disc_ffn.build_disc_ffn_layer(
            d_model=4,
            hidden_dim=8,
            dropout=0.0,
            activation_fn='gelu',
            disc_ffn_variant='unknown',
        )
