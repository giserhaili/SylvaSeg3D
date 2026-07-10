import pytest
import torch


@pytest.fixture
def qps_modules(load_source_module, torch_cluster_stub):
    return load_source_module(
        'qps_modules', dependencies={'torch_cluster': torch_cluster_stub})


def test_centroid_offsets_ignore_background_and_support_voxel_scaling(
        qps_modules):
    coordinates = torch.tensor([
        [0, 0, 0],
        [2, 0, 0],
        [1, 2, 0],
        [9, 9, 9],
    ])
    instance_labels = torch.tensor([0, 0, 1, -1])

    offsets, foreground = qps_modules.build_centroid_offset_targets(
        coordinates, instance_labels, voxel_size=0.5)

    torch.testing.assert_close(
        offsets,
        torch.tensor([
            [0.5, 0.0, 0.0],
            [-0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]),
    )
    torch.testing.assert_close(
        foreground, torch.tensor([True, True, True, False]))


def test_residual_distance_returns_unit_vectors_and_is_differentiable(
        qps_modules):
    fusion = qps_modules.OffsetGuidedResidualDistance(
        embed_dim=2, offset_dim=2, alpha_init=0.25)
    embeddings = torch.tensor([[3.0, 4.0], [0.0, 2.0]], requires_grad=True)
    offsets = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)

    result = fusion(embeddings, offsets)
    result.sum().backward()

    torch.testing.assert_close(
        result.norm(dim=-1), torch.ones(2), atol=1e-6, rtol=1e-6)
    assert fusion.alpha.grad is not None
    assert fusion.proj.weight.grad is not None
    assert embeddings.grad is not None
    assert offsets.grad is not None


@pytest.mark.parametrize(
    ('point_count', 'budget', 'expected'),
    [
        (0, 3, []),
        (3, 0, []),
        (3, 3, [0, 1, 2]),
    ],
)
def test_fps_budget_edge_cases(
        qps_modules, point_count, budget, expected):
    selector = qps_modules.QueryPointSelector(query_point_num=budget)
    features = torch.ones((point_count, 5))

    result = selector._fps_by_budget(features, budget)

    torch.testing.assert_close(result, torch.tensor(expected, dtype=torch.long))


def test_fps_budget_truncates_backend_output(qps_modules):
    selector = qps_modules.QueryPointSelector(query_point_num=2)

    result = selector._fps_by_budget(torch.ones((5, 5)), budget=2)

    torch.testing.assert_close(result, torch.tensor([3, 1]))


def test_selector_maps_local_samples_back_to_candidates(qps_modules):
    selector = qps_modules.QueryPointSelector(query_point_num=2)
    candidates = torch.tensor([5, 7, 9, 11, 13])
    embeddings = torch.randn((15, 5))
    offsets = torch.randn((15, 3))

    result = selector.select_indices(candidates, embeddings, offsets)

    torch.testing.assert_close(result, torch.tensor([11, 7]))
    assert selector.fps_mode == 'ogrd'
    assert selector.ogrd_alpha_init == 0.1


def test_selector_returns_zero_or_one_candidate_unchanged(qps_modules):
    selector = qps_modules.QueryPointSelector(query_point_num=2)
    embeddings = torch.randn((3, 5))
    offsets = torch.randn((3, 3))

    empty = torch.empty(0, dtype=torch.long)
    single = torch.tensor([2])

    assert selector.select_indices(empty, embeddings, offsets) is empty
    assert selector.select_indices(single, embeddings, offsets) is single
