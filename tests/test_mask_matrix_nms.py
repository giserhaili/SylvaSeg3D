import pytest
import torch


@pytest.fixture
def mask_matrix_nms(load_source_module):
    return load_source_module('mask_matrix_nms').mask_matrix_nms


def test_empty_inputs_preserve_result_shapes(mask_matrix_nms):
    masks = torch.empty((0, 6), dtype=torch.bool)
    labels = torch.empty(0, dtype=torch.long)
    scores = torch.empty(0)

    result_scores, result_labels, result_masks, keep_indices = mask_matrix_nms(
        masks, labels, scores)

    assert result_scores.shape == (0,)
    assert result_labels.shape == (0,)
    assert result_masks.shape == (0, 6)
    assert keep_indices.shape == (0,)


@pytest.mark.parametrize(
    ('kernel', 'expected_scores'),
    [
        ('gaussian', torch.tensor([0.9, 0.5605, 0.1083])),
        ('linear', torch.tensor([0.9, 0.4667, 0.0])),
    ],
)
def test_overlapping_same_class_masks_are_suppressed(
        mask_matrix_nms, kernel, expected_scores):
    masks = torch.tensor([
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [1, 0, 1, 0],
    ], dtype=torch.bool)
    labels = torch.tensor([0, 0, 0])
    scores = torch.tensor([0.9, 0.8, 0.7])

    result_scores, result_labels, result_masks, keep_indices = mask_matrix_nms(
        masks, labels, scores, kernel=kernel)

    torch.testing.assert_close(result_scores, expected_scores, atol=1e-4, rtol=0)
    torch.testing.assert_close(result_labels, torch.tensor([0, 0, 0]))
    torch.testing.assert_close(keep_indices, torch.tensor([0, 2, 1]))
    torch.testing.assert_close(result_masks, masks[keep_indices])


def test_different_classes_do_not_suppress_each_other(mask_matrix_nms):
    masks = torch.tensor([[1, 1], [1, 1]], dtype=torch.bool)
    labels = torch.tensor([0, 1])
    scores = torch.tensor([0.8, 0.9])

    result_scores, _, _, keep_indices = mask_matrix_nms(
        masks, labels, scores, kernel='linear')

    torch.testing.assert_close(result_scores, torch.tensor([0.9, 0.8]))
    torch.testing.assert_close(keep_indices, torch.tensor([1, 0]))


def test_pre_filter_and_maximum_result_limits(mask_matrix_nms):
    masks = torch.eye(4, dtype=torch.bool)
    labels = torch.zeros(4, dtype=torch.long)
    scores = torch.tensor([0.1, 0.9, 0.8, 0.7])

    result_scores, _, _, keep_indices = mask_matrix_nms(
        masks,
        labels,
        scores,
        nms_pre=3,
        max_num=2,
        mask_area=torch.ones(4),
    )

    torch.testing.assert_close(result_scores, torch.tensor([0.9, 0.8]))
    torch.testing.assert_close(keep_indices, torch.tensor([1, 2]))


def test_filter_threshold_can_remove_some_or_all_results(mask_matrix_nms):
    masks = torch.tensor([[1, 0], [0, 1]], dtype=torch.bool)
    labels = torch.zeros(2, dtype=torch.long)
    scores = torch.tensor([0.9, 0.4])

    result_scores, _, _, keep_indices = mask_matrix_nms(
        masks, labels, scores, filter_thr=0.5)
    torch.testing.assert_close(result_scores, torch.tensor([0.9]))
    torch.testing.assert_close(keep_indices, torch.tensor([0]))

    result_scores, result_labels, result_masks, keep_indices = mask_matrix_nms(
        masks, labels, scores, filter_thr=1.0)
    assert result_scores.numel() == 0
    assert result_labels.numel() == 0
    assert result_masks.shape == (0, 2)
    assert keep_indices.numel() == 0


def test_rejects_invalid_inputs_and_kernel(mask_matrix_nms):
    with pytest.raises(AssertionError):
        mask_matrix_nms(
            torch.ones((2, 2)),
            torch.zeros(1, dtype=torch.long),
            torch.ones(2),
        )

    with pytest.raises(AssertionError):
        mask_matrix_nms(
            torch.ones((2, 2)),
            torch.zeros(2, dtype=torch.long),
            torch.ones(2),
            mask_area=torch.ones(1),
        )

    with pytest.raises(NotImplementedError, match='unsupported'):
        mask_matrix_nms(
            torch.ones((1, 2)),
            torch.zeros(1, dtype=torch.long),
            torch.ones(1),
            kernel='unsupported',
        )
