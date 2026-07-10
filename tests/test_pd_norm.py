import threading

import pytest
import torch


@pytest.fixture
def pd_norm(load_source_module):
    module = load_source_module('pd_norm')
    module.set_domain_context(None, None)
    yield module
    module.set_domain_context(None, None)


def test_domain_context_is_thread_local(pd_norm):
    context = torch.tensor([1.0])
    pd_norm.set_domain_context('ALS', context)
    thread_context = []

    thread = threading.Thread(
        target=lambda: thread_context.append(pd_norm.get_domain_context()))
    thread.start()
    thread.join()

    assert pd_norm.get_domain_context() == ('ALS', context)
    assert thread_context == [(None, None)]


def test_decoupled_normalization_selects_condition_specific_batch_norm(pd_norm):
    layer = pd_norm.ForestPDBatchNorm(
        2, conditions=('ALS', 'ULS'), adaptive=False)
    layer.eval()
    layer.bns[0].running_mean.copy_(torch.tensor([1.0, 1.0]))
    layer.bns[1].running_mean.copy_(torch.tensor([3.0, 3.0]))
    inputs = torch.tensor([[5.0, 5.0]])

    pd_norm.set_domain_context('ALS', None)
    als_output = layer(inputs)
    pd_norm.set_domain_context('ULS', None)
    uls_output = layer(inputs)

    assert torch.all(als_output > uls_output)


def test_decoupled_normalization_requires_a_known_condition(pd_norm):
    layer = pd_norm.ForestPDBatchNorm(2, adaptive=False)
    pd_norm.set_domain_context('TLS', None)

    with pytest.raises(ValueError, match='requires one of'):
        layer(torch.ones((2, 2)))


def test_shared_normalization_does_not_require_a_condition(pd_norm):
    layer = pd_norm.ForestPDBatchNorm(
        2, decouple=False, adaptive=False)
    layer.eval()
    pd_norm.set_domain_context(None, None)

    output = layer(torch.tensor([[1.0, 2.0]]))

    assert output.shape == (1, 2)


def test_adaptive_modulation_uses_context_scale_and_shift(pd_norm):
    layer = pd_norm.ForestPDBatchNorm(
        2, context_channels=3, decouple=False, adaptive=True)
    layer.eval()
    linear = layer.modulation[1]
    linear.bias.data.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    pd_norm.set_domain_context('ignored', torch.ones(3, dtype=torch.float64))
    inputs = torch.tensor([[1.0, 2.0]])

    normalized = layer.bns[0](inputs)
    output = layer(inputs)

    torch.testing.assert_close(
        output,
        normalized * torch.tensor([2.0, 3.0]) + torch.tensor([3.0, 4.0]),
    )


def test_adaptive_modulation_requires_context(pd_norm):
    layer = pd_norm.ForestPDBatchNorm(2, decouple=False, adaptive=True)
    pd_norm.set_domain_context(None, None)

    with pytest.raises(ValueError, match='requires context'):
        layer(torch.ones((2, 2)))
