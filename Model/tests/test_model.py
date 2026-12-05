import torch

from src.masks import apply_mask, cartesian_mask
from src.models import UnrolledReconstructor
from src.transforms import fft2c


def test_three_cascades_are_independent_and_trainable():
    model = UnrolledReconstructor(cascades=3)
    assert len(model.cnns) == 3
    assert model.cnns[0] is not model.cnns[1]
    full = torch.complex(torch.randn(2, 24, 28), torch.randn(2, 24, 28))
    mask = cartesian_mask(24, 28, acceleration=4, center_fraction=0.1)
    measured = apply_mask(full, mask)
    output = model(measured, mask)
    output.abs().mean().backward()
    assert output.shape == measured.shape
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert torch.allclose(fft2c(output)[:, mask], measured[:, mask], atol=2e-5, rtol=1e-5)


def test_ablation_has_no_forced_data_consistency():
    model = UnrolledReconstructor(cascades=3, use_data_consistency=False)
    full = torch.complex(torch.randn(1, 20, 24), torch.randn(1, 20, 24))
    mask = cartesian_mask(20, 24, acceleration=4, center_fraction=0.1)
    measured = apply_mask(full, mask)
    output = model(measured, mask)
    residual = (fft2c(output)[:, mask] - measured[:, mask]).abs().max()
    assert residual > 0

