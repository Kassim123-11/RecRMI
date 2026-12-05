import numpy as np
import torch

from src.masks import apply_mask, cartesian_mask
from src.metrics import acquired_relative_residual, nmse, psnr, ssim
from src.transforms import fft2c, ifft2c


def test_image_metrics_rank_corruption_worse():
    reference = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    corrupted = np.clip(reference + 0.1, 0, 1)
    assert nmse(reference, reference) == 0
    assert nmse(reference, corrupted) > 0
    assert np.isinf(psnr(reference, reference, data_range=1.0))
    assert ssim(reference, reference, data_range=1.0) == 1.0
    assert ssim(reference, corrupted, data_range=1.0) < 1.0


def test_measurement_residual_is_zero_for_zero_filled():
    image = torch.complex(torch.randn(32, 40), torch.randn(32, 40))
    mask = cartesian_mask(32, 40, acceleration=4, center_fraction=0.1)
    measured = apply_mask(fft2c(image), mask)
    assert acquired_relative_residual(ifft2c(measured), measured, mask) < 1e-6

