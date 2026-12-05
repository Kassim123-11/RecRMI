# MRI image and measurement-space evaluation metrics.

from __future__ import annotations

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.transforms import fft2c


def nmse(reference: np.ndarray, reconstruction: np.ndarray) -> float:
    denominator = np.linalg.norm(reference.ravel()) ** 2
    if denominator == 0:
        raise ValueError("NMSE reference energy is zero")
    return float(np.linalg.norm((reference - reconstruction).ravel()) ** 2 / denominator)


def psnr(reference: np.ndarray, reconstruction: np.ndarray, data_range: float) -> float:
    return float(peak_signal_noise_ratio(reference, reconstruction, data_range=data_range))


def ssim(reference: np.ndarray, reconstruction: np.ndarray, data_range: float) -> float:
    return float(structural_similarity(reference, reconstruction, data_range=data_range))


def acquired_relative_residual(
    reconstruction: torch.Tensor,
    measured_kspace: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    acquired = mask.to(device=reconstruction.device, dtype=reconstruction.real.dtype)
    difference = acquired * (fft2c(reconstruction) - measured_kspace)
    numerator = torch.linalg.vector_norm(difference)
    denominator = torch.linalg.vector_norm(acquired * measured_kspace).clamp_min(eps)
    return numerator / denominator

