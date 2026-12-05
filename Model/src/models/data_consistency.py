# Hard k-space data consistency.

import torch
from torch import nn

from src.transforms import fft2c, ifft2c


class DataConsistency(nn.Module):
    def forward(
        self, image: torch.Tensor, measured_kspace: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if not (torch.is_complex(image) and torch.is_complex(measured_kspace)):
            raise TypeError("image and measured_kspace must be complex")
        if image.shape != measured_kspace.shape:
            raise ValueError("image and measured k-space must have identical shapes")
        if mask.shape[-2:] != image.shape[-2:]:
            raise ValueError("mask and image grids differ")
        acquired = mask.to(device=image.device, dtype=torch.bool)
        predicted_kspace = fft2c(image)
        consistent = torch.where(acquired, measured_kspace, predicted_kspace)
        return ifft2c(consistent)

