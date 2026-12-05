# Three-cascade unrolled reconstruction model and its ablation.

from __future__ import annotations

import torch
from torch import nn

from src.models.data_consistency import DataConsistency
from src.models.residual_cnn import ResidualCNN
from src.transforms import chan_to_complex, complex_to_chan, ifft2c


class UnrolledReconstructor(nn.Module):
    def __init__(self, cascades: int = 3, use_data_consistency: bool = True) -> None:
        super().__init__()
        if cascades <= 0:
            raise ValueError("cascades must be positive")
        self.cnns = nn.ModuleList(ResidualCNN() for _ in range(cascades))
        self.use_data_consistency = use_data_consistency
        self.data_consistency = DataConsistency()

    def forward(self, measured_kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Return a complex reconstructed image from zero-filled initialization.
        image = ifft2c(measured_kspace)
        for cnn in self.cnns:
            image = chan_to_complex(cnn(complex_to_chan(image)))
            if self.use_data_consistency:
                image = self.data_consistency(image, measured_kspace, mask)
        return image

