# Centered orthonormal Fourier transforms and complex/channel conversions.

from __future__ import annotations

import torch


def fft2c(image: torch.Tensor) -> torch.Tensor:
    # Apply a centered, orthonormal 2-D FFT over the last two dimensions.
    if not torch.is_complex(image):
        raise TypeError("fft2c expects a complex-valued tensor")
    shifted = torch.fft.ifftshift(image, dim=(-2, -1))
    transformed = torch.fft.fft2(shifted, dim=(-2, -1), norm="ortho")
    return torch.fft.fftshift(transformed, dim=(-2, -1))


def ifft2c(kspace: torch.Tensor) -> torch.Tensor:
    # Apply the inverse of fft2c.
    if not torch.is_complex(kspace):
        raise TypeError("ifft2c expects a complex-valued tensor")
    shifted = torch.fft.ifftshift(kspace, dim=(-2, -1))
    image = torch.fft.ifft2(shifted, dim=(-2, -1), norm="ortho")
    return torch.fft.fftshift(image, dim=(-2, -1))


def complex_to_chan(value: torch.Tensor) -> torch.Tensor:
    # Convert complex [..., H, W] data to [..., 2, H, W] channels.
    if not torch.is_complex(value):
        raise TypeError("complex_to_chan expects a complex-valued tensor")
    return torch.stack((value.real, value.imag), dim=-3)


def chan_to_complex(value: torch.Tensor) -> torch.Tensor:
    # Convert [..., 2, H, W] real/imaginary channels to complex data.
    if value.shape[-3] != 2:
        raise ValueError(f"expected two channels at dimension -3, got {value.shape}")
    return torch.complex(value.select(-3, 0), value.select(-3, 1))


def center_crop(value, size):
    # Crop the last two dimensions to size=(height, width) around the center.
    #
    # Works for torch tensors and NumPy arrays, real or complex. The offset
    # (H - h) // 2 matches the fastMRI convention, so center-cropping
    # |ifft2c(kspace)| reproduces reconstruction_esc exactly.
    height, width = (int(item) for item in size)
    full_height, full_width = value.shape[-2:]
    if not (0 < height <= full_height and 0 < width <= full_width):
        raise ValueError(f"cannot crop {tuple(value.shape[-2:])} to {(height, width)}")
    top = (full_height - height) // 2
    left = (full_width - width) // 2
    return value[..., top : top + height, left : left + width]


def magnitude(value: torch.Tensor) -> torch.Tensor:
    # Return magnitude for complex data or two-channel complex data.
    if torch.is_complex(value):
        return value.abs()
    return chan_to_complex(value).abs()

