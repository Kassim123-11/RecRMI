# Reproducible Cartesian undersampling masks.

from __future__ import annotations

import torch


def cartesian_mask(
    height: int,
    width: int,
    acceleration: float = 4.0,
    center_fraction: float = 0.08,
    seed: int = 42,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    # Create a 2-D mask sampling complete columns and a contiguous center.
    #
    # Returns a boolean [H, W] tensor. The exact number of sampled columns is
    # round(W / acceleration) whenever it can contain the requested center.
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if acceleration < 1:
        raise ValueError("acceleration must be at least 1")
    if not 0 < center_fraction <= 1:
        raise ValueError("center_fraction must be in (0, 1]")

    target = max(1, round(width / acceleration))
    center = max(1, round(width * center_fraction))
    if center > target:
        raise ValueError("center region exceeds the target number of samples")

    selected = torch.zeros(width, dtype=torch.bool)
    start = (width - center) // 2
    selected[start : start + center] = True
    candidates = torch.where(~selected)[0]
    generator = torch.Generator().manual_seed(seed)
    extra = target - center
    if extra:
        chosen = candidates[torch.randperm(candidates.numel(), generator=generator)[:extra]]
        selected[chosen] = True
    return selected.unsqueeze(0).expand(height, -1).to(device=device)


def effective_acceleration(mask: torch.Tensor) -> float:
    # Compute total grid entries divided by acquired entries.
    acquired = int(mask.count_nonzero())
    if acquired == 0:
        raise ValueError("mask does not acquire any coefficient")
    return mask.numel() / acquired


def apply_mask(kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Apply a mask that is broadcast-compatible with k-space.
    if mask.shape[-2:] != kspace.shape[-2:]:
        raise ValueError(f"mask {mask.shape} and k-space {kspace.shape} grids differ")
    return kspace * mask.to(device=kspace.device, dtype=kspace.real.dtype)

