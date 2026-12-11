# Minimal fastMRI single-coil HDF5 access.

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.masks import apply_mask, cartesian_mask
from src.transforms import center_crop, ifft2c


def _h5py():
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("fastMRI loading requires h5py; run: pip install -r requirements.txt") from exc
    return h5py


class FastMRISingleCoilDataset(Dataset):
    # Index all slices from a fixed list of fastMRI single-coil volumes.

    def __init__(self, files: list[str | Path], slice_fraction: float | None = None):
        # slice_fraction: keep only this central fraction of each volume's slices
        # (edge slices are mostly noise); None keeps every slice.
        self.files = [Path(path) for path in files]
        if not self.files:
            raise ValueError("at least one HDF5 volume is required")
        h5py = _h5py()
        self.examples: list[tuple[Path, int]] = []
        for path in self.files:
            with h5py.File(path, "r") as volume:
                if "kspace" not in volume:
                    raise ValueError(f"{path} has no 'kspace' dataset")
                shape = volume["kspace"].shape
                if len(shape) != 3:
                    raise ValueError(f"{path} is not single-coil [slice,H,W]: {shape}")
                count = shape[0]
                first, last = 0, count
                if slice_fraction is not None and 0 < slice_fraction < 1:
                    keep = max(1, round(count * slice_fraction))
                    first = (count - keep) // 2
                    last = first + keep
                self.examples.extend((path, index) for index in range(first, last))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        h5py = _h5py()
        path, slice_index = self.examples[index]
        with h5py.File(path, "r") as volume:
            kspace = np.asarray(volume["kspace"][slice_index])
            target = None
            for key in ("reconstruction_esc", "reconstruction_rss"):
                if key in volume:
                    target = np.asarray(volume[key][slice_index], dtype=np.float32)
                    break
        if not np.iscomplexobj(kspace):
            raise ValueError(f"expected complex k-space in {path}")
        return {
            "kspace": torch.from_numpy(kspace.astype(np.complex64)),
            "target": None if target is None else torch.from_numpy(target),
            "volume": path.name,
            "slice": slice_index,
        }


class ReconstructionDataset(Dataset):
    # Convert complete k-space slices into reproducible 4x experiments.
    #
    # Scale is computed only from the zero-filled input, so reference/test target
    # information cannot influence preprocessing. The target is derived from the
    # same complete k-space, center-cropped to crop_size when given (320x320 for
    # fastMRI knee, which equals reconstruction_esc). Measured k-space and mask
    # stay on the full grid: the model and data consistency need all of it.
    # The provided fastMRI reference is retained only when it has the same grid
    # as the target, and is not used for training.

    def __init__(
        self,
        source: Dataset,
        acceleration: float = 4.0,
        center_fraction: float = 0.08,
        mask_seed: int = 42,
        scale_quantile: float = 0.99,
        crop_size: tuple[int, int] | None = None,
    ) -> None:
        self.source = source
        self.acceleration = acceleration
        self.center_fraction = center_fraction
        self.mask_seed = mask_seed
        self.scale_quantile = scale_quantile
        self.crop_size = None if crop_size is None else tuple(int(item) for item in crop_size)

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.source[index]
        full_kspace = sample["kspace"].to(torch.complex64)
        height, width = full_kspace.shape[-2:]
        mask = cartesian_mask(
            height,
            width,
            self.acceleration,
            self.center_fraction,
            self.mask_seed,
        )
        measured = apply_mask(full_kspace, mask)
        zero_filled = ifft2c(measured)
        scale = torch.quantile(zero_filled.abs(), self.scale_quantile).clamp_min(1e-8)
        target = ifft2c(full_kspace).abs() / scale
        if self.crop_size is not None:
            target = center_crop(target, self.crop_size)
        annotated = sample.get("target")
        if annotated is not None and tuple(annotated.shape) != tuple(target.shape):
            annotated = None
        result = {
            "measured_kspace": measured / scale,
            "mask": mask,
            "target": target,
            "scale": scale,
            "volume": sample["volume"],
            "slice": sample["slice"],
        }
        if annotated is not None:
            result["annotated_target"] = annotated / scale
        return result


def read_manifest(path: str | Path, data_root: str | Path) -> list[Path]:
    # Resolve one relative HDF5 filename per line, ignoring comments.
    root = Path(data_root)
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    files = [root / line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    missing = [str(item) for item in files if not item.is_file()]
    if missing:
        raise FileNotFoundError(f"manifest references missing files: {missing[:3]}")
    return files

