# Validate and visualize authorized fastMRI single-coil HDF5 volumes.

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.masks import apply_mask, cartesian_mask, effective_acceleration
from src.transforms import ifft2c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/data_inspection"))
    args = parser.parse_args()
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit("Install h5py first: python -m pip install -r requirements.txt") from exc
    files = sorted(args.data_root.glob("*.h5"))
    if not files:
        raise SystemExit(f"No .h5 volumes found in {args.data_root}")
    rows = []
    first = None
    for path in files:
        with h5py.File(path, "r") as handle:
            if "kspace" not in handle:
                raise SystemExit(f"Missing kspace: {path}")
            shape = handle["kspace"].shape
            dtype = handle["kspace"].dtype
            if len(shape) != 3 or not np.issubdtype(dtype, np.complexfloating):
                raise SystemExit(f"Not single-coil complex [slice,H,W]: {path}, {shape}, {dtype}")
            reference_key = next((key for key in ("reconstruction_esc", "reconstruction_rss") if key in handle), None)
            reference_shape = tuple(handle[reference_key].shape) if reference_key else None
            rows.append((path.name, shape, str(dtype), reference_key, reference_shape, dict(handle.attrs)))
            if first is None:
                index = shape[0] // 2
                first = (path.name, np.asarray(handle["kspace"][index]))
    args.output.mkdir(parents=True, exist_ok=True)
    report = ["# fastMRI data inspection", "", f"Volumes: {len(rows)}", ""]
    for name, shape, dtype, key, ref_shape, attrs in rows:
        report.append(f"- `{name}`: k-space={shape} {dtype}; reference={key} {ref_shape}; attrs={attrs}")
    (args.output / "inventory.md").write_text("\n".join(report), encoding="utf-8")
    name, array = first
    kspace = torch.from_numpy(array.astype(np.complex64))
    image = ifft2c(kspace)
    mask = cartesian_mask(*kspace.shape, acceleration=4, center_fraction=0.08, seed=42)
    zero_filled = ifft2c(apply_mask(kspace, mask))
    figure, axes = plt.subplots(1, 4, figsize=(15, 4))
    panels = ((torch.log1p(kspace.abs()), "Full k-space"), (image.abs(), "Complete reconstruction"), (mask, f"Mask R={effective_acceleration(mask):.3f}"), (zero_filled.abs(), "Zero-filled"))
    for axis, (value, title) in zip(axes, panels):
        axis.imshow(value, cmap="gray")
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle(f"{name}: middle slice")
    figure.tight_layout()
    figure.savefig(args.output / "first_volume.png", dpi=180)
    print(f"Validated {len(rows)} single-coil volumes; output: {args.output}")


if __name__ == "__main__":
    main()
