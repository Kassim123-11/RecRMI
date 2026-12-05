# Create tiny fastMRI-shaped HDF5 volumes for integration testing only.
#
# These files are not research data and must never be used for reported results.

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def phantom(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1, 1, size, dtype=np.float32)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    image = np.zeros((size, size), dtype=np.float32)
    for _ in range(4):
        cx, cy = rng.uniform(-0.35, 0.35, size=2)
        rx, ry = rng.uniform(0.12, 0.55, size=2)
        value = rng.uniform(0.2, 1.0)
        image += value * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1)
    phase = rng.uniform(-0.7, 0.7) * xx + rng.uniform(-0.7, 0.7) * yy
    return image * np.exp(1j * phase)


def fft2c(image: np.ndarray) -> np.ndarray:
    shifted = np.fft.ifftshift(image, axes=(-2, -1))
    transformed = np.fft.fft2(shifted, axes=(-2, -1), norm="ortho")
    return np.fft.fftshift(transformed, axes=(-2, -1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--volumes", type=int, default=6)
    parser.add_argument("--slices", type=int, default=2)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.volumes < 3 or args.slices < 1 or args.size < 16:
        raise SystemExit("Need >=3 volumes, >=1 slice, and size >=16")
    import h5py

    args.output.mkdir(parents=True, exist_ok=True)
    for volume_index in range(args.volumes):
        images = np.stack(
            [phantom(args.size, args.seed + 100 * volume_index + index) for index in range(args.slices)]
        )
        kspace = fft2c(images).astype(np.complex64)
        reference = np.abs(images).astype(np.float32)
        path = args.output / f"synthetic_patient_{volume_index:03d}_volume_00.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("kspace", data=kspace)
            handle.create_dataset("reconstruction_esc", data=reference)
            handle.attrs["acquisition"] = "SYNTHETIC_INTEGRATION_TEST_ONLY"
            handle.attrs["patient_id"] = f"synthetic_patient_{volume_index:03d}"
    print(f"Created {args.volumes} synthetic integration-test volumes in {args.output}")


if __name__ == "__main__":
    main()
