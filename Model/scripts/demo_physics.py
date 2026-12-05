# Run the first milestone on a synthetic complex image.

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.masks import apply_mask, cartesian_mask, effective_acceleration
from src.models.data_consistency import DataConsistency
from src.transforms import fft2c, ifft2c


def synthetic_image(size: int = 192) -> torch.Tensor:
    axis = torch.linspace(-1, 1, size)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    magnitude = (
        0.9 * ((xx / 0.75) ** 2 + (yy / 0.5) ** 2 < 1)
        + 0.5 * (((xx + 0.25) / 0.15) ** 2 + ((yy - 0.1) / 0.22) ** 2 < 1)
    )
    phase = 0.5 * xx - 0.25 * yy
    return magnitude * torch.exp(1j * phase)


def main() -> None:
    image = synthetic_image()
    full_kspace = fft2c(image)
    round_trip_error = (ifft2c(full_kspace) - image).abs().max().item()
    mask = cartesian_mask(*image.shape, acceleration=4, center_fraction=0.08, seed=42)
    measured = apply_mask(full_kspace, mask)
    zero_filled = ifft2c(measured)
    proposed = zero_filled + 0.05 * torch.randn_like(zero_filled)
    consistent = DataConsistency()(proposed, measured, mask)
    dc_error = (mask * (fft2c(consistent) - measured)).abs().max().item()

    output = Path("outputs/demo_physics.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        (torch.log1p(full_kspace.abs()), "log(1 + |k-space|)"),
        (mask, f"mask, R={effective_acceleration(mask):.3f}"),
        (image.abs(), "reference magnitude"),
        (zero_filled.abs(), "zero-filled magnitude"),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(15, 4))
    for axis, (value, title) in zip(axes, panels):
        axis.imshow(value.cpu(), cmap="gray")
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    print(f"FFT round-trip max error: {round_trip_error:.3e}")
    print(f"Data-consistency acquired max error: {dc_error:.3e}")
    print(f"Effective acceleration: {effective_acceleration(mask):.6f}")
    print(f"Saved figure: {output.resolve()}")


if __name__ == "__main__":
    main()

