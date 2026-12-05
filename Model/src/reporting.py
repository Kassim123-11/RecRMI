# Tables, qualitative figures, and a reproducible Markdown report.

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


def write_csv(path: str | Path, rows: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        destination.write_text("", encoding="utf-8")
        return
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_training_curve(path: str | Path, history: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 4))
    epochs = [row["epoch"] for row in history]
    axis.plot(epochs, [row["train_l1"] for row in history], label="Train L1")
    axis.plot(epochs, [row["validation_l1"] for row in history], label="Validation L1")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Magnitude L1")
    axis.set_title("Training and validation history")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def save_comparison_figure(
    path: str | Path,
    reference: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> None:
    # Save matched reconstructions and absolute errors with common scales.
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    names = ("zero_filled", "main", "ablation")
    image_limit = float(np.quantile(reference, 0.995)) or 1.0
    errors = {name: np.abs(predictions[name] - reference) for name in names}
    error_limit = max(float(np.quantile(value, 0.995)) for value in errors.values()) or 1.0
    figure, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes[0, 0].imshow(reference, cmap="gray", vmin=0, vmax=image_limit)
    axes[0, 0].set_title("Reference")
    axes[1, 0].axis("off")
    for column, name in enumerate(names, start=1):
        axes[0, column].imshow(predictions[name], cmap="gray", vmin=0, vmax=image_limit)
        axes[0, column].set_title(name.replace("_", " ").title())
        error_image = axes[1, column].imshow(errors[name], cmap="magma", vmin=0, vmax=error_limit)
        axes[1, column].set_title("Absolute error")
    for axis in axes.ravel():
        axis.axis("off")
    figure.colorbar(error_image, ax=list(axes[1, 1:]), fraction=0.025, label="Absolute error")
    figure.suptitle("Matched reconstruction comparison")
    figure.subplots_adjust(wspace=0.04, hspace=0.08, top=0.9)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _markdown_table(rows: Iterable[dict]) -> str:
    rows = list(rows)
    if not rows:
        return "No results available."
    columns = list(rows[0])
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.6g}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    path: str | Path,
    summary: list[dict],
    figure_paths: list[str],
    dataset_label: str,
    scientific_results: bool,
    crop_size: list[int] | tuple[int, int] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    region = (
        f"central {crop_size[0]}x{crop_size[1]} crop of the magnitude image (equals reconstruction_esc for fastMRI)"
        if crop_size
        else "full reconstruction grid (no crop)"
    )
    figures = "\n".join(f"- `{item}`" for item in figure_paths) or "- No figures generated."
    warning = "" if scientific_results else "\n> **ENGINEERING SMOKE TEST ONLY:** These are synthetic data and are not project results.\n"
    text = f"""# Sujet 2 — Experimental report
{warning}

## Protocol

- Dataset: {dataset_label}, complete k-space volumes.
- Acquisition simulation: documented Cartesian mask, retained center, target acceleration 4x.
- Baselines: zero-filled; three independent CNN cascades with hard data consistency; separately trained three-CNN ablation without data consistency.
- CNN channels: 2-16-32-16-2, 3x3 convolutions, padding 1, ReLU except output, residual update.
- Objective: L1 loss on magnitude images.
- Loss and image-metric region: {region}; the k-space residual uses the full grid.
- Selection: validation L1 only; test data used once after checkpoint selection.
- Metrics: NMSE, PSNR, SSIM on magnitudes and relative residual on acquired coefficients.
- PSNR/SSIM range: maximum of each normalized reference slice.
- Aggregation: slices averaged within each volume, then volumes weighted equally.

## Test summary

{_markdown_table(summary)}

## Generated qualitative comparisons

{figures}

## Interpretation checklist

- Compare main-model image metrics with zero-filled to measure learned reconstruction benefit.
- Compare main with ablation to isolate the contribution of data consistency.
- Confirm the main-model acquired-coefficient residual is near floating-point precision.
- Inspect error maps for removed anatomy, hallucinated structure, and edge artifacts.
- Discuss typical cases and the worst volume rather than reporting only averages.

## Limitations

- Results apply to the selected single-coil knee subset and one 4x Cartesian sampling policy.
- Simulated retrospective undersampling is not identical to a prospectively accelerated scan.
- Image metrics do not establish diagnostic or clinical quality.
- If patient identifiers were unavailable, volume-level separation limits the leakage guarantee and must be reported.
- Random initialization and compact training resources may produce run-to-run variation; the seed and configuration accompany checkpoints.
"""
    destination.write_text(text, encoding="utf-8")
