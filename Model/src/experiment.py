# Shared configuration, training, checkpoint, and evaluation utilities.

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.metrics import acquired_relative_residual, nmse, psnr, ssim
from src.transforms import center_crop, ifft2c


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def magnitude_l1(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # L1 between magnitudes, on the target's (possibly center-cropped) region.
    magnitude = center_crop(reconstruction.abs(), target.shape[-2:])
    return torch.nn.functional.l1_loss(magnitude, target)


def run_epoch(model, loader, device, optimizer=None, log_every=None, label="") -> float:
    # log_every: print the running mean loss every N batches (None = silent).
    training = optimizer is not None
    started = time.time()
    model.train(training)
    losses = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            measured = batch["measured_kspace"].to(device)
            mask = batch["mask"].to(device)
            target = batch["target"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(measured, mask)
            loss = magnitude_l1(output, target)
            if training:
                loss.backward()
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if log_every and len(losses) % log_every == 0:
                print(
                    f"  {label} {len(losses)}/{len(loader)} batches, mean L1 {np.mean(losses):.6f}, "
                    f"{time.time() - started:.0f} s",
                    flush=True,
                )
    if not losses:
        raise ValueError("data loader is empty")
    return float(np.mean(losses))


def save_checkpoint(path, model, optimizer, epoch, config, best_validation):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": config,
            "best_validation": best_validation,
        },
        destination,
    )


def load_checkpoint(path, model, optimizer=None, map_location="cpu") -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def evaluate_methods(main_model, ablation_model, loader, device, data_range="reference_max"):
    # Return slice records and equally weighted volume-level aggregates.
    main_model.eval()
    ablation_model.eval()
    records = []
    with torch.no_grad():
        for batch in loader:
            measured = batch["measured_kspace"].to(device)
            mask = batch["mask"].to(device)
            target = batch["target"].to(device)
            predictions = {
                "zero_filled": ifft2c(measured),
                "main": main_model(measured, mask),
                "ablation": ablation_model(measured, mask),
            }
            for item_index, volume in enumerate(batch["volume"]):
                reference = target[item_index].cpu().numpy()
                metric_range = (
                    float(np.max(reference)) if data_range == "reference_max" else float(data_range)
                )
                if metric_range <= 0:
                    raise ValueError("PSNR/SSIM data range must be positive")
                for method, prediction_batch in predictions.items():
                    prediction_complex = prediction_batch[item_index]
                    prediction = center_crop(prediction_complex.abs(), reference.shape).cpu().numpy()
                    records.append(
                        {
                            "volume": volume,
                            "slice": int(batch["slice"][item_index]),
                            "method": method,
                            "nmse": nmse(reference, prediction),
                            "psnr": psnr(reference, prediction, metric_range),
                            "ssim": ssim(reference, prediction, metric_range),
                            "residual": float(
                                acquired_relative_residual(
                                    prediction_complex, measured[item_index], mask[item_index]
                                ).cpu()
                            ),
                        }
                    )
    by_volume = defaultdict(lambda: defaultdict(list))
    for record in records:
        key = (record["volume"], record["method"])
        for metric in ("nmse", "psnr", "ssim", "residual"):
            by_volume[key][metric].append(record[metric])
    volumes = []
    for (volume, method), values in sorted(by_volume.items()):
        volumes.append(
            {"volume": volume, "method": method}
            | {metric: float(np.mean(items)) for metric, items in values.items()}
        )
    summary = []
    for method in ("zero_filled", "main", "ablation"):
        selected = [row for row in volumes if row["method"] == method]
        if selected:
            summary.append(
                {"method": method, "volumes": len(selected)}
                | {
                    metric: float(np.mean([row[metric] for row in selected]))
                    for metric in ("nmse", "psnr", "ssim", "residual")
                }
            )
    return {"slices": records, "volumes": volumes, "summary": summary}


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, indent=2), encoding="utf-8")
