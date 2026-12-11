# Train either the main model or the no-data-consistency ablation.

import argparse
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import FastMRISingleCoilDataset, ReconstructionDataset, read_manifest
from src.experiment import load_checkpoint, load_config, resolve_device, run_epoch, save_checkpoint, seed_everything
from src.models import UnrolledReconstructor
from src.reporting import save_training_curve, write_csv


def make_loader(config, partition, shuffle):
    data = config["data"]
    files = read_manifest(Path(data["split_dir"]) / f"{partition}.txt", data["root"])
    dataset = ReconstructionDataset(
        FastMRISingleCoilDataset(files, data.get("train_slice_fraction")),
        data["acceleration"], data["center_fraction"], data["mask_seed"],
        crop_size=data.get("crop_size"),
    )
    return DataLoader(
        dataset, batch_size=config["training"]["batch_size"], shuffle=shuffle,
        num_workers=config["training"]["num_workers"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--variant", choices=("main", "ablation"), default="main")
    parser.add_argument("--resume")
    parser.add_argument("--max-hours", type=float, help="stop after the epoch that would overrun this time budget")
    args = parser.parse_args()
    started = time.time()
    config = load_config(args.config)
    seed_everything(config["seed"])
    device = resolve_device(config["training"]["device"])
    model = UnrolledReconstructor(
        config["model"]["cascades"], use_data_consistency=args.variant == "main"
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    start_epoch, best, history = 0, float("inf"), []
    if args.resume:
        state = load_checkpoint(args.resume, model, optimizer, device)
        start_epoch, best = state["epoch"] + 1, state["best_validation"]
    train_loader = make_loader(config, "train", True)
    validation_loader = make_loader(config, "validation", False)
    directory = Path(config["training"]["checkpoint_dir"]) / args.variant
    print(
        f"{args.variant}: {len(train_loader)} training / {len(validation_loader)} validation slices on {device}",
        flush=True,
    )
    for epoch in range(start_epoch, config["training"]["epochs"]):
        train_loss = run_epoch(model, train_loader, device, optimizer, log_every=500, label=f"epoch {epoch:03d} train")
        validation_loss = run_epoch(model, validation_loader, device)
        if validation_loss < best:
            best = validation_loss
            save_checkpoint(directory / "best.pt", model, optimizer, epoch, config, best)
        save_checkpoint(directory / "last.pt", model, optimizer, epoch, config, best)
        history.append({"epoch": epoch, "train_l1": train_loss, "validation_l1": validation_loss})
        history_path = directory / "history.csv"
        if args.resume and history_path.exists() and len(history) == 1:
            import csv
            with history_path.open(newline="", encoding="utf-8") as handle:
                previous = [
                    {"epoch": int(row["epoch"]), "train_l1": float(row["train_l1"]), "validation_l1": float(row["validation_l1"])}
                    for row in csv.DictReader(handle)
                    if int(row["epoch"]) < start_epoch
                ]
            history = previous + history
        write_csv(history_path, history)
        save_training_curve(directory / "history.png", history)
        print(f"epoch={epoch:03d} train_l1={train_loss:.6f} validation_l1={validation_loss:.6f}", flush=True)
        if args.max_hours:
            elapsed = time.time() - started
            per_epoch = elapsed / (epoch - start_epoch + 1)
            if elapsed + per_epoch > args.max_hours * 3600 and epoch + 1 < config["training"]["epochs"]:
                print(f"time budget of {args.max_hours} h reached after epoch {epoch}; stopping", flush=True)
                break


if __name__ == "__main__":
    main()
