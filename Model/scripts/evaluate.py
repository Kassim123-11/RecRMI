# Evaluate frozen main and ablation checkpoints on untouched test volumes.

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import FastMRISingleCoilDataset, ReconstructionDataset, read_manifest
from src.experiment import evaluate_methods, load_checkpoint, load_config, resolve_device, write_json
from src.models import UnrolledReconstructor
from src.reporting import save_comparison_figure, write_csv, write_report
from src.transforms import center_crop, ifft2c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--main-checkpoint", default="outputs/checkpoints/main/best.pt")
    parser.add_argument("--ablation-checkpoint", default="outputs/checkpoints/ablation/best.pt")
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(config["training"]["device"])
    data = config["data"]
    files = read_manifest(Path(data["split_dir"]) / "test.txt", data["root"])
    dataset = ReconstructionDataset(
        FastMRISingleCoilDataset(files), data["acceleration"], data["center_fraction"], data["mask_seed"],
        crop_size=data.get("crop_size"),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=config["training"]["num_workers"])
    main_model = UnrolledReconstructor(config["model"]["cascades"], True).to(device)
    ablation = UnrolledReconstructor(config["model"]["cascades"], False).to(device)
    load_checkpoint(args.main_checkpoint, main_model, map_location=device)
    load_checkpoint(args.ablation_checkpoint, ablation, map_location=device)
    result = evaluate_methods(main_model, ablation, loader, device, config["evaluation"]["data_range"])
    output_dir = Path(config["evaluation"]["output_dir"])
    destination = output_dir / "metrics.json"
    write_json(destination, result)
    write_csv(output_dir / "slice_metrics.csv", result["slices"])
    write_csv(output_dir / "volume_metrics.csv", result["volumes"])
    write_csv(output_dir / "summary.csv", result["summary"])
    figure_paths = []
    with torch.no_grad():
        for figure_index, batch in enumerate(loader):
            if figure_index >= 8:
                break
            measured = batch["measured_kspace"].to(device)
            mask = batch["mask"].to(device)
            reference = batch["target"][0].numpy()
            outputs = {
                "zero_filled": ifft2c(measured),
                "main": main_model(measured, mask),
                "ablation": ablation(measured, mask),
            }
            predictions = {
                name: center_crop(value[0].abs(), reference.shape).cpu().numpy()
                for name, value in outputs.items()
            }
            filename = f"{Path(batch['volume'][0]).stem}_slice_{int(batch['slice'][0]):03d}.png"
            figure_path = output_dir / "figures" / filename
            save_comparison_figure(figure_path, reference, predictions)
            figure_paths.append(str(figure_path))
    write_report(
        output_dir / "REPORT.md",
        result["summary"],
        figure_paths,
        config["evaluation"]["dataset_label"],
        config["evaluation"]["scientific_results"],
        data.get("crop_size"),
    )
    for row in result["summary"]:
        print(row)
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
