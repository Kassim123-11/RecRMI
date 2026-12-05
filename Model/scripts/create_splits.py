# Create deterministic volume-level train/validation/test manifests.

import argparse
import random
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--patient-regex", help="Regex with one capture group extracting patient ID from filename")
    parser.add_argument("--patient-attr", help="HDF5 root attribute holding the patient ID (fastMRI: patient_id)")
    args = parser.parse_args()
    files = sorted(args.data_root.glob("*.h5"))
    if len(files) < 3:
        raise SystemExit("At least three volumes are required to form all partitions")
    if args.patient_regex and args.patient_attr:
        raise SystemExit("Use either --patient-regex or --patient-attr, not both")
    if args.patient_attr:
        import h5py

        groups = {}
        for path in files:
            with h5py.File(path, "r") as handle:
                if args.patient_attr not in handle.attrs:
                    raise SystemExit(f"Attribute {args.patient_attr!r} missing in {path.name}")
                patient = handle.attrs[args.patient_attr]
            patient = patient.decode() if isinstance(patient, bytes) else str(patient)
            groups.setdefault(patient, []).append(path)
        units = [groups[key] for key in sorted(groups)]
        print(f"Splitting by patient: {len(units)} patients, {len(files)} volumes.")
    elif args.patient_regex:
        groups = {}
        for path in files:
            match = re.search(args.patient_regex, path.name)
            if not match or len(match.groups()) != 1:
                raise SystemExit(f"Patient regex must match one capture group: {path.name}")
            groups.setdefault(match.group(1), []).append(path)
        units = list(groups.values())
    else:
        units = [[path] for path in files]
        print("No patient identifier supplied; splitting by volume and documenting this limitation.")
    rng = random.Random(args.seed)
    rng.shuffle(units)
    validation_count = max(1, round(len(units) * args.validation_fraction))
    test_count = max(1, round(len(units) * args.test_fraction))
    if validation_count + test_count >= len(units):
        raise SystemExit("Split fractions leave no training volumes")
    partitions = {
        "test": [path for unit in units[:test_count] for path in unit],
        "validation": [path for unit in units[test_count : test_count + validation_count] for path in unit],
        "train": [path for unit in units[test_count + validation_count :] for path in unit],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, items in partitions.items():
        text = "\n".join(item.name for item in sorted(items)) + "\n"
        (args.output / f"{name}.txt").write_text(text, encoding="utf-8")
        print(f"{name}: {len(items)} volumes")


if __name__ == "__main__":
    main()
