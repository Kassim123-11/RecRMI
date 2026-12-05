import csv
from pathlib import Path

import numpy as np

from src.reporting import save_comparison_figure, save_training_curve, write_csv, write_report


def test_reporting_artifacts(tmp_path: Path):
    reference = np.zeros((24, 24), dtype=np.float32)
    reference[6:18, 7:17] = 1
    predictions = {
        "zero_filled": reference * 0.8,
        "main": reference * 0.98,
        "ablation": reference * 0.9,
    }
    figure = tmp_path / "comparison.png"
    save_comparison_figure(figure, reference, predictions)
    assert figure.stat().st_size > 0
    rows = [{"method": "main", "nmse": 0.01}]
    table = tmp_path / "summary.csv"
    write_csv(table, rows)
    with table.open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle))[0]["method"] == "main"
    report = tmp_path / "REPORT.md"
    write_report(report, rows, [str(figure)], "synthetic test", False)
    text = report.read_text(encoding="utf-8")
    assert "Test summary" in text and "main" in text and "Limitations" in text
    assert "ENGINEERING SMOKE TEST ONLY" in text
    curve = tmp_path / "history.png"
    save_training_curve(curve, [{"epoch": 0, "train_l1": 0.2, "validation_l1": 0.3}])
    assert curve.stat().st_size > 0
