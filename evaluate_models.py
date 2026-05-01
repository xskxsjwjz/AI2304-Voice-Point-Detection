import argparse
import csv
from pathlib import Path
from typing import Dict, List

from common.io_utils import load_json


METRIC_FILES = {
    "task1": "task1/dev_metrics_task1.json",
    "task2_gmm": "task2/dev_metrics_task2_gmm.json",
    "task2_dnn": "task2/dev_metrics_task2_dnn.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect dev metrics into markdown/csv tables.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-md", type=Path, default=Path("metrics_summary.md"))
    parser.add_argument("--output-csv", type=Path, default=Path("metrics_summary.csv"))
    return parser.parse_args()


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def run(args: argparse.Namespace) -> None:
    rows: List[Dict[str, str]] = []

    for model_name, rel in METRIC_FILES.items():
        path = args.project_root / rel
        if not path.exists():
            continue
        data = load_json(path)
        row = {
            "model": model_name,
            "accuracy": fmt(data.get("accuracy", "")),
            "auc": fmt(data.get("auc", "")),
            "eer": fmt(data.get("eer", "")),
            "threshold": fmt(data.get("threshold", "")),
        }
        rows.append(row)

    md_path = args.project_root / args.output_md
    csv_path = args.project_root / args.output_csv

    with md_path.open("w", encoding="utf-8") as f:
        f.write("| Model | Accuracy | AUC | EER | Threshold |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                f"| {r['model']} | {r['accuracy']} | {r['auc']} | {r['eer']} | {r['threshold']} |\n"
            )

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "accuracy", "auc", "eer", "threshold"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved markdown summary: {md_path}")
    print(f"Saved csv summary: {csv_path}")


if __name__ == "__main__":
    run(parse_args())
