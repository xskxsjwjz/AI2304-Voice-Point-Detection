import argparse
from pathlib import Path
from typing import List
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in [Path(p).as_posix() for p in map(Path, sys.path) if p]:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from common.config import AudioConfig, ProjectPaths
from common.dataset import build_test_utt_dataset, build_train_dev_frame_dataset
from common.features import task1_features
from common.io_utils import frame_prob_to_timestamp, save_json, save_test_labels
from common.metrics import evaluate_scores
from common.postprocess import postprocess_prob
from common.tuning import search_best_threshold


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task1: short-time features + linear/threshold classifier")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mode", type=str, default="logistic", choices=["logistic", "threshold"])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--utt-limit", type=int, default=0, help="Only use first N utterances per split for quick debug.")

    parser.add_argument("--median-kernel", type=int, default=5)
    parser.add_argument("--min-speech-frames", type=int, default=3)
    parser.add_argument("--max-silence-gap-frames", type=int, default=3)

    parser.add_argument("--frame-size", type=float, default=0.032)
    parser.add_argument("--frame-shift", type=float, default=0.008)
    parser.add_argument("--sample-rate", type=int, default=16000)
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    cfg = AudioConfig(
        sample_rate=args.sample_rate,
        frame_size=args.frame_size,
        frame_shift=args.frame_shift,
    )
    paths = ProjectPaths(root=args.project_root)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # Only use dev split for Task1. Do an internal 80/20 split on dev frames (train/val).
    dev_x, dev_y, _, _, _ = build_train_dev_frame_dataset(
        paths.wav_split_dir("dev"),
        paths.label_file("dev"),
        cfg,
        task1_features,
        utt_limit=args.utt_limit,
    )

    if dev_x.shape[0] == 0:
        raise RuntimeError("Empty dataset encountered. Please check data paths.")

    # split dev frames into train/val (80/20)
    try:
        stratify = dev_y if len(np.unique(dev_y)) > 1 else None
    except Exception:
        stratify = None

    if stratify is not None:
        tr_x, val_x, tr_y, val_y = train_test_split(
            dev_x, dev_y, test_size=0.2, random_state=42, shuffle=True, stratify=dev_y
        )
    else:
        tr_x, val_x, tr_y, val_y = train_test_split(
            dev_x, dev_y, test_size=0.2, random_state=42, shuffle=True
        )

    scaler = StandardScaler()
    tr_x_std = scaler.fit_transform(tr_x)
    val_x_std = scaler.transform(val_x)

    model_info = {"mode": args.mode}

    if args.mode == "logistic":
        clf = LogisticRegression(
            max_iter=200,
            class_weight="balanced",
            solver="liblinear",
            random_state=42,
        )
        clf.fit(tr_x_std, tr_y)
        val_score = clf.predict_proba(val_x_std)[:, 1].astype(np.float32)
        joblib.dump({"model": clf, "scaler": scaler, "cfg": cfg}, out / "task1_logistic.joblib")
    else:
        # Threshold baseline: use normalized log-energy only.
        e_idx = 0
        tr_energy = tr_x_std[:, e_idx]
        val_energy = val_x_std[:, e_idx]
        mu = float(tr_energy.mean())
        std = float(tr_energy.std() + 1e-8)
        val_score = sigmoid((val_energy - mu) / std).astype(np.float32)
        model_info["energy_mu"] = mu
        model_info["energy_std"] = std
        joblib.dump({"model": None, "scaler": scaler, "cfg": cfg, "threshold_model": model_info}, out / "task1_threshold.joblib")

    # tune/search threshold on validation portion of dev
    best_thr = search_best_threshold(val_y, val_score, lo=0.1, hi=0.9, num=161)
    metrics = evaluate_scores(val_y, val_score, threshold=best_thr)
    metrics.update(model_info)
    save_json(out / f"dev_metrics_task1_{args.mode}.json", metrics)

    # Test inference.
    test_ids, test_feats = build_test_utt_dataset(
        paths.wav_split_dir("test"),
        cfg,
        task1_features,
        utt_limit=args.utt_limit,
    )

    predictions: List[tuple] = []
    for utt_id, feat in zip(test_ids, test_feats):
        feat_std = scaler.transform(feat) if feat.shape[0] > 0 else feat
        if args.mode == "logistic":
            prob = clf.predict_proba(feat_std)[:, 1] if feat_std.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
        else:
            score = (feat_std[:, 0] - model_info["energy_mu"]) / model_info["energy_std"] if feat_std.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
            prob = sigmoid(score)

        binary = postprocess_prob(
            prob,
            threshold=best_thr,
            median_kernel=args.median_kernel,
            min_speech_frames=args.min_speech_frames,
            max_silence_gap_frames=args.max_silence_gap_frames,
        )
        ts = frame_prob_to_timestamp(binary.astype(np.float32), cfg, threshold=0.5)
        predictions.append((utt_id, ts))

    save_test_labels(out / f"test_label_{args.mode}.txt", predictions)

    print("Task1 done.")
    print("Dev metrics:", metrics)
    print(f"Saved test label to: {out / 'test_label.txt'}")


if __name__ == "__main__":
    run(parse_args())
