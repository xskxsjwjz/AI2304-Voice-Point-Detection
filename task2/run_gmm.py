import argparse
from pathlib import Path
from typing import Callable, List
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in [Path(p).as_posix() for p in map(Path, sys.path) if p]:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture

from common.config import AudioConfig, ProjectPaths
from common.dataset import build_test_utt_dataset, build_train_dev_frame_dataset
from common.features import apply_cmvn, fbank_features, mfcc_features
from common.io_utils import frame_prob_to_timestamp, save_json, save_test_labels
from common.metrics import evaluate_scores
from common.postprocess import postprocess_prob
from common.tuning import search_best_threshold


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def make_extractor(feature_type: str) -> Callable:
    if feature_type == "mfcc":
        return lambda audio, cfg: mfcc_features(audio, cfg, n_mfcc=13, with_delta=True, with_delta2=True)
    if feature_type == "fbank":
        return lambda audio, cfg: fbank_features(audio, cfg, n_mels=40)
    raise ValueError(f"Unsupported feature_type={feature_type}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task2-GMM: MFCC/FBank + GMM VAD")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--feature-type", type=str, default="mfcc", choices=["mfcc", "fbank"])
    parser.add_argument("--n-components", type=int, default=8)
    parser.add_argument("--covariance-type", type=str, default="diag", choices=["full", "diag", "tied", "spherical"])
    parser.add_argument("--max-class-samples", type=int, default=400000)
    parser.add_argument("--utt-limit", type=int, default=0)

    parser.add_argument("--median-kernel", type=int, default=5)
    parser.add_argument("--min-speech-frames", type=int, default=3)
    parser.add_argument("--max-silence-gap-frames", type=int, default=3)

    parser.add_argument("--frame-size", type=float, default=0.032)
    parser.add_argument("--frame-shift", type=float, default=0.008)
    parser.add_argument("--sample-rate", type=int, default=16000)
    return parser.parse_args()


def sample_rows(x: np.ndarray, max_n: int, seed: int = 42) -> np.ndarray:
    if max_n <= 0 or x.shape[0] <= max_n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(x.shape[0], size=max_n, replace=False)
    return x[idx]


def run(args: argparse.Namespace) -> None:
    cfg = AudioConfig(
        sample_rate=args.sample_rate,
        frame_size=args.frame_size,
        frame_shift=args.frame_shift,
    )
    paths = ProjectPaths(root=args.project_root)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    extractor = make_extractor(args.feature_type)

    train_x, train_y, _, _, _ = build_train_dev_frame_dataset(
        paths.wav_split_dir("train"),
        paths.label_file("train"),
        cfg,
        extractor,
        utt_limit=args.utt_limit,
    )
    dev_x, dev_y, _, _, _ = build_train_dev_frame_dataset(
        paths.wav_split_dir("dev"),
        paths.label_file("dev"),
        cfg,
        extractor,
        utt_limit=args.utt_limit,
    )

    train_x, cmvn_mean, cmvn_std = apply_cmvn(train_x)
    dev_x, _, _ = apply_cmvn(dev_x, mean=cmvn_mean, std=cmvn_std)

    x_speech = train_x[train_y == 1]
    x_silence = train_x[train_y == 0]
    x_speech = sample_rows(x_speech, args.max_class_samples, seed=42)
    x_silence = sample_rows(x_silence, args.max_class_samples, seed=43)

    gmm_speech = GaussianMixture(
        n_components=args.n_components,
        covariance_type=args.covariance_type,
        random_state=42,
        reg_covar=1e-4,
        max_iter=200,
    )
    gmm_silence = GaussianMixture(
        n_components=args.n_components,
        covariance_type=args.covariance_type,
        random_state=43,
        reg_covar=1e-4,
        max_iter=200,
    )

    # Ensure float64 for numerical stability
    x_speech_f64 = x_speech.astype(np.float64)
    x_silence_f64 = x_silence.astype(np.float64)
    dev_x_f64 = dev_x.astype(np.float64)

    gmm_speech.fit(x_speech_f64)
    gmm_silence.fit(x_silence_f64)

    dev_llr = gmm_speech.score_samples(dev_x_f64) - gmm_silence.score_samples(dev_x_f64)
    dev_score = sigmoid(dev_llr.astype(np.float32))

    best_thr = search_best_threshold(dev_y, dev_score, lo=0.1, hi=0.9, num=161)
    metrics = evaluate_scores(dev_y, dev_score, threshold=best_thr)
    metrics.update(
        {
            "feature_type": args.feature_type,
            "n_components": args.n_components,
            "covariance_type": args.covariance_type,
        }
    )

    save_json(out / f"dev_metrics_task2_{args.feature_type}_gmm.json", metrics)
    joblib.dump(
        {
            "gmm_speech": gmm_speech,
            "gmm_silence": gmm_silence,
            "cmvn_mean": cmvn_mean,
            "cmvn_std": cmvn_std,
            "cfg": cfg,
            "feature_type": args.feature_type,
            "threshold": best_thr,
        },
        out / "task2_gmm.joblib",
    )

    test_ids, test_feats = build_test_utt_dataset(
        paths.wav_split_dir("test"),
        cfg,
        extractor,
        utt_limit=args.utt_limit,
    )

    predictions: List[tuple] = []
    for utt_id, feat in zip(test_ids, test_feats):
        if feat.shape[0] == 0:
            predictions.append((utt_id, ""))
            continue
        feat, _, _ = apply_cmvn(feat, mean=cmvn_mean, std=cmvn_std)
        feat_f64 = feat.astype(np.float64)
        llr = gmm_speech.score_samples(feat_f64) - gmm_silence.score_samples(feat_f64)
        prob = sigmoid(llr.astype(np.float32))
        binary = postprocess_prob(
            prob,
            threshold=best_thr,
            median_kernel=args.median_kernel,
            min_speech_frames=args.min_speech_frames,
            max_silence_gap_frames=args.max_silence_gap_frames,
        )
        ts = frame_prob_to_timestamp(binary.astype(np.float32), cfg, threshold=0.5)
        predictions.append((utt_id, ts))

    save_test_labels(out / "test_label_gmm.txt", predictions)
    print("Task2-GMM done.")
    print("Dev metrics:", metrics)
    print(f"Saved test label to: {out / 'test_label_gmm.txt'}")


if __name__ == "__main__":
    run(parse_args())
