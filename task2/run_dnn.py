import argparse
from pathlib import Path
from typing import Callable, List, Tuple
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in [Path(p).as_posix() for p in map(Path, sys.path) if p]:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common.config import AudioConfig, ProjectPaths
from common.dataset import build_test_utt_dataset, build_train_dev_frame_dataset
from common.features import apply_cmvn, fbank_features, mfcc_features, stack_context
from common.io_utils import frame_prob_to_timestamp, save_json, save_test_labels
from common.metrics import evaluate_scores
from common.postprocess import postprocess_prob
from common.tuning import search_best_threshold


def make_extractor(feature_type: str) -> Callable:
    if feature_type == "mfcc":
        return lambda audio, cfg: mfcc_features(audio, cfg, n_mfcc=13, with_delta=True, with_delta2=True)
    if feature_type == "fbank":
        return lambda audio, cfg: fbank_features(audio, cfg, n_mels=40)
    raise ValueError(f"Unsupported feature_type={feature_type}")


class VADDNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task2-DNN: MFCC/FBank + DNN VAD")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--feature-type", type=str, default="mfcc", choices=["mfcc", "fbank"])
    parser.add_argument("--context-left", type=int, default=2)
    parser.add_argument("--context-right", type=int, default=2)

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max-train-frames", type=int, default=1200000)
    parser.add_argument("--utt-limit", type=int, default=0)

    parser.add_argument("--median-kernel", type=int, default=5)
    parser.add_argument("--min-speech-frames", type=int, default=3)
    parser.add_argument("--max-silence-gap-frames", type=int, default=3)

    parser.add_argument("--frame-size", type=float, default=0.032)
    parser.add_argument("--frame-shift", type=float, default=0.008)
    parser.add_argument("--sample-rate", type=int, default=16000)
    return parser.parse_args()


def sample_frames(x: np.ndarray, y: np.ndarray, max_n: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    if max_n <= 0 or x.shape[0] <= max_n:
        return x, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(x.shape[0], size=max_n, replace=False)
    return x[idx], y[idx]


def prepare_context_dataset(
    feats_per_utt: List[np.ndarray],
    labels_per_utt: List[np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    left: int,
    right: int,
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for feat, label in zip(feats_per_utt, labels_per_utt):
        if feat.shape[0] == 0:
            continue
        feat_norm, _, _ = apply_cmvn(feat, mean=mean, std=std)
        feat_ctx = stack_context(feat_norm, left=left, right=right)
        xs.append(feat_ctx)
        ys.append(label.astype(np.float32))
    x = np.concatenate(xs, axis=0) if xs else np.zeros((0, 0), dtype=np.float32)
    y = np.concatenate(ys, axis=0) if ys else np.zeros((0,), dtype=np.float32)
    return x, y


def infer_prob(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 8192) -> np.ndarray:
    if x.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], batch_size):
            xb = torch.from_numpy(x[i : i + batch_size]).float().to(device)
            logits = model(xb)
            prob = torch.sigmoid(logits).cpu().numpy()
            out.append(prob)
    return np.concatenate(out, axis=0).astype(np.float32)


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

    train_x, train_y, _, train_feats_per_utt, train_labels_per_utt = build_train_dev_frame_dataset(
        paths.wav_split_dir("train"),
        paths.label_file("train"),
        cfg,
        extractor,
        utt_limit=args.utt_limit,
    )
    _, _, _, dev_feats_per_utt, dev_labels_per_utt = build_train_dev_frame_dataset(
        paths.wav_split_dir("dev"),
        paths.label_file("dev"),
        cfg,
        extractor,
        utt_limit=args.utt_limit,
    )

    _, mean, std = apply_cmvn(train_x)

    train_ctx_x, train_ctx_y = prepare_context_dataset(
        train_feats_per_utt,
        train_labels_per_utt,
        mean,
        std,
        args.context_left,
        args.context_right,
    )
    dev_ctx_x, dev_ctx_y = prepare_context_dataset(
        dev_feats_per_utt,
        dev_labels_per_utt,
        mean,
        std,
        args.context_left,
        args.context_right,
    )

    train_ctx_x, train_ctx_y = sample_frames(train_ctx_x, train_ctx_y, args.max_train_frames, seed=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VADDNN(
        in_dim=train_ctx_x.shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    pos = float((train_ctx_y == 1).sum())
    neg = float((train_ctx_y == 0).sum())
    pos_weight = torch.tensor([(neg + 1e-6) / (pos + 1e-6)], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    dataset = TensorDataset(
        torch.from_numpy(train_ctx_x).float(),
        torch.from_numpy(train_ctx_y).float(),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            bs = xb.shape[0]
            loss_sum += float(loss.item()) * bs
            n += bs
        print(f"Epoch {epoch}/{args.epochs}, loss={loss_sum / max(n, 1):.6f}")

    dev_prob = infer_prob(model, dev_ctx_x, device=device)
    best_thr = search_best_threshold(dev_ctx_y.astype(np.int64), dev_prob, lo=0.1, hi=0.9, num=161)
    metrics = evaluate_scores(dev_ctx_y.astype(np.int64), dev_prob, threshold=best_thr)
    metrics.update(
        {
            "feature_type": args.feature_type,
            "context_left": args.context_left,
            "context_right": args.context_right,
            "epochs": args.epochs,
        }
    )

    save_json(out / f"dev_metrics_task2_{args.feature_type}_dnn.json", metrics)

    ckpt = {
        "state_dict": model.state_dict(),
        "in_dim": train_ctx_x.shape[1],
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "mean": mean,
        "std": std,
        "cfg": {
            "sample_rate": cfg.sample_rate,
            "frame_size": cfg.frame_size,
            "frame_shift": cfg.frame_shift,
        },
        "feature_type": args.feature_type,
        "context_left": args.context_left,
        "context_right": args.context_right,
        "threshold": best_thr,
    }
    torch.save(ckpt, out / "task2_dnn.pt")

    # Test inference.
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
        feat_norm, _, _ = apply_cmvn(feat, mean=mean, std=std)
        feat_ctx = stack_context(feat_norm, left=args.context_left, right=args.context_right)
        prob = infer_prob(model, feat_ctx, device=device)
        binary = postprocess_prob(
            prob,
            threshold=best_thr,
            median_kernel=args.median_kernel,
            min_speech_frames=args.min_speech_frames,
            max_silence_gap_frames=args.max_silence_gap_frames,
        )
        ts = frame_prob_to_timestamp(binary.astype(np.float32), cfg, threshold=0.5)
        predictions.append((utt_id, ts))

    save_test_labels(out / "test_label_dnn.txt", predictions)
    # Final submission label for task2 defaults to DNN.
    save_test_labels(out / "test_label.txt", predictions)

    print("Task2-DNN done.")
    print("Dev metrics:", metrics)
    print(f"Saved test label to: {out / 'test_label.txt'}")


if __name__ == "__main__":
    run(parse_args())
