import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import librosa
import numpy as np

from vad_utils import parse_vad_label, prediction_to_vad_label
from common.config import AudioConfig


def list_wav_ids(split_dir: Path) -> List[str]:
    return sorted(p.stem for p in split_dir.glob("*.wav"))


def load_wav(path: Path, sample_rate: int) -> np.ndarray:
    audio, _ = librosa.load(path.as_posix(), sr=sample_rate, mono=True)
    return audio.astype(np.float32)


def read_timestamp_labels(path: Path) -> Dict[str, str]:
    """Read raw timestamp labels for each utterance id."""
    labels: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for linenum, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            utt_id = parts[0]
            ts = parts[1] if len(parts) > 1 else ""
            if utt_id in labels:
                raise ValueError(f"Duplicated id {utt_id} ({path}:{linenum})")
            labels[utt_id] = ts
    return labels


def timestamp_to_frame_labels(
    ts_label: str,
    cfg: AudioConfig,
) -> np.ndarray:
    if not ts_label:
        return np.zeros(0, dtype=np.int64)
    labels = parse_vad_label(ts_label, frame_size=cfg.frame_size, frame_shift=cfg.frame_shift)
    return np.asarray(labels, dtype=np.int64)


def align_frame_labels(labels: np.ndarray, num_frames: int) -> np.ndarray:
    if labels.shape[0] >= num_frames:
        return labels[:num_frames]
    return np.pad(labels, (0, num_frames - labels.shape[0]), mode="constant")


def frame_prob_to_timestamp(prob: np.ndarray, cfg: AudioConfig, threshold: float) -> str:
    return prediction_to_vad_label(
        prob.astype(float).tolist(),
        frame_size=cfg.frame_size,
        frame_shift=cfg.frame_shift,
        threshold=threshold,
    )


def save_test_labels(path: Path, predictions: Sequence[Tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for utt_id, ts in predictions:
            if ts:
                f.write(f"{utt_id} {ts}\n")
            else:
                f.write(f"{utt_id}\n")


def save_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
