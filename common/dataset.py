from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from common.config import AudioConfig
from common.io_utils import (
    align_frame_labels,
    list_wav_ids,
    load_wav,
    read_timestamp_labels,
    timestamp_to_frame_labels,
)


def build_train_dev_frame_dataset(
    wav_dir: Path,
    label_path: Path,
    cfg: AudioConfig,
    feature_extractor: Callable[[np.ndarray, AudioConfig], np.ndarray],
    utt_limit: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[np.ndarray], List[np.ndarray]]:
    """Build both concatenated and per-utterance frame dataset."""
    ts_map = read_timestamp_labels(label_path)
    utt_ids = list_wav_ids(wav_dir)
    if utt_limit > 0:
        utt_ids = utt_ids[:utt_limit]

    feats_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    per_utt_feats: List[np.ndarray] = []
    per_utt_labels: List[np.ndarray] = []

    for utt_id in utt_ids:
        wav_path = wav_dir / f"{utt_id}.wav"
        audio = load_wav(wav_path, cfg.sample_rate)
        feat = feature_extractor(audio, cfg)

        ts = ts_map.get(utt_id, "")
        raw_label = timestamp_to_frame_labels(ts, cfg)
        frame_label = align_frame_labels(raw_label, feat.shape[0])

        per_utt_feats.append(feat)
        per_utt_labels.append(frame_label)

        if feat.shape[0] > 0:
            feats_all.append(feat)
            labels_all.append(frame_label)

    x = np.concatenate(feats_all, axis=0) if feats_all else np.zeros((0, 0), dtype=np.float32)
    y = np.concatenate(labels_all, axis=0) if labels_all else np.zeros((0,), dtype=np.int64)
    return x, y, utt_ids, per_utt_feats, per_utt_labels


def build_test_utt_dataset(
    wav_dir: Path,
    cfg: AudioConfig,
    feature_extractor: Callable[[np.ndarray, AudioConfig], np.ndarray],
    utt_limit: int = 0,
) -> Tuple[List[str], List[np.ndarray]]:
    utt_ids = list_wav_ids(wav_dir)
    if utt_limit > 0:
        utt_ids = utt_ids[:utt_limit]

    feats: List[np.ndarray] = []
    for utt_id in utt_ids:
        wav_path = wav_dir / f"{utt_id}.wav"
        audio = load_wav(wav_path, cfg.sample_rate)
        feat = feature_extractor(audio, cfg)
        feats.append(feat)
    return utt_ids, feats
