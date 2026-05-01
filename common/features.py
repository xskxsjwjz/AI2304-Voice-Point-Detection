from dataclasses import dataclass
from typing import Callable, Dict, List

import librosa
import numpy as np

from common.config import AudioConfig


@dataclass
class FeatureExtractor:
    name: str
    fn: Callable[[np.ndarray, AudioConfig], np.ndarray]


def task1_features(audio: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Return frame-level features: [log-energy, zcr, spectral-entropy]."""
    eps = 1e-8

    frames = librosa.util.frame(audio, frame_length=cfg.win_length, hop_length=cfg.hop_length).T
    if frames.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    energy = np.sum(frames**2, axis=1)
    log_energy = np.log(energy + eps)

    zcr = librosa.feature.zero_crossing_rate(
        y=audio,
        frame_length=cfg.win_length,
        hop_length=cfg.hop_length,
        center=True,
    ).squeeze(0)

    stft = np.abs(
        librosa.stft(
            audio,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            center=True,
        )
    )
    ps = stft**2
    ps_norm = ps / (np.sum(ps, axis=0, keepdims=True) + eps)
    spec_entropy = -np.sum(ps_norm * np.log(ps_norm + eps), axis=0)

    frames_n = min(len(log_energy), len(zcr), len(spec_entropy))
    feats = np.stack(
        [log_energy[:frames_n], zcr[:frames_n], spec_entropy[:frames_n]],
        axis=1,
    )
    return feats.astype(np.float32)


def mfcc_features(
    audio: np.ndarray,
    cfg: AudioConfig,
    n_mfcc: int = 13,
    with_delta: bool = True,
    with_delta2: bool = True,
) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=cfg.sample_rate,
        n_mfcc=n_mfcc,
        n_fft=cfg.n_fft,
        win_length=cfg.win_length,
        hop_length=cfg.hop_length,
    )
    feats = [mfcc]
    if with_delta:
        feats.append(librosa.feature.delta(mfcc))
    if with_delta2:
        feats.append(librosa.feature.delta(mfcc, order=2))
    out = np.concatenate(feats, axis=0).T
    return out.astype(np.float32)


def fbank_features(audio: np.ndarray, cfg: AudioConfig, n_mels: int = 40) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        win_length=cfg.win_length,
        hop_length=cfg.hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.T.astype(np.float32)


def apply_cmvn(x: np.ndarray, mean: np.ndarray = None, std: np.ndarray = None):
    if mean is None:
        mean = x.mean(axis=0)
    if std is None:
        std = x.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def stack_context(feat: np.ndarray, left: int = 2, right: int = 2) -> np.ndarray:
    if feat.shape[0] == 0:
        return feat
    padded = np.pad(feat, ((left, right), (0, 0)), mode="edge")
    blocks = []
    for i in range(left + right + 1):
        blocks.append(padded[i : i + feat.shape[0]])
    return np.concatenate(blocks, axis=1).astype(np.float32)
