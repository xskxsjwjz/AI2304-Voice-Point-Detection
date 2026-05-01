from typing import Iterable, Tuple

import numpy as np


def _remove_short_positive(binary: np.ndarray, min_len: int) -> np.ndarray:
    if min_len <= 1:
        return binary
    out = binary.copy()
    start = None
    for i, v in enumerate(np.r_[out, 0]):
        if v == 1 and start is None:
            start = i
        if v == 0 and start is not None:
            if i - start < min_len:
                out[start:i] = 0
            start = None
    return out


def _fill_short_gaps(binary: np.ndarray, max_gap: int) -> np.ndarray:
    if max_gap <= 0:
        return binary
    out = binary.copy()
    start = None
    for i, v in enumerate(np.r_[1 - out, 0]):
        if v == 1 and start is None:
            start = i
        if v == 0 and start is not None:
            if i - start <= max_gap and start > 0 and i < len(out):
                out[start:i] = 1
            start = None
    return out


def median_smooth(binary: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    if kernel_size <= 1:
        return binary
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    padded = np.pad(binary, (pad, pad), mode="edge")
    out = np.zeros_like(binary)
    for i in range(binary.shape[0]):
        window = padded[i : i + kernel_size]
        out[i] = int(np.median(window) >= 0.5)
    return out


def postprocess_prob(
    prob: np.ndarray,
    threshold: float = 0.5,
    median_kernel: int = 5,
    min_speech_frames: int = 3,
    max_silence_gap_frames: int = 3,
) -> np.ndarray:
    binary = (prob > threshold).astype(np.int64)
    binary = median_smooth(binary, median_kernel)
    binary = _fill_short_gaps(binary, max_silence_gap_frames)
    binary = _remove_short_positive(binary, min_speech_frames)
    return binary
