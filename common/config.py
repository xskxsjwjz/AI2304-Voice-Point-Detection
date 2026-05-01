from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    frame_size: float = 0.032
    frame_shift: float = 0.008

    @property
    def win_length(self) -> int:
        return int(round(self.sample_rate * self.frame_size))

    @property
    def hop_length(self) -> int:
        return int(round(self.sample_rate * self.frame_shift))

    @property
    def n_fft(self) -> int:
        # n_fft >= win_length keeps STFT frames aligned with center timestamps.
        return max(512, 1 << (self.win_length - 1).bit_length())


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def wav_root(self) -> Path:
        return self.root / "dataset" / "wavs"

    @property
    def label_root(self) -> Path:
        return self.root / "dataset" / "labels"

    def wav_split_dir(self, split: str) -> Path:
        return self.wav_root / split

    def label_file(self, split: str) -> Path:
        return self.label_root / f"{split}_label.txt"
