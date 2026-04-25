from __future__ import annotations

import hashlib
import random
import wave
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as torch_f
import torchaudio
from torch.utils.data import Dataset

from config import (
    COMMAND_LABELS,
    COMMAND_LABEL_TO_INDEX,
    HOP_LENGTH,
    LABELS,
    LABEL_TO_INDEX,
    N_FFT,
    N_MELS,
    NUM_SAMPLES,
    SAMPLE_RATE,
    SPEECH_LABELS,
    SPEECH_LABEL_TO_INDEX,
    normalize_label,
)


@dataclass(frozen=True)
class AudioRecord:
    """A discovered audio clip plus its normalized task label."""

    path: Path
    label: str
    source_label: str
    relpath: str
    is_silence: bool = False


def read_split_list(path: Path) -> set[str]:
    """Read Speech Commands split files, returning relative WAV paths."""
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def background_noise_paths(data_dir: str | Path) -> list[Path]:
    """Return background noise WAV files shipped with the dataset."""
    data_dir = Path(data_dir)
    noise_dir = data_dir / "audio" / "_background_noise_"
    if not noise_dir.exists():
        return []
    return sorted(noise_dir.glob("*.wav"))


def stable_seed(*parts: object) -> int:
    """Create a process-stable integer seed from arbitrary values."""
    text = "|".join(str(part) for part in parts)
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little") % (2**31)


def discover_records(
    data_dir: str | Path,
    silence_ratio: float = 0.1,
) -> dict[str, list[AudioRecord]]:
    """Discover train/validation/test records and append synthetic silence records."""
    data_dir = Path(data_dir)
    audio_dir = data_dir / "audio"
    if not audio_dir.exists():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")

    validation = read_split_list(data_dir / "validation_list.txt")
    testing = read_split_list(data_dir / "testing_list.txt")

    splits: dict[str, list[AudioRecord]] = {"train": [], "validation": [], "test": []}

    for wav_path in sorted(audio_dir.glob("*/*.wav")):
        source_label = wav_path.parent.name
        if source_label == "_background_noise_":
            continue

        relpath = wav_path.relative_to(audio_dir).as_posix()
        if relpath in testing:
            split = "test"
        elif relpath in validation:
            split = "validation"
        else:
            split = "train"

        splits[split].append(
            AudioRecord(
                path=wav_path,
                label=normalize_label(source_label),
                source_label=source_label,
                relpath=relpath,
            )
        )

    noise_paths = background_noise_paths(data_dir)
    if noise_paths and silence_ratio > 0:
        for split, records in splits.items():
            if not records:
                continue
            silence_count = max(1, int(len(records) * silence_ratio))
            for index in range(silence_count):
                noise_path = noise_paths[index % len(noise_paths)]
                splits[split].append(
                    AudioRecord(
                        path=noise_path,
                        label="silence",
                        source_label="_background_noise_",
                        relpath=f"silence/{split}_{index:05d}.wav",
                        is_silence=True,
                    )
                )

    return splits


TARGET_LABELS = {
    "multiclass": LABELS,
    "speech": SPEECH_LABELS,
    "command": COMMAND_LABELS,
}

TARGET_INDEX = {
    "multiclass": LABEL_TO_INDEX,
    "speech": SPEECH_LABEL_TO_INDEX,
    "command": COMMAND_LABEL_TO_INDEX,
}


def record_target_label(record: AudioRecord, target: str = "multiclass") -> str:
    """Return the label seen by a specific training strategy."""
    if target == "multiclass":
        return record.label
    if target == "speech":
        return "silence" if record.label == "silence" else "speech"
    if target == "command":
        if record.label == "silence":
            raise ValueError("Silence records are not valid command targets")
        return record.label
    raise ValueError(f"Unknown target mode '{target}'")


def label_counts(records: Iterable[AudioRecord], target: str = "multiclass") -> dict[str, int]:
    labels = TARGET_LABELS[target]
    counts = {label: 0 for label in labels}
    for record in records:
        counts[record_target_label(record, target)] += 1
    return counts


def limit_records(
    records: list[AudioRecord],
    max_items: int | None,
    seed: int,
    target: str = "multiclass",
) -> list[AudioRecord]:
    """Take a deterministic class-balanced subset for smoke tests."""
    if max_items is None or len(records) <= max_items:
        return records

    rng = random.Random(seed)
    groups: dict[str, list[AudioRecord]] = defaultdict(list)
    for record in records:
        groups[record_target_label(record, target)].append(record)
    for group in groups.values():
        rng.shuffle(group)

    labels = [label for label in TARGET_LABELS[target] if groups[label]]
    base = max(1, max_items // max(len(labels), 1))
    selected: list[AudioRecord] = []
    leftovers: list[AudioRecord] = []

    for label in labels:
        group = groups[label]
        take = min(base, len(group), max_items - len(selected))
        selected.extend(group[:take])
        leftovers.extend(group[take:])
        if len(selected) == max_items:
            break

    if len(selected) < max_items:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_items - len(selected)])

    rng.shuffle(selected)
    return selected


def load_wav(path: Path) -> tuple[torch.Tensor, int]:
    """Load a PCM WAV into a mono float tensor without requiring torchcodec."""
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frames = source.readframes(source.getnframes())

    if sample_width != 2:
        raise ValueError(f"{path} uses {sample_width * 8}-bit PCM; expected 16-bit PCM")

    audio = torch.frombuffer(bytearray(frames), dtype=torch.int16).clone().float() / 32768.0
    if channels > 1:
        audio = audio.view(-1, channels).mean(dim=1)
    return audio.unsqueeze(0), sample_rate


class SpeechCommandsDataset(Dataset):
    """Speech Commands dataset with deterministic on-the-fly augmentation."""

    def __init__(
        self,
        data_dir: str | Path = "data/train",
        split: str = "train",
        augment: bool = False,
        spec_augment: bool = False,
        silence_ratio: float = 0.1,
        silence_volume: float = 0.2,
        seed: int = 1337,
        max_items: int | None = None,
        target: str = "multiclass",
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split '{split}'")
        if target not in TARGET_LABELS:
            raise ValueError(f"Unknown target mode '{target}'")

        self.data_dir = Path(data_dir)
        self.split = split
        self.target = target
        self.seed = seed
        self.epoch = 0
        self.loader_seed = stable_seed(seed, split, target, "loader")
        self.sampler_seed = stable_seed(seed, split, target, "sampler")
        self.augment = augment
        self.spec_augment = spec_augment
        self.silence_volume = silence_volume
        self.noise_paths = background_noise_paths(self.data_dir)
        records = discover_records(self.data_dir, silence_ratio=silence_ratio)[split]
        if target == "command":
            records = [record for record in records if record.label != "silence"]
        self.records = limit_records(records, max_items, seed, target)

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            f_min=20,
            f_max=SAMPLE_RATE // 2,
            center=False,
            power=2.0,
        )

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def target_label(self, record: AudioRecord) -> str:
        return record_target_label(record, self.target)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        rng = random.Random(stable_seed(self.seed, self.split, self.target, self.epoch, index))
        waveform = self._load_record(record, rng)

        if self.augment and not record.is_silence:
            waveform = self._time_shift(waveform, rng)
            waveform = self._speed_perturb(waveform, rng)
            waveform = self._add_background_noise(waveform, rng)

        spec = self.mel(waveform)
        spec = torch.log(spec + 1e-6)
        spec = (spec - spec.mean()) / (spec.std() + 1e-5)

        if self.augment and self.spec_augment:
            spec = self._spec_augment(spec, rng)

        target = torch.tensor(TARGET_INDEX[self.target][self.target_label(record)], dtype=torch.long)
        return spec, target

    def _load_record(self, record: AudioRecord, rng: random.Random) -> torch.Tensor:
        if record.is_silence:
            waveform = self._noise_window(record.path, rng)
            return (waveform * self.silence_volume).clamp(-1.0, 1.0)

        waveform, sample_rate = load_wav(record.path)
        if sample_rate != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)
        return self._fit_length(waveform)

    def _fit_length(self, waveform: torch.Tensor) -> torch.Tensor:
        length = waveform.size(-1)
        if length < NUM_SAMPLES:
            return torch_f.pad(waveform, (0, NUM_SAMPLES - length))
        if length > NUM_SAMPLES:
            return waveform[..., :NUM_SAMPLES]
        return waveform

    def _noise_window(self, noise_path: Path, rng: random.Random) -> torch.Tensor:
        waveform, sample_rate = load_wav(noise_path)
        if sample_rate != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)

        if waveform.size(-1) <= NUM_SAMPLES:
            return self._fit_length(waveform)

        max_start = waveform.size(-1) - NUM_SAMPLES
        start = rng.randint(0, max_start)
        return waveform[..., start : start + NUM_SAMPLES]

    def _time_shift(self, waveform: torch.Tensor, rng: random.Random, max_ms: int = 100) -> torch.Tensor:
        max_shift = int(SAMPLE_RATE * max_ms / 1000)
        shift = rng.randint(-max_shift, max_shift)
        if shift == 0:
            return waveform

        shifted = torch.roll(waveform, shifts=shift, dims=-1)
        if shift > 0:
            shifted[..., :shift] = 0
        else:
            shifted[..., shift:] = 0
        return shifted

    def _speed_perturb(self, waveform: torch.Tensor, rng: random.Random) -> torch.Tensor:
        speed = rng.uniform(0.9, 1.1)
        new_length = max(1, int(waveform.size(-1) / speed))
        stretched = torch_f.interpolate(
            waveform.unsqueeze(0),
            size=new_length,
            mode="linear",
            align_corners=False,
        ).squeeze(0)
        return self._fit_length(stretched)

    def _add_background_noise(self, waveform: torch.Tensor, rng: random.Random) -> torch.Tensor:
        if not self.noise_paths:
            return waveform

        noise_path = rng.choice(self.noise_paths)
        noise = self._noise_window(noise_path, rng)
        signal_rms = waveform.pow(2).mean().sqrt().clamp_min(1e-6)
        noise_rms = noise.pow(2).mean().sqrt().clamp_min(1e-6)
        snr_db = rng.uniform(5.0, 40.0)
        noise_scale = signal_rms / (10 ** (snr_db / 20.0) * noise_rms)
        return (waveform + noise_scale * noise).clamp(-1.0, 1.0)

    def _spec_augment(self, spec: torch.Tensor, rng: random.Random) -> torch.Tensor:
        spec = spec.clone()
        _, freq_bins, time_steps = spec.shape
        for _ in range(2):
            freq_width = rng.randint(0, min(10, freq_bins))
            if freq_width:
                start = rng.randint(0, freq_bins - freq_width)
                spec[:, start : start + freq_width, :] = 0

            time_width = rng.randint(0, min(30, time_steps))
            if time_width:
                start = rng.randint(0, time_steps - time_width)
                spec[:, :, start : start + time_width] = 0
        return spec
