from __future__ import annotations

import argparse
import random
import wave
from pathlib import Path

from config import NUM_SAMPLES, SAMPLE_RATE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create 1 second silence examples from background noise.")
    parser.add_argument("--data-dir", default="data/train", help="Speech Commands data directory.")
    parser.add_argument("--output-dir", default="data/generated/silence", help="Where generated WAV files go.")
    parser.add_argument("--count", type=int, default=1000, help="Number of clips to create.")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def read_wave(path: Path) -> tuple[bytes, int, int, int]:
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path} uses {sample_rate} Hz, expected {SAMPLE_RATE} Hz")
    if channels != 1:
        raise ValueError(f"{path} has {channels} channels, expected mono")
    return frames, channels, sample_width, sample_rate


def write_wave(path: Path, frames: bytes, channels: int, sample_width: int, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(sample_width)
        target.setframerate(sample_rate)
        target.writeframes(frames)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    noise_dir = Path(args.data_dir) / "audio" / "_background_noise_"
    noise_files = sorted(noise_dir.glob("*.wav"))
    if not noise_files:
        raise SystemExit(f"No background noise WAV files found in {noise_dir}")

    waves = [(path, *read_wave(path)) for path in noise_files]
    output_dir = Path(args.output_dir)

    for index in range(args.count):
        source_path, frames, channels, sample_width, sample_rate = waves[index % len(waves)]
        frame_width = channels * sample_width
        total_frames = len(frames) // frame_width
        if total_frames < NUM_SAMPLES:
            clip = frames.ljust(NUM_SAMPLES * frame_width, b"\0")
        else:
            start = rng.randint(0, total_frames - NUM_SAMPLES)
            start_byte = start * frame_width
            end_byte = start_byte + NUM_SAMPLES * frame_width
            clip = frames[start_byte:end_byte]
        write_wave(output_dir / f"silence_{index:05d}_{source_path.stem}.wav", clip, channels, sample_width, sample_rate)

    print(f"Wrote {args.count} silence clips to {output_dir}")


if __name__ == "__main__":
    main()
