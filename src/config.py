"""Shared dataset, feature, and label constants."""

from __future__ import annotations

SAMPLE_RATE = 16_000
CLIP_SECONDS = 1
NUM_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

N_MELS = 80
N_FFT = 400
HOP_LENGTH = 160

KNOWN_COMMANDS = (
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
)

SPECIAL_LABELS = ("unknown", "silence")
LABELS = KNOWN_COMMANDS + SPECIAL_LABELS
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}

COMMAND_LABELS = KNOWN_COMMANDS + ("unknown",)
COMMAND_LABEL_TO_INDEX = {label: index for index, label in enumerate(COMMAND_LABELS)}

SPEECH_LABELS = ("silence", "speech")
SPEECH_LABEL_TO_INDEX = {label: index for index, label in enumerate(SPEECH_LABELS)}


def normalize_label(folder_name: str) -> str:
    """Map out-of-vocabulary command folders into the shared unknown class."""
    return folder_name if folder_name in KNOWN_COMMANDS else "unknown"
