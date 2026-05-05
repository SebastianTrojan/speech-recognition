from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from models import MODEL_NAMES


SEEDS = (0, 1, 2)
DETECTOR_EPOCHS = 10
DETECTOR_SILENCE_RATIO = 0.5


@dataclass(frozen=True)
class PlannedRun:
    name: str
    seed: int
    output_dir: str
    command: list[str]
    checkpoint: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all keyword spotting experiments.")
    parser.add_argument("--data-dir", default="data/train")
    parser.add_argument("--output-root", default="runs/experiments")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--detector-model", choices=MODEL_NAMES, default="cnn")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--speech-threshold", type=float, default=0.5)
    parser.add_argument("--silence-ratio", type=float, default=0.1)
    parser.add_argument("--silence-volume", type=float, default=1.0)
    parser.add_argument("--spec-augment", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--limit-train", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--limit-val", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument(
        "--no-filter-command-train",
        action="store_true",
        help="Do not filter two-stage command training clips with the trained detector.",
    )
    parser.add_argument(
        "--allow-nondeterministic",
        action="store_true",
        help="Pass through to train.py for faster nondeterministic kernels.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Run even if metrics/checkpoints already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print and save the plan without executing it.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Validate grid settings before writing the experiment plan."""
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    if not 0 <= args.speech_threshold <= 1:
        raise ValueError("--speech-threshold must be between 0 and 1")
    if args.silence_ratio < 0:
        raise ValueError("--silence-ratio cannot be negative")
    if args.silence_volume < 0:
        raise ValueError("--silence-volume cannot be negative")
    if args.limit_train is not None and args.limit_train < 1:
        raise ValueError("--limit-train must be at least 1")
    if args.limit_val is not None and args.limit_val < 1:
        raise ValueError("--limit-val must be at least 1")


def optional_args(args: argparse.Namespace) -> list[str]:
    command: list[str] = []
    if args.spec_augment:
        command.append("--spec-augment")
    if args.no_augment:
        command.append("--no-augment")
    if args.allow_nondeterministic:
        command.append("--allow-nondeterministic")
    if args.limit_train is not None:
        command += ["--limit-train", str(args.limit_train)]
    if args.limit_val is not None:
        command += ["--limit-val", str(args.limit_val)]
    return command


def base_train_command(
    args: argparse.Namespace,
    seed: int,
    output_dir: Path,
    silence_ratio: float | None = None,
) -> list[str]:
    ratio = args.silence_ratio if silence_ratio is None else silence_ratio
    return [
        sys.executable,
        "train.py",
        "--data-dir",
        args.data_dir,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--speech-threshold",
        str(args.speech_threshold),
        "--silence-ratio",
        str(ratio),
        "--silence-volume",
        str(args.silence_volume),
        "--output-dir",
        str(output_dir),
        *optional_args(args),
    ]


def detector_run(args: argparse.Namespace, seed: int, output_root: Path) -> PlannedRun:
    output_dir = output_root / "detectors" / f"{args.detector_model}_seed{seed}"
    command = [
        *base_train_command(args, seed, output_dir, silence_ratio=DETECTOR_SILENCE_RATIO),
        "--strategy",
        "detector-only",
        "--detector-model",
        args.detector_model,
        "--detector-epochs",
        str(DETECTOR_EPOCHS),
    ]
    return PlannedRun(
        name=f"detector/{args.detector_model}/seed{seed}",
        seed=seed,
        output_dir=str(output_dir),
        command=command,
        checkpoint=str(output_dir / "detector_best.pt"),
    )


def experiment_runs(args: argparse.Namespace, seed: int, output_root: Path, detector_checkpoint: str) -> list[PlannedRun]:
    runs: list[PlannedRun] = []
    for model in args.models:
        configs = [
            ("one-stage", ["--strategy", "unified", "--model", model]),
            ("one-stage-temperature", ["--strategy", "unified", "--model", model, "--calibrate-confidence"]),
            (
                "two-stage",
                [
                    "--strategy",
                    "two-stage",
                    "--detector-checkpoint",
                    detector_checkpoint,
                    "--model",
                    model,
                ],
            ),
            (
                "two-stage-temperature",
                [
                    "--strategy",
                    "two-stage",
                    "--detector-checkpoint",
                    detector_checkpoint,
                    "--model",
                    model,
                    "--calibrate-confidence",
                ],
            ),
        ]

        for config_name, config_args in configs:
            output_dir = output_root / config_name / model / f"seed{seed}"
            command = [*base_train_command(args, seed, output_dir), *config_args]
            if config_name.startswith("two-stage") and not args.no_filter_command_train:
                command.append("--filter-command-train-with-detector")
            runs.append(
                PlannedRun(
                    name=f"{config_name}/{model}/seed{seed}",
                    seed=seed,
                    output_dir=str(output_dir),
                    command=command,
                )
            )
    return runs


def build_plan(args: argparse.Namespace) -> list[PlannedRun]:
    output_root = Path(args.output_root)
    plan: list[PlannedRun] = []
    detector_runs = [detector_run(args, seed, output_root) for seed in args.seeds]
    plan.extend(detector_runs)
    for run in detector_runs:
        if run.checkpoint is None:
            raise RuntimeError("Detector run has no checkpoint path")
        plan.extend(experiment_runs(args, run.seed, output_root, run.checkpoint))
    return plan


def is_complete(run: PlannedRun) -> bool:
    output_dir = Path(run.output_dir)
    if run.checkpoint is not None:
        return Path(run.checkpoint).exists() and (output_dir / "metrics.json").exists()
    return (output_dir / "metrics.json").exists()


def write_plan(args: argparse.Namespace, plan: list[PlannedRun]) -> None:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "args": vars(args),
        "runs": [asdict(run) for run in plan],
    }
    (output_root / "experiment_plan.json").write_text(json.dumps(payload, indent=2))


def main() -> None:
    args = parse_args()
    validate_args(args)
    plan = build_plan(args)
    write_plan(args, plan)
    print(
        f"Planned {len(plan)} runs. Plan written to {Path(args.output_root) / 'experiment_plan.json'}",
        flush=True,
    )

    for index, run in enumerate(plan, start=1):
        if is_complete(run) and not args.overwrite:
            print(f"[{index}/{len(plan)}] skip complete: {run.name}", flush=True)
            continue

        print(f"[{index}/{len(plan)}] run: {run.name}", flush=True)
        print(shlex.join(run.command), flush=True)
        if args.dry_run:
            continue
        subprocess.run(run.command, check=True)


if __name__ == "__main__":
    main()
