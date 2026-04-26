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


DEFAULT_LEARNING_RATES = (1e-3, 5e-4, 3e-4)
DEFAULT_BATCH_SIZES = (32, 64)
DEFAULT_WEIGHT_DECAYS = (0.0, 1e-4, 1e-3)
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_DROPOUTS = (None,)


@dataclass(frozen=True)
class PlannedRun:
    name: str
    model: str
    seed: int
    learning_rate: float
    batch_size: int
    weight_decay: float
    architecture: dict[str, object]
    output_dir: str
    command: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-stage calibrated hyperparameter experiments.")
    parser.add_argument("--data-dir", default="data/train")
    parser.add_argument("--output-root", default="runs/hyperparams")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--learning-rates", nargs="+", type=float, default=list(DEFAULT_LEARNING_RATES))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=list(DEFAULT_BATCH_SIZES))
    parser.add_argument("--weight-decays", nargs="+", type=float, default=list(DEFAULT_WEIGHT_DECAYS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dropouts", nargs="+", type=float, default=list(DEFAULT_DROPOUTS))
    parser.add_argument("--cnn-base-channels", nargs="+", type=int, default=[32])
    parser.add_argument("--cnn-blocks", nargs="+", type=int, default=[4])
    parser.add_argument("--cnn-rnn-channels", nargs="+", type=int, default=[64])
    parser.add_argument("--gru-hidden-sizes", nargs="+", type=int, default=[128])
    parser.add_argument("--gru-layers", nargs="+", type=int, default=[2])
    parser.add_argument("--conformer-frontend-channels", nargs="+", type=int, default=[48])
    parser.add_argument("--conformer-embed-dims", nargs="+", type=int, default=[128])
    parser.add_argument("--conformer-depths", nargs="+", type=int, default=[4])
    parser.add_argument("--conformer-heads", nargs="+", type=int, default=[4])
    parser.add_argument("--conformer-conv-kernels", nargs="+", type=int, default=[15])
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--silence-ratio", type=float, default=0.1)
    parser.add_argument("--silence-volume", type=float, default=1.0)
    parser.add_argument("--spec-augment", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--limit-train", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--limit-val", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--allow-nondeterministic", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Run even if metrics already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print and save the plan without executing it.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    if args.silence_ratio < 0:
        raise ValueError("--silence-ratio cannot be negative")
    if args.silence_volume < 0:
        raise ValueError("--silence-volume cannot be negative")
    if args.limit_train is not None and args.limit_train < 1:
        raise ValueError("--limit-train must be at least 1")
    if args.limit_val is not None and args.limit_val < 1:
        raise ValueError("--limit-val must be at least 1")
    if any(rate <= 0 for rate in args.learning_rates):
        raise ValueError("All --learning-rates values must be greater than 0")
    if any(size < 1 for size in args.batch_sizes):
        raise ValueError("All --batch-sizes values must be at least 1")
    if any(decay < 0 for decay in args.weight_decays):
        raise ValueError("All --weight-decays values must be non-negative")
    if any(dropout is not None and not 0 <= dropout < 1 for dropout in args.dropouts):
        raise ValueError("All --dropouts values must be in [0, 1)")
    if any(value < 1 for value in args.cnn_base_channels):
        raise ValueError("All --cnn-base-channels values must be at least 1")
    if any(value < 1 for value in args.cnn_blocks):
        raise ValueError("All --cnn-blocks values must be at least 1")
    if any(value < 1 for value in args.cnn_rnn_channels):
        raise ValueError("All --cnn-rnn-channels values must be at least 1")
    if any(value < 1 for value in args.gru_hidden_sizes):
        raise ValueError("All --gru-hidden-sizes values must be at least 1")
    if any(value < 1 for value in args.gru_layers):
        raise ValueError("All --gru-layers values must be at least 1")
    if any(value < 1 for value in args.conformer_frontend_channels):
        raise ValueError("All --conformer-frontend-channels values must be at least 1")
    if any(value < 1 for value in args.conformer_embed_dims):
        raise ValueError("All --conformer-embed-dims values must be at least 1")
    if any(value < 1 for value in args.conformer_depths):
        raise ValueError("All --conformer-depths values must be at least 1")
    if any(value < 1 for value in args.conformer_heads):
        raise ValueError("All --conformer-heads values must be at least 1")
    if any(value < 1 or value % 2 == 0 for value in args.conformer_conv_kernels):
        raise ValueError("All --conformer-conv-kernels values must be positive odd integers")
    for embed_dim in args.conformer_embed_dims:
        for heads in args.conformer_heads:
            if embed_dim % heads != 0:
                raise ValueError("Every conformer embed dim must be divisible by every requested head count")


def slug_number(value: float | int) -> str:
    """Make numeric values readable and safe for directory names."""
    text = f"{value:g}"
    return text.replace(".", "p").replace("-", "m").replace("+", "")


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


def architecture_configs(args: argparse.Namespace, model: str) -> list[tuple[str, dict[str, object]]]:
    configs: list[tuple[str, dict[str, object]]] = []
    for dropout in args.dropouts:
        dropout_name = "dropout_default" if dropout is None else f"dropout_{slug_number(dropout)}"
        dropout_arg = {} if dropout is None else {"dropout": dropout}

        if model == "cnn":
            for base_channels in args.cnn_base_channels:
                for blocks in args.cnn_blocks:
                    config = {
                        **dropout_arg,
                        "cnn_base_channels": base_channels,
                        "cnn_blocks": blocks,
                    }
                    name = f"{dropout_name}__ch_{base_channels}__blocks_{blocks}"
                    configs.append((name, config))
        elif model == "cnn-rnn":
            for channels in args.cnn_rnn_channels:
                for hidden in args.gru_hidden_sizes:
                    for layers in args.gru_layers:
                        config = {
                            **dropout_arg,
                            "cnn_rnn_channels": channels,
                            "gru_hidden": hidden,
                            "gru_layers": layers,
                        }
                        name = f"{dropout_name}__ch_{channels}__hidden_{hidden}__layers_{layers}"
                        configs.append((name, config))
        elif model == "conformer":
            for frontend_channels in args.conformer_frontend_channels:
                for embed_dim in args.conformer_embed_dims:
                    for depth in args.conformer_depths:
                        for heads in args.conformer_heads:
                            for conv_kernel in args.conformer_conv_kernels:
                                config = {
                                    **dropout_arg,
                                    "conformer_frontend_channels": frontend_channels,
                                    "conformer_embed_dim": embed_dim,
                                    "conformer_depth": depth,
                                    "conformer_heads": heads,
                                    "conformer_conv_kernel": conv_kernel,
                                }
                                name = (
                                    f"{dropout_name}__front_{frontend_channels}"
                                    f"__dim_{embed_dim}__depth_{depth}"
                                    f"__heads_{heads}__kernel_{conv_kernel}"
                                )
                                configs.append((name, config))
        else:
            raise ValueError(f"Unknown model '{model}'")
    return configs


def architecture_args(config: dict[str, object]) -> list[str]:
    command: list[str] = []
    for key, value in config.items():
        option = "--" + key.replace("_", "-")
        command += [option, str(value)]
    return command


def build_command(
    args: argparse.Namespace,
    model: str,
    seed: int,
    learning_rate: float,
    batch_size: int,
    weight_decay: float,
    architecture: dict[str, object],
    output_dir: Path,
) -> list[str]:
    return [
        sys.executable,
        "train.py",
        "--data-dir",
        args.data_dir,
        "--strategy",
        "unified",
        "--model",
        model,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(batch_size),
        "--lr",
        str(learning_rate),
        "--weight-decay",
        str(weight_decay),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--silence-ratio",
        str(args.silence_ratio),
        "--silence-volume",
        str(args.silence_volume),
        "--calibrate-confidence",
        "--output-dir",
        str(output_dir),
        *architecture_args(architecture),
        *optional_args(args),
    ]


def build_plan(args: argparse.Namespace) -> list[PlannedRun]:
    output_root = Path(args.output_root)
    plan: list[PlannedRun] = []
    for model in args.models:
        for architecture_name, architecture in architecture_configs(args, model):
            for learning_rate in args.learning_rates:
                for batch_size in args.batch_sizes:
                    for weight_decay in args.weight_decays:
                        config_name = (
                            f"{architecture_name}"
                            f"__lr_{slug_number(learning_rate)}"
                            f"__bs_{batch_size}"
                            f"__wd_{slug_number(weight_decay)}"
                        )
                        for seed in args.seeds:
                            output_dir = output_root / model / config_name / f"seed{seed}"
                            command = build_command(
                                args,
                                model,
                                seed,
                                learning_rate,
                                batch_size,
                                weight_decay,
                                architecture,
                                output_dir,
                            )
                            plan.append(
                                PlannedRun(
                                    name=f"{model}/{config_name}/seed{seed}",
                                    model=model,
                                    seed=seed,
                                    learning_rate=learning_rate,
                                    batch_size=batch_size,
                                    weight_decay=weight_decay,
                                    architecture=architecture,
                                    output_dir=str(output_dir),
                                    command=command,
                                )
                            )
    return plan


def is_complete(run: PlannedRun) -> bool:
    return (Path(run.output_dir) / "metrics.json").exists()


def write_plan(args: argparse.Namespace, plan: list[PlannedRun]) -> None:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "args": vars(args),
        "runs": [asdict(run) for run in plan],
    }
    (output_root / "hyperparam_plan.json").write_text(json.dumps(payload, indent=2))


def main() -> None:
    args = parse_args()
    validate_args(args)
    plan = build_plan(args)
    write_plan(args, plan)
    print(
        f"Planned {len(plan)} runs. Plan written to {Path(args.output_root) / 'hyperparam_plan.json'}",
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
