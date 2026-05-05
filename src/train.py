from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from calibration import (
    apply_unknown_threshold,
    collect_logits,
    fit_temperature,
    run_confidence_eval,
    tune_unknown_threshold,
)
from config import COMMAND_LABELS, COMMAND_LABEL_TO_INDEX, LABELS, LABEL_TO_INDEX, SPEECH_LABELS
from data import SpeechCommandsDataset, label_counts
from metrics import confusion_matrix, format_class_report, summarize_confusion, write_confusion_csv
from models import MODEL_NAMES, build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple keyword spotting model.")
    parser.add_argument("--data-dir", default="data/train")
    parser.add_argument("--output-dir", default="runs/simple-kws")
    parser.add_argument("--strategy", choices=["unified", "detector-only", "two-stage"], default="unified")
    parser.add_argument("--model", choices=MODEL_NAMES, default="cnn")
    parser.add_argument("--detector-model", choices=MODEL_NAMES, default="cnn")
    parser.add_argument("--detector-checkpoint", default=None, help="Reuse a trained detector checkpoint.")
    parser.add_argument(
        "--filter-command-train-with-detector",
        action="store_true",
        help="Train the command model only on command clips that the detector predicts as speech.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--detector-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=None, help="Override the selected model's default dropout.")
    parser.add_argument("--cnn-base-channels", type=int, default=32)
    parser.add_argument("--cnn-blocks", type=int, default=4)
    parser.add_argument("--cnn-rnn-channels", type=int, default=64)
    parser.add_argument("--gru-hidden", type=int, default=128)
    parser.add_argument("--gru-layers", type=int, default=2)
    parser.add_argument("--conformer-frontend-channels", type=int, default=48)
    parser.add_argument("--conformer-embed-dim", type=int, default=128)
    parser.add_argument("--conformer-depth", type=int, default=4)
    parser.add_argument("--conformer-heads", type=int, default=4)
    parser.add_argument("--conformer-conv-kernel", type=int, default=15)
    parser.add_argument("--silence-ratio", type=float, default=0.1)
    parser.add_argument("--silence-volume", type=float, default=1.0)
    parser.add_argument("--speech-threshold", type=float, default=0.5)
    parser.add_argument(
        "--calibrate-confidence",
        "--calibrate-command-confidence",
        dest="calibrate_confidence",
        action="store_true",
        help="Fit temperature and tune the unknown threshold on validation data.",
    )
    parser.add_argument("--temperature", "--command-temperature", dest="command_temperature", type=float, default=1.0)
    parser.add_argument(
        "--unknown-threshold",
        type=float,
        default=None,
        help="If confidence is below this value, predict unknown. Default disables thresholding.",
    )
    parser.add_argument("--spec-augment", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--allow-nondeterministic",
        action="store_true",
        help="Allow faster nondeterministic CUDA kernels. By default runs are seeded and deterministic.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--limit-train", type=int, default=None, help="Small smoke-test limit.")
    parser.add_argument("--limit-val", type=int, default=None, help="Small smoke-test limit.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Fail early for settings that would otherwise crash mid-training."""
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.detector_epochs is not None and args.detector_epochs < 1:
        raise ValueError("--detector-epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    if args.lr <= 0:
        raise ValueError("--lr must be greater than 0")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay cannot be negative")
    if args.dropout is not None and not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be in [0, 1)")
    if args.cnn_base_channels < 1:
        raise ValueError("--cnn-base-channels must be at least 1")
    if args.cnn_blocks < 1:
        raise ValueError("--cnn-blocks must be at least 1")
    if args.cnn_rnn_channels < 1:
        raise ValueError("--cnn-rnn-channels must be at least 1")
    if args.gru_hidden < 1:
        raise ValueError("--gru-hidden must be at least 1")
    if args.gru_layers < 1:
        raise ValueError("--gru-layers must be at least 1")
    if args.conformer_frontend_channels < 1:
        raise ValueError("--conformer-frontend-channels must be at least 1")
    if args.conformer_embed_dim < 1:
        raise ValueError("--conformer-embed-dim must be at least 1")
    if args.conformer_depth < 1:
        raise ValueError("--conformer-depth must be at least 1")
    if args.conformer_heads < 1:
        raise ValueError("--conformer-heads must be at least 1")
    if args.conformer_embed_dim % args.conformer_heads != 0:
        raise ValueError("--conformer-embed-dim must be divisible by --conformer-heads")
    if args.conformer_conv_kernel < 1 or args.conformer_conv_kernel % 2 == 0:
        raise ValueError("--conformer-conv-kernel must be a positive odd integer")
    if args.silence_ratio < 0:
        raise ValueError("--silence-ratio cannot be negative")
    if args.silence_volume < 0:
        raise ValueError("--silence-volume cannot be negative")
    if not 0 <= args.speech_threshold <= 1:
        raise ValueError("--speech-threshold must be between 0 and 1")
    if args.limit_train is not None and args.limit_train < 1:
        raise ValueError("--limit-train must be at least 1")
    if args.limit_val is not None and args.limit_val < 1:
        raise ValueError("--limit-val must be at least 1")
    if args.detector_checkpoint is not None and not Path(args.detector_checkpoint).exists():
        raise ValueError(f"--detector-checkpoint does not exist: {args.detector_checkpoint}")


def set_deterministic_backends() -> None:
    """Configure PyTorch for reproducible runs when the installed backend supports it."""
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False

    cuda_backend = getattr(torch.backends, "cuda", None)
    if cuda_backend is not None:
        if hasattr(cuda_backend, "matmul"):
            cuda_backend.matmul.allow_tf32 = False
        if hasattr(cuda_backend, "enable_flash_sdp"):
            cuda_backend.enable_flash_sdp(False)
        if hasattr(cuda_backend, "enable_mem_efficient_sdp"):
            cuda_backend.enable_mem_efficient_sdp(False)
        if hasattr(cuda_backend, "enable_math_sdp"):
            cuda_backend.enable_math_sdp(True)

    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        set_deterministic_backends()


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    try:
        import numpy as np

        np.random.seed(worker_seed)
    except ImportError:
        pass


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


MODEL_CONFIG_KEYS = (
    "dropout",
    "cnn_base_channels",
    "cnn_blocks",
    "cnn_rnn_channels",
    "gru_hidden",
    "gru_layers",
    "conformer_frontend_channels",
    "conformer_embed_dim",
    "conformer_depth",
    "conformer_heads",
    "conformer_conv_kernel",
)


def model_config_from_mapping(values: dict[str, object]) -> dict[str, object]:
    """Extract model architecture settings from argparse/checkpoint metadata."""
    return {key: values[key] for key in MODEL_CONFIG_KEYS if key in values}


def model_config_from_args(args: argparse.Namespace) -> dict[str, object]:
    return model_config_from_mapping(vars(args))


def class_weights(counts: dict[str, int], labels: tuple[str, ...], device: torch.device) -> torch.Tensor:
    total = sum(counts.values())
    if total == 0:
        raise ValueError("Cannot compute class weights for an empty dataset")
    classes = len(labels)
    weights = [(total / classes) / max(counts[label], 1) for label in labels]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_loader(
    dataset: SpeechCommandsDataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool = False,
    balanced: bool = False,
) -> DataLoader:
    if len(dataset) == 0:
        raise ValueError(f"Cannot build a loader for an empty {dataset.split}/{dataset.target} dataset")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(dataset.loader_seed)

    if balanced:
        counts = label_counts(dataset.records, dataset.target)
        sample_weights = [1.0 / max(counts[dataset.target_label(record)], 1) for record in dataset.records]
        sampler_generator = torch.Generator()
        sampler_generator.manual_seed(dataset.sampler_seed)
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=sampler_generator,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, object]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    seen = 0
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []

    for specs, labels in loader:
        specs = specs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            logits = model(specs)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.detach()) * batch_size
        seen += batch_size
        predictions.append(logits.argmax(dim=1).detach().cpu())
        targets.append(labels.detach().cpu())

    if not targets:
        raise ValueError("Cannot run an epoch over an empty loader")

    all_predictions = torch.cat(predictions)
    all_targets = torch.cat(targets)
    matrix = confusion_matrix(all_predictions, all_targets, num_classes)
    summary = summarize_confusion(matrix)
    summary["loss"] = total_loss / max(seen, 1)
    summary["confusion_matrix"] = matrix
    return summary


def printable_counts(counts: dict[str, int], labels: tuple[str, ...]) -> str:
    return ", ".join(f"{label}={counts[label]}" for label in labels)


def make_dataset(
    args: argparse.Namespace,
    split: str,
    target: str,
    augment: bool,
    max_items: int | None,
) -> SpeechCommandsDataset:
    return SpeechCommandsDataset(
        args.data_dir,
        split=split,
        augment=augment,
        spec_augment=args.spec_augment,
        silence_ratio=args.silence_ratio,
        silence_volume=args.silence_volume,
        seed=args.seed,
        max_items=max_items,
        target=target,
    )


def train_model(
    stage_name: str,
    model_name: str,
    labels: tuple[str, ...],
    train_set: SpeechCommandsDataset,
    val_set: SpeechCommandsDataset,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    epochs: int,
    checkpoint_name: str,
    history_name: str,
) -> tuple[nn.Module, nn.Module, dict[str, object], Path]:
    if len(train_set) == 0:
        raise ValueError(f"{stage_name} training set is empty")
    if len(val_set) == 0:
        raise ValueError(f"{stage_name} validation set is empty")

    pin_memory = device.type == "cuda"
    train_loader = make_loader(train_set, args.batch_size, args.num_workers, pin_memory, balanced=True)
    val_loader = make_loader(val_set, args.batch_size, args.num_workers, pin_memory)

    print(f"{stage_name} train: {len(train_set)} ({printable_counts(label_counts(train_set.records, train_set.target), labels)})")
    print(f"{stage_name} validation: {len(val_set)} ({printable_counts(label_counts(val_set.records, val_set.target), labels)})")

    model_config = model_config_from_args(args)
    model = build_model(model_name, num_classes=len(labels), **model_config).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(label_counts(train_set.records, train_set.target), labels, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict[str, float]] = []
    best_macro_f1 = -1.0
    best_path = output_dir / checkpoint_name

    for epoch in range(1, epochs + 1):
        train_set.set_epoch(epoch)
        train_stats = run_epoch(model, train_loader, criterion, device, len(labels), optimizer)
        val_stats = run_epoch(model, val_loader, criterion, device, len(labels))

        row = {
            "epoch": epoch,
            "train_loss": float(train_stats["loss"]),
            "train_accuracy": float(train_stats["accuracy"]),
            "train_macro_f1": float(train_stats["macro_f1"]),
            "val_loss": float(val_stats["loss"]),
            "val_accuracy": float(val_stats["accuracy"]),
            "val_macro_f1": float(val_stats["macro_f1"]),
        }
        history.append(row)
        print(
            "{stage} epoch {epoch:03d}: train loss {train_loss:.4f}, acc {train_accuracy:.4f}, "
            "macro-F1 {train_macro_f1:.4f} | val loss {val_loss:.4f}, acc {val_accuracy:.4f}, "
            "macro-F1 {val_macro_f1:.4f}".format(stage=stage_name, **row)
        )

        if row["val_macro_f1"] > best_macro_f1:
            best_macro_f1 = row["val_macro_f1"]
            torch.save(
                {
                    "stage": stage_name,
                    "model": model_name,
                    "model_config": model_config,
                    "model_state": model.state_dict(),
                    "labels": labels,
                    "target": train_set.target,
                    "args": vars(args),
                    "epoch": epoch,
                    "val": row,
                },
                best_path,
            )

        (output_dir / history_name).write_text(json.dumps(history, indent=2))

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    return model, criterion, checkpoint, best_path


def load_trained_model(
    checkpoint_path: str | Path,
    labels: tuple[str, ...],
    device: torch.device,
) -> tuple[nn.Module, dict[str, object], Path]:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_labels = tuple(checkpoint["labels"])
    if checkpoint_labels != labels:
        raise ValueError(f"{checkpoint_path} has labels {checkpoint_labels}, expected {labels}")

    model_config = checkpoint.get("model_config")
    if model_config is None:
        model_config = model_config_from_mapping(checkpoint.get("args", {}))
    model = build_model(checkpoint["model"], num_classes=len(labels), **model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint, checkpoint_path


def save_eval_outputs(
    output_dir: Path,
    summary: dict[str, object],
    labels: tuple[str, ...],
    prefix: str = "",
) -> dict[str, object]:
    summary = dict(summary)
    matrix = summary.pop("confusion_matrix")
    stem = f"{prefix}_" if prefix else ""
    write_confusion_csv(matrix, labels, output_dir / f"{stem}confusion_counts.csv")
    write_confusion_csv(matrix, labels, output_dir / f"{stem}confusion_row_normalized.csv", normalize_rows=True)
    report = format_class_report(summary, labels)
    (output_dir / f"{stem}classification_report.csv").write_text(report + "\n")
    return summary


def confidence_settings(
    stage_name: str,
    model: nn.Module,
    val_set: SpeechCommandsDataset,
    labels: tuple[str, ...],
    unknown_index: int,
    protected_indices: tuple[int, ...],
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    output_name: str,
) -> dict[str, object]:
    if args.command_temperature <= 0:
        raise ValueError("--temperature must be greater than 0")
    if args.unknown_threshold is not None and not 0 <= args.unknown_threshold <= 1:
        raise ValueError("--unknown-threshold must be between 0 and 1")

    temperature = args.command_temperature
    threshold = 0.0 if args.unknown_threshold is None else args.unknown_threshold
    settings: dict[str, object] = {
        "calibrated": False,
        "temperature": temperature,
        "unknown_threshold": threshold,
        "protected_labels": [labels[index] for index in protected_indices],
    }

    if args.calibrate_confidence:
        pin_memory = device.type == "cuda"
        val_loader = make_loader(val_set, args.batch_size, args.num_workers, pin_memory)
        logits, targets = collect_logits(model, val_loader, device)
        temperature = fit_temperature(logits, targets, args.command_temperature)

        if args.unknown_threshold is None:
            threshold, threshold_summary = tune_unknown_threshold(
                logits,
                targets,
                temperature,
                labels,
                unknown_index,
                protected_indices,
            )
        else:
            predictions = apply_unknown_threshold(logits, temperature, threshold, unknown_index, protected_indices)
            matrix = confusion_matrix(predictions.detach().cpu(), targets.detach().cpu(), len(labels))
            threshold_summary = summarize_confusion(matrix)

        settings = {
            "calibrated": True,
            "temperature": temperature,
            "unknown_threshold": threshold,
            "protected_labels": [labels[index] for index in protected_indices],
            "validation_accuracy": threshold_summary["accuracy"],
            "validation_macro_f1": threshold_summary["macro_f1"],
        }
        print(
            "{stage} confidence: temperature {temperature:.4f}, unknown threshold {threshold:.2f}, "
            "validation macro-F1 {macro_f1:.4f}".format(
                stage=stage_name,
                temperature=temperature,
                threshold=threshold,
                macro_f1=threshold_summary["macro_f1"],
            )
        )

    (output_dir / f"{output_name}.json").write_text(json.dumps(settings, indent=2))
    return settings


def command_confidence_settings(
    command_model: nn.Module,
    command_val: SpeechCommandsDataset,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> dict[str, object]:
    return confidence_settings(
        "command",
        command_model,
        command_val,
        COMMAND_LABELS,
        COMMAND_LABEL_TO_INDEX["unknown"],
        (),
        args,
        device,
        output_dir,
        "command_confidence",
    )


@torch.no_grad()
def filter_command_train_with_detector(
    dataset: SpeechCommandsDataset,
    detector: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    original_augment = dataset.augment
    original_spec_augment = dataset.spec_augment
    dataset.augment = False
    dataset.spec_augment = False

    pin_memory = device.type == "cuda"
    loader = make_loader(dataset, args.batch_size, args.num_workers, pin_memory)
    detector.eval()
    kept = []
    cursor = 0

    try:
        for specs, labels in loader:
            specs = specs.to(device, non_blocking=True)
            speech_probability = torch.softmax(detector(specs), dim=1)[:, 1]
            speech_mask = speech_probability >= args.speech_threshold
            batch_records = dataset.records[cursor : cursor + labels.size(0)]
            kept.extend(record for record, keep in zip(batch_records, speech_mask.cpu().tolist()) if keep)
            cursor += labels.size(0)
    finally:
        dataset.augment = original_augment
        dataset.spec_augment = original_spec_augment

    before = len(dataset.records)
    if not kept:
        raise RuntimeError("Detector rejected every command training clip; lower --speech-threshold or retrain detector.")
    dataset.records = kept
    selected_path = output_dir / "command_train_selected_by_detector.txt"
    selected_path.write_text("\n".join(record.relpath for record in kept) + "\n")
    print(f"command train filtered by detector: {before} -> {len(kept)} clips")


@torch.no_grad()
def run_two_stage_eval(
    detector: nn.Module,
    command_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    speech_threshold: float,
    command_temperature: float,
    unknown_threshold: float,
) -> dict[str, object]:
    detector.eval()
    command_model.eval()
    final_predictions: list[torch.Tensor] = []
    final_targets: list[torch.Tensor] = []
    detector_predictions: list[torch.Tensor] = []
    detector_targets: list[torch.Tensor] = []

    command_to_final = torch.tensor([LABEL_TO_INDEX[label] for label in COMMAND_LABELS], device=device)
    silence_index = LABEL_TO_INDEX["silence"]

    for specs, labels in loader:
        specs = specs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        detector_logits = detector(specs)
        speech_probability = torch.softmax(detector_logits, dim=1)[:, 1]
        speech_mask = speech_probability >= speech_threshold

        predictions = torch.full_like(labels, fill_value=silence_index)
        if speech_mask.any():
            command_logits = command_model(specs[speech_mask])
            command_predictions = apply_unknown_threshold(
                command_logits,
                command_temperature,
                unknown_threshold,
                COMMAND_LABEL_TO_INDEX["unknown"],
            )
            predictions[speech_mask] = command_to_final[command_predictions]

        true_speech = torch.where(labels == silence_index, 0, 1)
        predicted_speech = speech_mask.to(torch.long)
        detector_predictions.append(predicted_speech.detach().cpu())
        detector_targets.append(true_speech.detach().cpu())
        final_predictions.append(predictions.detach().cpu())
        final_targets.append(labels.detach().cpu())

    final_matrix = confusion_matrix(torch.cat(final_predictions), torch.cat(final_targets), len(LABELS))
    detector_matrix = confusion_matrix(torch.cat(detector_predictions), torch.cat(detector_targets), len(SPEECH_LABELS))
    final_summary = summarize_confusion(final_matrix)
    detector_summary = summarize_confusion(detector_matrix)
    final_summary["confusion_matrix"] = final_matrix
    final_summary["detector"] = detector_summary
    final_summary["detector_confusion_matrix"] = detector_matrix
    return final_summary


def run_unified(args: argparse.Namespace, device: torch.device, output_dir: Path) -> None:
    train_set = make_dataset(args, "train", "multiclass", not args.no_augment, args.limit_train)
    val_set = make_dataset(args, "validation", "multiclass", False, args.limit_val)
    test_set = make_dataset(args, "test", "multiclass", False, args.limit_val)

    model, criterion, checkpoint, best_path = train_model(
        "unified",
        args.model,
        LABELS,
        train_set,
        val_set,
        args,
        device,
        output_dir,
        args.epochs,
        "best.pt",
        "history.json",
    )

    pin_memory = device.type == "cuda"
    test_loader = make_loader(test_set, args.batch_size, args.num_workers, pin_memory)
    use_confidence = args.calibrate_confidence or args.unknown_threshold is not None or args.command_temperature != 1.0
    confidence: dict[str, object] | None = None

    if use_confidence:
        confidence = confidence_settings(
            "unified",
            model,
            val_set,
            LABELS,
            LABEL_TO_INDEX["unknown"],
            (LABEL_TO_INDEX["silence"],),
            args,
            device,
            output_dir,
            "confidence",
        )
        raw_test_stats = run_epoch(model, test_loader, criterion, device, len(LABELS))
        save_eval_outputs(output_dir, raw_test_stats, LABELS, prefix="raw")
        test_stats = run_confidence_eval(
            model,
            test_loader,
            device,
            LABELS,
            float(confidence["temperature"]),
            float(confidence["unknown_threshold"]),
            LABEL_TO_INDEX["unknown"],
            (LABEL_TO_INDEX["silence"],),
        )
    else:
        test_stats = run_epoch(model, test_loader, criterion, device, len(LABELS))

    test_stats = save_eval_outputs(output_dir, test_stats, LABELS)
    metrics = {
        "strategy": "unified",
        "seed": args.seed,
        "deterministic": not args.allow_nondeterministic,
        "confidence": confidence,
        "best_validation": checkpoint["val"],
        "test": test_stats,
        "labels": LABELS,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Best checkpoint: {best_path}")
    print(f"Test accuracy: {test_stats['accuracy']:.4f}")
    print(f"Test macro-F1: {test_stats['macro_f1']:.4f}")
    print(f"Wrote metrics and confusion matrices to {output_dir}")


def run_detector_only(args: argparse.Namespace, device: torch.device, output_dir: Path) -> None:
    train_set = make_dataset(args, "train", "speech", not args.no_augment, args.limit_train)
    val_set = make_dataset(args, "validation", "speech", False, args.limit_val)
    test_set = make_dataset(args, "test", "speech", False, args.limit_val)

    detector_epochs = args.detector_epochs or args.epochs
    detector, criterion, checkpoint, best_path = train_model(
        "detector",
        args.detector_model,
        SPEECH_LABELS,
        train_set,
        val_set,
        args,
        device,
        output_dir,
        detector_epochs,
        "detector_best.pt",
        "detector_history.json",
    )

    pin_memory = device.type == "cuda"
    test_loader = make_loader(test_set, args.batch_size, args.num_workers, pin_memory)
    test_stats = run_epoch(detector, test_loader, criterion, device, len(SPEECH_LABELS))
    test_stats = save_eval_outputs(output_dir, test_stats, SPEECH_LABELS, prefix="detector")
    metrics = {
        "strategy": "detector-only",
        "seed": args.seed,
        "deterministic": not args.allow_nondeterministic,
        "detector_checkpoint": str(best_path),
        "detector_best_validation": checkpoint["val"],
        "detector_test": test_stats,
        "detector_labels": SPEECH_LABELS,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Detector checkpoint: {best_path}")
    print(f"Detector test accuracy: {test_stats['accuracy']:.4f}")
    print(f"Detector test macro-F1: {test_stats['macro_f1']:.4f}")
    print(f"Reuse it with: --detector-checkpoint {best_path}")


def run_two_stage(args: argparse.Namespace, device: torch.device, output_dir: Path) -> None:
    detector_epochs = args.detector_epochs or args.epochs

    detector_train = make_dataset(args, "train", "speech", not args.no_augment, args.limit_train)
    detector_val = make_dataset(args, "validation", "speech", False, args.limit_val)
    detector_test = make_dataset(args, "test", "speech", False, args.limit_val)

    command_train = make_dataset(args, "train", "command", not args.no_augment, args.limit_train)
    command_val = make_dataset(args, "validation", "command", False, args.limit_val)
    command_test = make_dataset(args, "test", "command", False, args.limit_val)

    final_test = make_dataset(args, "test", "multiclass", False, args.limit_val)

    detector_criterion = nn.CrossEntropyLoss(
        weight=class_weights(label_counts(detector_train.records, detector_train.target), SPEECH_LABELS, device)
    )
    if args.detector_checkpoint:
        detector, detector_checkpoint, detector_path = load_trained_model(args.detector_checkpoint, SPEECH_LABELS, device)
        print(f"Loaded detector checkpoint: {detector_path}")
    else:
        detector, detector_criterion, detector_checkpoint, detector_path = train_model(
            "detector",
            args.detector_model,
            SPEECH_LABELS,
            detector_train,
            detector_val,
            args,
            device,
            output_dir,
            detector_epochs,
            "detector_best.pt",
            "detector_history.json",
        )

    if args.filter_command_train_with_detector:
        filter_command_train_with_detector(command_train, detector, device, args, output_dir)

    command_model, command_criterion, command_checkpoint, command_path = train_model(
        "command",
        args.model,
        COMMAND_LABELS,
        command_train,
        command_val,
        args,
        device,
        output_dir,
        args.epochs,
        "command_best.pt",
        "command_history.json",
    )

    pin_memory = device.type == "cuda"
    use_confidence = args.calibrate_confidence or args.unknown_threshold is not None or args.command_temperature != 1.0
    confidence = command_confidence_settings(command_model, command_val, args, device, output_dir) if use_confidence else None
    command_temperature = float(confidence["temperature"]) if confidence is not None else 1.0
    unknown_threshold = float(confidence["unknown_threshold"]) if confidence is not None else 0.0
    detector_loader = make_loader(detector_test, args.batch_size, args.num_workers, pin_memory)
    command_loader = make_loader(command_test, args.batch_size, args.num_workers, pin_memory)
    final_loader = make_loader(final_test, args.batch_size, args.num_workers, pin_memory)

    detector_stats = run_epoch(detector, detector_loader, detector_criterion, device, len(SPEECH_LABELS))
    detector_stats = save_eval_outputs(output_dir, detector_stats, SPEECH_LABELS, prefix="detector")

    command_stats = run_epoch(command_model, command_loader, command_criterion, device, len(COMMAND_LABELS))
    command_stats = save_eval_outputs(output_dir, command_stats, COMMAND_LABELS, prefix="command")
    command_confidence_stats = None
    if confidence is not None:
        command_confidence_stats = run_confidence_eval(
            command_model,
            command_loader,
            device,
            COMMAND_LABELS,
            command_temperature,
            unknown_threshold,
            COMMAND_LABEL_TO_INDEX["unknown"],
        )
        command_confidence_stats = save_eval_outputs(
            output_dir,
            command_confidence_stats,
            COMMAND_LABELS,
            prefix="command_confidence",
        )

    final_stats = run_two_stage_eval(
        detector,
        command_model,
        final_loader,
        device,
        args.speech_threshold,
        command_temperature,
        unknown_threshold,
    )
    detector_matrix = final_stats.pop("detector_confusion_matrix")
    final_detector_stats = final_stats.pop("detector")
    write_confusion_csv(detector_matrix, SPEECH_LABELS, output_dir / "final_detector_confusion_counts.csv")
    write_confusion_csv(
        detector_matrix,
        SPEECH_LABELS,
        output_dir / "final_detector_confusion_row_normalized.csv",
        normalize_rows=True,
    )
    final_stats = save_eval_outputs(output_dir, final_stats, LABELS)

    metrics = {
        "strategy": "two-stage",
        "seed": args.seed,
        "deterministic": not args.allow_nondeterministic,
        "speech_threshold": args.speech_threshold,
        "command_confidence": confidence,
        "filter_command_train_with_detector": args.filter_command_train_with_detector,
        "detector_checkpoint": str(detector_path),
        "command_checkpoint": str(command_path),
        "detector_best_validation": detector_checkpoint.get("val"),
        "command_best_validation": command_checkpoint["val"],
        "detector_test": detector_stats,
        "command_test": command_stats,
        "command_confidence_test": command_confidence_stats,
        "final_detector_test": final_detector_stats,
        "test": final_stats,
        "labels": LABELS,
        "detector_labels": SPEECH_LABELS,
        "command_labels": COMMAND_LABELS,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Detector checkpoint: {detector_path}")
    print(f"Command checkpoint: {command_path}")
    print(f"Two-stage test accuracy: {final_stats['accuracy']:.4f}")
    print(f"Two-stage test macro-F1: {final_stats['macro_f1']:.4f}")
    print(f"Wrote two-stage metrics and confusion matrices to {output_dir}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    deterministic = not args.allow_nondeterministic
    seed_everything(args.seed, deterministic=deterministic)
    device = choose_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "args": vars(args),
        "seed": args.seed,
        "deterministic": deterministic,
        "device": str(device),
        "torch_version": torch.__version__,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))

    print(f"Device: {device}")
    print(f"Strategy: {args.strategy}")
    print(f"Seed: {args.seed}")
    print(f"Deterministic: {deterministic}")

    if args.strategy == "unified":
        run_unified(args, device, output_dir)
    elif args.strategy == "detector-only":
        run_detector_only(args, device, output_dir)
    else:
        run_two_stage(args, device, output_dir)


if __name__ == "__main__":
    main()
