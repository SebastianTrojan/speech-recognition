from __future__ import annotations

import torch
import torch.nn.functional as torch_f
from torch import nn
from torch.utils.data import DataLoader

from metrics import confusion_matrix, summarize_confusion


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a model over a loader and return logits plus integer targets."""
    model.eval()
    logits = []
    targets = []
    for specs, labels in loader:
        specs = specs.to(device, non_blocking=True)
        logits.append(model(specs).detach())
        targets.append(labels.to(device, non_blocking=True))
    if not logits:
        raise ValueError("Cannot collect logits from an empty loader")
    return torch.cat(logits), torch.cat(targets)


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor, initial_temperature: float) -> float:
    """Fit one scalar softmax temperature by minimizing validation cross-entropy."""
    log_temperature = torch.tensor(
        [max(initial_temperature, 1e-3)],
        device=logits.device,
        dtype=logits.dtype,
    ).log()
    log_temperature.requires_grad_(True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 100.0)
        loss = torch_f.cross_entropy(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().clamp(0.05, 100.0).detach().cpu())


def apply_unknown_threshold(
    logits: torch.Tensor,
    temperature: float,
    unknown_threshold: float,
    unknown_index: int,
    protected_indices: tuple[int, ...] = (),
) -> torch.Tensor:
    """Predict argmax unless confidence is low, then force the unknown class."""
    probabilities = torch.softmax(logits / max(temperature, 1e-6), dim=1)
    confidence, predictions = probabilities.max(dim=1)
    if unknown_threshold > 0:
        low_confidence = confidence < unknown_threshold
        for protected_index in protected_indices:
            low_confidence = low_confidence & (predictions != protected_index)
        predictions = torch.where(low_confidence, unknown_index, predictions)
    return predictions


def tune_unknown_threshold(
    logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    labels: tuple[str, ...],
    unknown_index: int,
    protected_indices: tuple[int, ...] = (),
) -> tuple[float, dict[str, object]]:
    """Choose the low-confidence-to-unknown threshold with best validation macro-F1."""
    best_threshold = 0.0
    best_macro_f1 = -1.0
    best_summary: dict[str, object] = {}

    for threshold in torch.linspace(0.0, 0.95, steps=96, device=logits.device):
        predictions = apply_unknown_threshold(logits, temperature, float(threshold), unknown_index, protected_indices)
        matrix = confusion_matrix(predictions.detach().cpu(), targets.detach().cpu(), len(labels))
        summary = summarize_confusion(matrix)
        macro_f1 = float(summary["macro_f1"])
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_threshold = float(threshold)
            best_summary = summary

    return best_threshold, best_summary


@torch.no_grad()
def run_confidence_eval(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    labels: tuple[str, ...],
    temperature: float,
    unknown_threshold: float,
    unknown_index: int,
    protected_indices: tuple[int, ...] = (),
) -> dict[str, object]:
    """Evaluate with temperature scaling and optional low-confidence unknown routing."""
    logits, targets = collect_logits(model, loader, device)
    predictions = apply_unknown_threshold(logits, temperature, unknown_threshold, unknown_index, protected_indices)
    matrix = confusion_matrix(predictions.detach().cpu(), targets.detach().cpu(), len(labels))
    summary = summarize_confusion(matrix)
    summary["confusion_matrix"] = matrix
    return summary
