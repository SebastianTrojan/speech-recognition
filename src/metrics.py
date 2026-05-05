from __future__ import annotations

import csv
from pathlib import Path

import torch


MetricSummary = dict[str, float | list[dict[str, float]]]


def confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Build a matrix where rows are true labels and columns are predictions."""
    encoded = targets.view(-1).to(torch.long) * num_classes + predictions.view(-1).to(torch.long)
    counts = torch.bincount(encoded.cpu(), minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def summarize_confusion(matrix: torch.Tensor) -> MetricSummary:
    """Compute accuracy, macro-F1, and per-class precision/recall/F1."""
    matrix = matrix.float()
    total = matrix.sum().clamp_min(1)
    true_positive = matrix.diag()
    support = matrix.sum(dim=1)
    predicted = matrix.sum(dim=0)

    precision = true_positive / predicted.clamp_min(1)
    recall = true_positive / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)

    per_class = []
    for index in range(matrix.size(0)):
        per_class.append(
            {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": float(support[index]),
            }
        )

    return {
        "accuracy": float(true_positive.sum() / total),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
    }


def write_confusion_csv(
    matrix: torch.Tensor,
    labels: tuple[str, ...],
    path: str | Path,
    normalize_rows: bool = False,
) -> None:
    """Write confusion matrix values with labels as CSV headers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = matrix.float()
    if normalize_rows:
        values = values / values.sum(dim=1, keepdim=True).clamp_min(1)

    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/pred", *labels])
        for label, row in zip(labels, values):
            writer.writerow([label, *[float(value) for value in row]])


def format_class_report(summary: MetricSummary, labels: tuple[str, ...]) -> str:
    """Format a metric summary as a compact CSV classification report."""
    lines = ["label,precision,recall,f1,support"]
    for label, stats in zip(labels, summary["per_class"]):
        lines.append(
            "{label},{precision:.4f},{recall:.4f},{f1:.4f},{support:.0f}".format(
                label=label,
                **stats,
            )
        )
    lines.append(f"accuracy,,,{summary['accuracy']:.4f},")
    lines.append(f"macro_f1,,,{summary['macro_f1']:.4f},")
    return "\n".join(lines)
