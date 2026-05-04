from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = ROOT / "report" / "generated"

STRATEGY_ORDER = ("one-stage", "one-stage-temperature", "two-stage", "two-stage-temperature")
MODEL_ORDER = ("cnn", "cnn-rnn", "conformer")
LABELS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go", "unknown", "silence")
MODEL_LABELS = {"cnn": "CNN", "cnn-rnn": "CNN--RNN", "conformer": "Conformer"}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    return f"{value:.{digits}f}"


def fmt_pm(avg: float, spread: float, digits: int = 3) -> str:
    return f"{fmt(avg, digits)} $\\pm$ {fmt(spread, digits)}"


def latex_escape(text: object) -> str:
    value = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def per_class_f1(metrics: dict[str, Any], label: str) -> float:
    labels = metrics["labels"]
    index = labels.index(label)
    return float(metrics["test"]["per_class"][index]["f1"])


def per_class_recall(metrics: dict[str, Any], label: str) -> float:
    labels = metrics["labels"]
    index = labels.index(label)
    return float(metrics["test"]["per_class"][index]["recall"])


def collect_strategy_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    experiments = RUNS / "experiments"
    for path in sorted(experiments.glob("*/*/seed*/metrics.json")):
        rel = path.relative_to(experiments).parts
        if len(rel) < 4:
            continue
        strategy, model, seed_name = rel[0], rel[1], rel[2]
        if strategy not in STRATEGY_ORDER or model not in MODEL_ORDER:
            continue
        metrics = read_json(path)
        rows.append(
            {
                "strategy": strategy,
                "model": model,
                "seed": int(seed_name.replace("seed", "")),
                "accuracy": float(metrics["test"]["accuracy"]),
                "macro_f1": float(metrics["test"]["macro_f1"]),
                "unknown_f1": per_class_f1(metrics, "unknown"),
                "silence_f1": per_class_f1(metrics, "silence"),
                "unknown_recall": per_class_recall(metrics, "unknown"),
                "silence_recall": per_class_recall(metrics, "silence"),
                "calibrated": bool(metrics.get("confidence")),
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)

    summaries: list[dict[str, Any]] = []
    metrics = ("accuracy", "macro_f1", "unknown_f1", "silence_f1", "unknown_recall", "silence_recall")
    for group_key, group_rows in sorted(groups.items()):
        summary = {key: value for key, value in zip(keys, group_key)}
        summary["n"] = len(group_rows)
        for metric in metrics:
            values = [float(row[metric]) for row in group_rows]
            summary[f"{metric}_mean"] = mean(values)
            summary[f"{metric}_std"] = std(values)
        summaries.append(summary)
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_confusion_matrix(path: Path) -> tuple[list[str], list[list[float]]]:
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        pred_labels = header[1:]
        matrix: list[list[float]] = []
        true_labels: list[str] = []
        for row in reader:
            true_labels.append(row[0])
            matrix.append([float(value) for value in row[1:]])
    if true_labels != list(LABELS) or pred_labels != list(LABELS):
        raise ValueError(f"Unexpected confusion-matrix labels in {path}")
    return pred_labels, matrix


def average_matrices(matrices: list[list[list[float]]]) -> list[list[float]]:
    if not matrices:
        return []
    rows = len(matrices[0])
    cols = len(matrices[0][0])
    return [
        [mean([matrix[row_index][col_index] for matrix in matrices]) for col_index in range(cols)]
        for row_index in range(rows)
    ]


def collect_strategy_confusions() -> dict[tuple[str, str], list[list[float]]]:
    experiments = RUNS / "experiments"
    grouped: dict[tuple[str, str], list[list[list[float]]]] = defaultdict(list)
    for strategy in STRATEGY_ORDER:
        for model in MODEL_ORDER:
            for path in sorted((experiments / strategy / model).glob("seed*/confusion_row_normalized.csv")):
                _, matrix = read_confusion_matrix(path)
                grouped[(strategy, model)].append(matrix)
    return {key: average_matrices(matrices) for key, matrices in grouped.items()}


def confusion_filename(strategy: str, model: str, suffix: str) -> str:
    strategy_slug = strategy.replace("-", "_")
    model_slug = model.replace("-", "_")
    return f"confusion_{strategy_slug}_{model_slug}.{suffix}"


def heatmap_cell(value: float) -> str:
    percent = max(0, min(100, round(value * 100)))
    number = f"{value:.2f}"
    text = rf"\textcolor{{white}}{{{number}}}" if percent >= 55 else number
    return rf"\cellcolor{{ConfusionBlue!{percent}}}\scriptsize {text}"


def write_confusion_heatmap_table(path: Path, model: str, matrix: list[list[float]]) -> None:
    header = [r"", *[rf"\rotatebox{{60}}{{\scriptsize {latex_escape(label)}}}" for label in LABELS]]
    lines = [
        r"\begingroup",
        r"\setlength{\tabcolsep}{1.3pt}",
        r"\renewcommand{\arraystretch}{0.82}",
        r"\begin{tabular}{l*{12}{c}}",
        r"\toprule",
        rf"\multicolumn{{13}}{{c}}{{\textbf{{{MODEL_LABELS[model]}}}}} \\",
        r"\midrule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for true_label, values in zip(LABELS, matrix):
        cells = [rf"\scriptsize {latex_escape(true_label)}"]
        cells.extend(heatmap_cell(value) for value in values)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
    path.write_text("\n".join(lines) + "\n")


def write_confusion_heatmaps(confusions: dict[tuple[str, str], list[list[float]]]) -> list[dict[str, Any]]:
    top_rows: list[dict[str, Any]] = []
    for strategy in STRATEGY_ORDER:
        for model in MODEL_ORDER:
            matrix = confusions.get((strategy, model))
            if not matrix:
                continue

            heatmap_rows: list[dict[str, Any]] = []
            off_diagonal: list[dict[str, Any]] = []
            for true_index, true_label in enumerate(LABELS):
                for pred_index, pred_label in enumerate(LABELS):
                    value = matrix[true_index][pred_index]
                    heatmap_rows.append(
                        {
                            "true_idx": true_index,
                            "pred_idx": pred_index,
                            "value": value,
                            "true_label": true_label,
                            "pred_label": pred_label,
                        }
                    )
                    if true_index != pred_index:
                        off_diagonal.append(
                            {
                                "strategy": strategy,
                                "model": model,
                                "true_label": true_label,
                                "pred_label": pred_label,
                                "value": value,
                            }
                        )
            write_csv(
                OUT / confusion_filename(strategy, model, "csv"),
                heatmap_rows,
                ["true_idx", "pred_idx", "value", "true_label", "pred_label"],
            )
            write_confusion_heatmap_table(OUT / confusion_filename(strategy, model, "tex"), model, matrix)
            top_rows.extend(sorted(off_diagonal, key=lambda row: float(row["value"]), reverse=True)[:3])

    write_csv(
        OUT / "strategy_top_confusions.csv",
        top_rows,
        ["strategy", "model", "true_label", "pred_label", "value"],
    )
    return top_rows


def write_top_confusions_table(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{tabular}{lllllc}",
        r"\toprule",
        r"Strategy & Model & Rank & True label & Predicted label & Mean row share \\",
        r"\midrule",
    ]
    for strategy in STRATEGY_ORDER:
        for model in MODEL_ORDER:
            group_rows = [row for row in rows if row["strategy"] == strategy and row["model"] == model]
            for rank, row in enumerate(group_rows, start=1):
                lines.append(
                    " & ".join(
                        [
                            latex_escape(strategy if model == MODEL_ORDER[0] and rank == 1 else ""),
                            latex_escape(MODEL_LABELS[model] if rank == 1 else ""),
                            str(rank),
                            latex_escape(row["true_label"]),
                            latex_escape(row["pred_label"]),
                            fmt(float(row["value"])),
                        ]
                    )
                    + r" \\"
                )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def strategy_plot_rows(strategy_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["strategy"], row["model"]): row for row in strategy_summary}
    rows: list[dict[str, Any]] = []
    for strategy in STRATEGY_ORDER:
        row = {"strategy": strategy}
        for model in MODEL_ORDER:
            model_key = model.replace("-", "_")
            summary = by_key.get((strategy, model), {})
            row[model_key] = summary.get("macro_f1_mean", "")
            row[f"{model_key}_std"] = summary.get("macro_f1_std", "")
        rows.append(row)
    return rows


def strategy_unknown_silence_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_strategy = summarize(rows, ("strategy",))
    lookup = {row["strategy"]: row for row in by_strategy}
    return [
        {
            "strategy": strategy,
            "unknown_f1": lookup[strategy]["unknown_f1_mean"],
            "unknown_f1_std": lookup[strategy]["unknown_f1_std"],
            "silence_f1": lookup[strategy]["silence_f1_mean"],
            "silence_f1_std": lookup[strategy]["silence_f1_std"],
            "macro_f1": lookup[strategy]["macro_f1_mean"],
            "macro_f1_std": lookup[strategy]["macro_f1_std"],
        }
        for strategy in STRATEGY_ORDER
        if strategy in lookup
    ]


def decode_config(config: str) -> str:
    parts = []
    for token in config.split("__"):
        if "_" not in token:
            parts.append(token)
            continue
        key, value = token.split("_", 1)
        value = value.replace("p", ".")
        mapping = {
            "dropout": "drop",
            "ch": "ch",
            "blocks": "blocks",
            "front": "front",
            "dim": "dim",
            "depth": "depth",
            "heads": "heads",
            "kernel": "kernel",
            "hidden": "hidden",
            "layers": "layers",
            "lr": "lr",
            "bs": "bs",
            "wd": "wd",
        }
        parts.append(f"{mapping.get(key, key)}={value}")
    return ", ".join(parts)


def parse_numeric(value: str) -> float | int | str:
    value = value.replace("p", ".")
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer():
        return int(number)
    return number


def parse_config(config: str) -> dict[str, float | int | str]:
    parsed: dict[str, float | int | str] = {}
    for token in config.split("__"):
        if "_" not in token:
            continue
        key, value = token.split("_", 1)
        parsed[key] = parse_numeric(value)
    return parsed


def collect_hparam_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    root = RUNS / "hparam-sweeps"
    for path in sorted(root.glob("*/*/*/seed*/metrics.json")):
        rel = path.relative_to(root).parts
        if len(rel) < 5:
            continue
        sweep, model, config, seed_name = rel[0], rel[1], rel[2], rel[3]
        metrics = read_json(path)
        rows.append(
            {
                "sweep": sweep,
                "model": model,
                "config": config,
                "config_label": decode_config(config),
                "seed": int(seed_name.replace("seed", "")),
                "accuracy": float(metrics["test"]["accuracy"]),
                "macro_f1": float(metrics["test"]["macro_f1"]),
                "unknown_f1": per_class_f1(metrics, "unknown"),
                "silence_f1": per_class_f1(metrics, "silence"),
                "unknown_recall": per_class_recall(metrics, "unknown"),
                "silence_recall": per_class_recall(metrics, "silence"),
            }
        )
    return rows


def hparam_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = summarize(rows, ("sweep", "model", "config", "config_label"))
    for row in summaries:
        row.update(parse_config(row["config"]))
    return sorted(summaries, key=lambda row: row["macro_f1_mean"], reverse=True)


def best_by_sweep_model(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["sweep"], row["model"])
        if key not in best or row["macro_f1_mean"] > best[key]["macro_f1_mean"]:
            best[key] = row
    return sorted(best.values(), key=lambda row: (row["sweep"], row["model"]))


def top_hparam_plot_rows(rows: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    selected = rows[:limit]
    output = []
    for rank, row in enumerate(selected, start=1):
        output.append(
            {
                "rank": rank,
                "macro_f1": row["macro_f1_mean"],
                "macro_f1_std": row["macro_f1_std"],
                "accuracy": row["accuracy_mean"],
                "accuracy_std": row["accuracy_std"],
                "label": f"{row['sweep']} / {row['model']}",
                "config": row["config_label"],
            }
        )
    return output


def write_strategy_table(path: Path, rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda row: (STRATEGY_ORDER.index(row["strategy"]), MODEL_ORDER.index(row["model"])))
    lines = [
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Strategy & Model & Acc. & Macro-F1 & Unknown F1 & Silence F1 & Seeds \\",
        r"\midrule",
    ]
    for row in ordered:
        lines.append(
            " & ".join(
                [
                    latex_escape(row["strategy"]),
                    latex_escape(row["model"]),
                    fmt_pm(row["accuracy_mean"], row["accuracy_std"]),
                    fmt_pm(row["macro_f1_mean"], row["macro_f1_std"]),
                    fmt_pm(row["unknown_f1_mean"], row["unknown_f1_std"]),
                    fmt_pm(row["silence_f1_mean"], row["silence_f1_std"]),
                    str(row["n"]),
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_hparam_table(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{tabular}{llp{0.47\linewidth}ccc}",
        r"\toprule",
        r"Sweep & Model & Best configuration & Acc. & Macro-F1 & Seeds \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    latex_escape(row["sweep"]),
                    latex_escape(row["model"]),
                    r"\footnotesize " + latex_escape(row["config_label"]),
                    fmt_pm(row["accuracy_mean"], row["accuracy_std"]),
                    fmt_pm(row["macro_f1_mean"], row["macro_f1_std"]),
                    str(row["n"]),
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_top_hparam_table(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{tabular}{clp{0.52\linewidth}cc}",
        r"\toprule",
        r"Rank & Run group & Configuration & Acc. & Macro-F1 \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(row["rank"]),
                    latex_escape(row["label"]),
                    r"\footnotesize " + latex_escape(row["config"]),
                    fmt(float(row["accuracy"])),
                    fmt(float(row["macro_f1"])),
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def find_row(rows: list[dict[str, Any]], sweep: str, **filters: object) -> dict[str, Any] | None:
    for row in rows:
        if row["sweep"] != sweep:
            continue
        if all(row.get(key) == value for key, value in filters.items()):
            return row
    return None


def write_metric_table(
    path: Path,
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    caption_columns: list[tuple[str, str]] | None = None,
) -> None:
    metric_columns = caption_columns or [
        ("Acc.", "accuracy"),
        ("Macro-F1", "macro_f1"),
        ("Unknown F1", "unknown_f1"),
        ("Silence F1", "silence_f1"),
    ]
    spec = "l" * len(columns) + "c" * len(metric_columns)
    lines = [
        rf"\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        " & ".join([label for label, _ in columns] + [label for label, _ in metric_columns]) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        cells = [latex_escape(row.get(key, "--")) for _, key in columns]
        for _, key in metric_columns:
            cells.append(fmt_pm(row[f"{key}_mean"], row[f"{key}_std"]))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def make_cnn_capacity_assets(rows: list[dict[str, Any]]) -> None:
    sweep = "cnn-capacity"
    channels = sorted({int(row["ch"]) for row in rows if row["sweep"] == sweep})
    blocks = sorted({int(row["blocks"]) for row in rows if row["sweep"] == sweep})

    plot_rows: list[dict[str, Any]] = []
    for block in blocks:
        item: dict[str, Any] = {"blocks": block}
        for channel in channels:
            row = find_row(rows, sweep, ch=channel, blocks=block)
            item[f"ch{channel}"] = row["macro_f1_mean"] if row else ""
            item[f"ch{channel}_std"] = row["macro_f1_std"] if row else ""
        plot_rows.append(item)
    write_csv(
        OUT / "cnn_capacity_plot.csv",
        plot_rows,
        ["blocks", *[field for channel in channels for field in (f"ch{channel}", f"ch{channel}_std")]],
    )

    table_rows = sorted(
        [row for row in rows if row["sweep"] == sweep],
        key=lambda row: (int(row["ch"]), int(row["blocks"])),
    )
    write_metric_table(
        OUT / "cnn_capacity_table.tex",
        table_rows,
        [("Channels", "ch"), ("Blocks", "blocks")],
    )


def make_cnn_rnn_assets(rows: list[dict[str, Any]]) -> None:
    sweep = "cnn-rnn-temporal-capacity"
    hidden_sizes = sorted({int(row["hidden"]) for row in rows if row["sweep"] == sweep})
    layers = sorted({int(row["layers"]) for row in rows if row["sweep"] == sweep})

    plot_rows: list[dict[str, Any]] = []
    for hidden in hidden_sizes:
        item: dict[str, Any] = {"hidden": hidden}
        for layer_count in layers:
            row = find_row(rows, sweep, hidden=hidden, layers=layer_count)
            item[f"layers{layer_count}"] = row["macro_f1_mean"] if row else ""
            item[f"layers{layer_count}_std"] = row["macro_f1_std"] if row else ""
        plot_rows.append(item)
    write_csv(
        OUT / "cnn_rnn_temporal_plot.csv",
        plot_rows,
        ["hidden", *[field for layer in layers for field in (f"layers{layer}", f"layers{layer}_std")]],
    )

    table_rows = sorted(
        [row for row in rows if row["sweep"] == sweep],
        key=lambda row: (int(row["hidden"]), int(row["layers"])),
    )
    write_metric_table(
        OUT / "cnn_rnn_temporal_table.tex",
        table_rows,
        [("Hidden", "hidden"), ("GRU layers", "layers")],
    )


def make_conformer_attention_assets(rows: list[dict[str, Any]]) -> None:
    sweep = "conformer-attention-capacity"
    dims = sorted({int(row["dim"]) for row in rows if row["sweep"] == sweep})
    depths = sorted({int(row["depth"]) for row in rows if row["sweep"] == sweep})
    heads = sorted({int(row["heads"]) for row in rows if row["sweep"] == sweep})

    fields = ["depth"]
    for dim in dims:
        for head in heads:
            fields.append(f"dim{dim}_heads{head}")
            fields.append(f"dim{dim}_heads{head}_std")

    plot_rows: list[dict[str, Any]] = []
    for depth in depths:
        item: dict[str, Any] = {"depth": depth}
        for dim in dims:
            for head in heads:
                row = find_row(rows, sweep, dim=dim, depth=depth, heads=head)
                item[f"dim{dim}_heads{head}"] = row["macro_f1_mean"] if row else ""
                item[f"dim{dim}_heads{head}_std"] = row["macro_f1_std"] if row else ""
        plot_rows.append(item)
    write_csv(OUT / "conformer_attention_plot.csv", plot_rows, fields)

    table_rows = sorted(
        [row for row in rows if row["sweep"] == sweep],
        key=lambda row: (int(row["dim"]), int(row["heads"]), int(row["depth"])),
    )
    write_metric_table(
        OUT / "conformer_attention_table.tex",
        table_rows,
        [("Dim.", "dim"), ("Heads", "heads"), ("Depth", "depth")],
    )


def make_conformer_kernel_assets(rows: list[dict[str, Any]]) -> None:
    sweep = "conformer-kernel"
    table_rows = sorted([row for row in rows if row["sweep"] == sweep], key=lambda row: int(row["kernel"]))
    write_csv(
        OUT / "conformer_kernel_plot.csv",
        [
            {
                "kernel": row["kernel"],
                "macro_f1": row["macro_f1_mean"],
                "macro_f1_std": row["macro_f1_std"],
                "accuracy": row["accuracy_mean"],
                "accuracy_std": row["accuracy_std"],
                "unknown_f1": row["unknown_f1_mean"],
                "unknown_f1_std": row["unknown_f1_std"],
            }
            for row in table_rows
        ],
        ["kernel", "macro_f1", "macro_f1_std", "accuracy", "accuracy_std", "unknown_f1", "unknown_f1_std"],
    )
    write_metric_table(
        OUT / "conformer_kernel_table.tex",
        table_rows,
        [("Kernel", "kernel")],
    )


def make_dropout_assets(rows: list[dict[str, Any]]) -> None:
    sweep = "dropout"
    dropouts = sorted({float(row["dropout"]) for row in rows if row["sweep"] == sweep})
    models = [model for model in MODEL_ORDER if any(row["sweep"] == sweep and row["model"] == model for row in rows)]

    plot_rows: list[dict[str, Any]] = []
    for dropout in dropouts:
        item: dict[str, Any] = {"dropout": dropout}
        for model in models:
            row = find_row(rows, sweep, model=model, dropout=dropout)
            model_key = model.replace("-", "_")
            item[model_key] = row["macro_f1_mean"] if row else ""
            item[f"{model_key}_std"] = row["macro_f1_std"] if row else ""
        plot_rows.append(item)
    write_csv(
        OUT / "dropout_plot.csv",
        plot_rows,
        ["dropout", *[field for model in models for field in (model.replace("-", "_"), f"{model.replace('-', '_')}_std")]],
    )

    table_rows = sorted(
        [row for row in rows if row["sweep"] == sweep],
        key=lambda row: (MODEL_ORDER.index(row["model"]), float(row["dropout"])),
    )
    write_metric_table(
        OUT / "dropout_table.tex",
        table_rows,
        [("Model", "model"), ("Dropout", "dropout")],
    )


def make_per_sweep_assets(rows: list[dict[str, Any]]) -> None:
    make_cnn_capacity_assets(rows)
    make_cnn_rnn_assets(rows)
    make_conformer_attention_assets(rows)
    make_conformer_kernel_assets(rows)
    make_dropout_assets(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    strategy_raw = collect_strategy_rows()
    strategy_summary = summarize(strategy_raw, ("strategy", "model"))
    strategy_plot = strategy_plot_rows(strategy_summary)
    strategy_silence_unknown = strategy_unknown_silence_rows(strategy_raw)

    write_csv(
        OUT / "strategy_raw.csv",
        strategy_raw,
        ["strategy", "model", "seed", "accuracy", "macro_f1", "unknown_f1", "silence_f1", "unknown_recall", "silence_recall", "calibrated"],
    )
    write_csv(
        OUT / "strategy_summary.csv",
        strategy_summary,
        [
            "strategy",
            "model",
            "n",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
            "unknown_f1_mean",
            "unknown_f1_std",
            "silence_f1_mean",
            "silence_f1_std",
            "unknown_recall_mean",
            "unknown_recall_std",
            "silence_recall_mean",
            "silence_recall_std",
        ],
    )
    write_csv(
        OUT / "strategy_macro_plot.csv",
        strategy_plot,
        ["strategy", "cnn", "cnn_std", "cnn_rnn", "cnn_rnn_std", "conformer", "conformer_std"],
    )
    write_csv(
        OUT / "strategy_unknown_silence_plot.csv",
        strategy_silence_unknown,
        ["strategy", "unknown_f1", "unknown_f1_std", "silence_f1", "silence_f1_std", "macro_f1", "macro_f1_std"],
    )
    write_strategy_table(OUT / "strategy_results_table.tex", strategy_summary)
    strategy_confusions = collect_strategy_confusions()
    top_confusions = write_confusion_heatmaps(strategy_confusions)
    write_top_confusions_table(OUT / "strategy_top_confusions_table.tex", top_confusions)

    hparam_raw = collect_hparam_rows()
    hparam_grouped = hparam_summary(hparam_raw)
    best_grouped = best_by_sweep_model(hparam_grouped)
    top_hparams = top_hparam_plot_rows(hparam_grouped, limit=12)

    write_csv(
        OUT / "hparam_raw.csv",
        hparam_raw,
        ["sweep", "model", "config", "config_label", "seed", "accuracy", "macro_f1", "unknown_f1", "silence_f1", "unknown_recall", "silence_recall"],
    )
    write_csv(
        OUT / "hparam_summary.csv",
        hparam_grouped,
        [
            "sweep",
            "model",
            "config",
            "config_label",
            "n",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
            "unknown_f1_mean",
            "unknown_f1_std",
            "silence_f1_mean",
            "silence_f1_std",
            "unknown_recall_mean",
            "unknown_recall_std",
            "silence_recall_mean",
            "silence_recall_std",
        ],
    )
    write_csv(OUT / "best_hparams_by_sweep_model.csv", best_grouped, list(hparam_grouped[0].keys()) if hparam_grouped else [])
    write_csv(OUT / "top_hparams_plot.csv", top_hparams, ["rank", "macro_f1", "macro_f1_std", "accuracy", "accuracy_std", "label", "config"])
    write_hparam_table(OUT / "best_hparam_table.tex", best_grouped)
    write_top_hparam_table(OUT / "top_hparam_table.tex", top_hparams)
    make_per_sweep_assets(hparam_grouped)

    summary = {
        "strategy_runs": len(strategy_raw),
        "strategy_groups": len(strategy_summary),
        "strategy_confusion_matrices": len(strategy_confusions),
        "hparam_runs": len(hparam_raw),
        "hparam_groups": len(hparam_grouped),
        "best_strategy_macro_f1": max(strategy_summary, key=lambda row: row["macro_f1_mean"]) if strategy_summary else None,
        "best_hparam_macro_f1": hparam_grouped[0] if hparam_grouped else None,
    }
    (OUT / "asset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
