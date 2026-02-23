"""
Experiment results analyzer, visualization, and conclusions tool.

Reads the ``experiment_log.csv`` produced by the experiment runner and
generates the following artefacts, all saved alongside the CSV:

Plots
~~~~~
- ``grouped_accuracy_by_activation.png`` – test accuracy grouped by activation
  function and dropout presence.
- ``grouped_accuracy_by_arch.png``       – test accuracy grouped by architecture
  and dropout presence.
- ``loss_curves.png``                    – per-run training loss over epochs.
- ``test_accuracy_per_run.png``          – bar chart of test accuracy per run.

Report
~~~~~~
- ``summary.md`` – structured conclusions derived from the data:
  best run, activation ranking, architecture ranking, dropout effect,
  and training-convergence observations.

Usage
-----
    python analyzer.py <path/to/experiment_log.csv>

If no path is provided the script searches for the most recent
``results/run_*/experiment_log.csv`` relative to the current directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CSV_COLUMNS

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = set(CSV_COLUMNS)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def find_latest_csv(results_root: str = "results") -> Optional[Path]:
    """Return the path to the most recently modified experiment CSV, or None."""
    root = Path(results_root)
    if not root.is_dir():
        return None
    candidates = sorted(
        root.glob("run_*/experiment_log.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def validate_csv(df: pd.DataFrame, path: Path) -> None:
    """Raise ValueError if required columns are missing or the frame is empty.

    Parameters
    ----------
    df : pd.DataFrame
        Loaded dataframe.
    path : Path
        Source path (used in error messages only).

    Raises
    ------
    ValueError
        If required columns are missing or the dataframe is empty.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {sorted(missing)}\n"
            f"File: {path}"
        )
    if df.empty:
        raise ValueError(f"CSV contains no data rows: {path}")


def parse_json_column(series: pd.Series, column_name: str) -> pd.Series:
    """Parse a column of JSON-encoded strings; log a warning on failure.

    Parameters
    ----------
    series : pd.Series
        Column of JSON strings.
    column_name : str
        Name used in warning messages.

    Returns
    -------
    pd.Series
        Parsed objects; rows that fail to parse are replaced with ``None``.
    """
    parsed = []
    for idx, val in series.items():
        try:
            parsed.append(json.loads(val))
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Could not parse %s on row %s: %s", column_name, idx, exc)
            parsed.append(None)
    return pd.Series(parsed, index=series.index)


# ---------------------------------------------------------------------------
# Plot generators
# ---------------------------------------------------------------------------


def plot_accuracy_by_activation(df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar plot: test accuracy by activation function and dropout."""
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df, x="activation", y="test_accuracy", hue="dropout", ax=ax,
                errorbar="sd", capsize=0.05)
    ax.set_title("Test Accuracy by Activation Function and Dropout")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xlabel("Activation Function")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    dest = out_dir / "grouped_accuracy_by_activation.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", dest)


def plot_accuracy_by_arch(df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar plot: test accuracy by architecture and dropout."""
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df, x="arch", y="test_accuracy", hue="dropout", ax=ax,
                errorbar="sd", capsize=0.05)
    ax.set_title("Test Accuracy by Architecture and Dropout")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xlabel("Hidden Layer Sizes")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    dest = out_dir / "grouped_accuracy_by_arch.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", dest)


def plot_loss_curves(df: pd.DataFrame, out_dir: Path) -> None:
    """Line plot: training loss curve for every run."""
    fig, ax = plt.subplots(figsize=(14, 6))
    losses_col = parse_json_column(df["epoch_losses"], "epoch_losses")
    activations_col = parse_json_column(df["activations"], "activations")

    for idx in df.index:
        losses = losses_col[idx]
        acts = activations_col[idx]
        if losses is None:
            continue
        act_str = "-".join(acts) if acts else "?"
        label = f"Run {df.loc[idx, 'run_id']} | {act_str} | dropout={df.loc[idx, 'dropout']}"
        ax.plot(range(1, len(losses) + 1), losses, linewidth=0.8, label=label)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training Loss Curves")
    ax.legend(fontsize=6, ncol=2, loc="upper right")
    fig.tight_layout()
    dest = out_dir / "loss_curves.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", dest)


def plot_test_accuracy_per_run(df: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart: test accuracy for each run."""
    activations_col = parse_json_column(df["activations"], "activations")
    labels = []
    for idx in df.index:
        acts = activations_col[idx]
        act_str = "-".join(acts) if acts else "?"
        labels.append(f"Run {df.loc[idx, 'run_id']}\n{act_str}\ndrop={df.loc[idx, 'dropout']}")

    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.6), 6))
    ax.bar(range(len(labels)), df["test_accuracy"].tolist(), color="steelblue", width=0.6)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Test Accuracy per Run")
    fig.tight_layout()
    dest = out_dir / "test_accuracy_per_run.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", dest)


# ---------------------------------------------------------------------------
# Conclusions / summary report
# ---------------------------------------------------------------------------


def summarize(df: pd.DataFrame, out_dir: Path) -> None:
    """Derive conclusions from experiment data and write ``summary.md``.

    The following questions are answered from the data:

    1. **Best run** – which exact configuration achieved the highest test accuracy?
    2. **Activation ranking** – mean ± std test accuracy for each activation function.
    3. **Architecture ranking** – mean ± std test accuracy for each architecture.
    4. **Dropout effect** – mean accuracy with vs. without dropout and their delta.
    5. **Training convergence** – per-activation mean final-epoch loss and total
       loss reduction (first → last epoch), indicating which activations converge
       most reliably.

    Parameters
    ----------
    df : pd.DataFrame
        Validated experiment dataframe with ``activation`` and ``arch`` columns
        already derived (as done in :func:`main`).
    out_dir : Path
        Directory in which ``summary.md`` will be written.
    """
    lines: list[str] = []

    def h(level: int, text: str) -> None:
        lines.append(f"{'#' * level} {text}\n")

    def p(text: str) -> None:
        lines.append(text + "\n")

    def blank() -> None:
        lines.append("\n")

    # ------------------------------------------------------------------
    # 1. Best run
    # ------------------------------------------------------------------
    h(1, "Experiment Summary")
    p(f"Total runs analysed: **{len(df)}**")
    blank()

    best_idx = df["test_accuracy"].idxmax()
    best = df.loc[best_idx]
    h(2, "1. Best Configuration")
    p(
        f"| Field | Value |\n"
        f"|---|---|\n"
        f"| Run ID | {int(best['run_id'])} |\n"
        f"| Architecture | `{best['arch']}` |\n"
        f"| Activation | `{best['activation']}` |\n"
        f"| Dropout | {best['dropout']} (rate: {best['dropout_rate']}) |\n"
        f"| Val accuracy | {best['val_accuracy']:.2f}% |\n"
        f"| Test accuracy | **{best['test_accuracy']:.2f}%** |"
    )
    blank()

    # ------------------------------------------------------------------
    # 2. Activation ranking
    # ------------------------------------------------------------------
    h(2, "2. Activation Function Ranking")
    act_stats = (
        df.groupby("activation")["test_accuracy"]
        .agg(["mean", "std", "max"])
        .sort_values("mean", ascending=False)
    )
    table = "| Rank | Activation | Mean acc. | Std | Best acc. |\n|---|---|---|---|---|\n"
    for rank, (act, row) in enumerate(act_stats.iterrows(), 1):
        table += f"| {rank} | `{act}` | {row['mean']:.2f}% | {row['std']:.2f}% | {row['max']:.2f}% |\n"
    p(table)

    best_act = act_stats.index[0]
    worst_act = act_stats.index[-1]
    delta_act = act_stats.loc[best_act, "mean"] - act_stats.loc[worst_act, "mean"]
    p(
        f"`{best_act}` achieves the highest mean test accuracy, outperforming "
        f"`{worst_act}` by **{delta_act:.2f} percentage points** on average."
    )
    blank()

    # ------------------------------------------------------------------
    # 3. Architecture ranking
    # ------------------------------------------------------------------
    h(2, "3. Architecture Ranking")
    arch_stats = (
        df.groupby("arch")["test_accuracy"]
        .agg(["mean", "std", "max"])
        .sort_values("mean", ascending=False)
    )
    table = "| Rank | Architecture | Mean acc. | Std | Best acc. |\n|---|---|---|---|---|\n"
    for rank, (arch, row) in enumerate(arch_stats.iterrows(), 1):
        table += f"| {rank} | `{arch}` | {row['mean']:.2f}% | {row['std']:.2f}% | {row['max']:.2f}% |\n"
    p(table)

    best_arch = arch_stats.index[0]
    p(f"Architecture `{best_arch}` yields the highest mean test accuracy.")
    blank()

    # ------------------------------------------------------------------
    # 4. Dropout effect
    # ------------------------------------------------------------------
    h(2, "4. Dropout Effect")
    dropout_stats = df.groupby("dropout")["test_accuracy"].agg(["mean", "std"])
    table = "| Dropout | Mean acc. | Std |\n|---|---|---|\n"
    for use_dropout, row in dropout_stats.iterrows():
        label = "Enabled" if use_dropout else "Disabled"
        table += f"| {label} | {row['mean']:.2f}% | {row['std']:.2f}% |\n"
    p(table)

    if True in dropout_stats.index and False in dropout_stats.index:
        delta_do = dropout_stats.loc[True, "mean"] - dropout_stats.loc[False, "mean"]
        if delta_do > 0:
            p(
                f"Dropout **improves** mean test accuracy by **{delta_do:.2f} pp** "
                f"on average, suggesting the baseline models are over-fitting."
            )
        elif delta_do < 0:
            p(
                f"Dropout **reduces** mean test accuracy by **{abs(delta_do):.2f} pp** "
                f"on average. Given the small training set, the added noise may be "
                f"counterproductive; consider lowering the dropout rate."
            )
        else:
            p("Dropout has negligible effect on mean test accuracy for this dataset size.")
    blank()

    # ------------------------------------------------------------------
    # 5. Training convergence
    # ------------------------------------------------------------------
    h(2, "5. Training Convergence")
    p(
        "Per-activation mean final-epoch loss and total loss reduction "
        "(first epoch → last epoch). Lower final loss and higher reduction "
        "indicate better convergence."
    )

    losses_parsed = parse_json_column(df["epoch_losses"], "epoch_losses")
    df_conv = df.copy()
    df_conv["_first_loss"] = losses_parsed.apply(lambda x: x[0] if x else None)
    df_conv["_final_loss"] = losses_parsed.apply(lambda x: x[-1] if x else None)
    df_conv["_loss_drop"] = df_conv["_first_loss"] - df_conv["_final_loss"]
    df_conv = df_conv.dropna(subset=["_first_loss", "_final_loss"])

    conv_stats = (
        df_conv.groupby("activation")[["_final_loss", "_loss_drop"]]
        .mean()
        .sort_values("_final_loss")
    )
    table = "| Activation | Mean final loss | Mean loss reduction |\n|---|---|---|\n"
    for act, row in conv_stats.iterrows():
        table += f"| `{act}` | {row['_final_loss']:.4f} | {row['_loss_drop']:.4f} |\n"
    p(table)

    fastest = conv_stats["_loss_drop"].idxmax()
    most_stable = conv_stats["_final_loss"].idxmin()
    p(
        f"`{fastest}` achieves the largest average loss reduction across epochs "
        f"(fastest convergence). `{most_stable}` reaches the lowest final training loss."
    )
    blank()

    # ------------------------------------------------------------------
    # Write file
    # ------------------------------------------------------------------
    dest = out_dir / "summary.md"
    dest.write_text("".join(lines), encoding="utf-8")
    logger.info("Saved: %s", dest)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(csv_path_arg: Optional[str] = None) -> int:
    """Load CSV, validate it, and generate all four plots.

    Parameters
    ----------
    csv_path_arg : str or None
        Path to the CSV file.  When ``None``, the latest result is located
        automatically.

    Returns
    -------
    int
        0 on success, non-zero on error.
    """
    if csv_path_arg:
        csv_path = Path(csv_path_arg)
    else:
        csv_path = find_latest_csv()
        if csv_path is None:
            logger.error(
                "No experiment_log.csv found. Run experiments first or provide a path."
            )
            return 1
        logger.info("Auto-detected CSV: %s", csv_path)

    if not csv_path.is_file():
        logger.error("File not found: %s", csv_path)
        return 1

    logger.info("Loading: %s", csv_path)
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        logger.error("Failed to read CSV: %s", exc)
        return 1

    try:
        validate_csv(df, csv_path)
    except ValueError as exc:
        logger.error(str(exc))
        return 1

    # Derive display columns
    df["activation"] = parse_json_column(df["activations"], "activations").apply(
        lambda x: "-".join(x) if x else "unknown"
    )
    df["arch"] = parse_json_column(df["hidden_layers"], "hidden_layers").apply(
        lambda x: str(x) if x else "unknown"
    )

    out_dir = csv_path.parent
    logger.info("Generating plots in: %s", out_dir)

    plot_accuracy_by_activation(df, out_dir)
    plot_accuracy_by_arch(df, out_dir)
    plot_loss_curves(df, out_dir)
    plot_test_accuracy_per_run(df, out_dir)
    summarize(df, out_dir)

    logger.info("Analysis complete.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze experiment results.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        help="Path to experiment_log.csv (auto-detected if omitted).",
    )
    args = parser.parse_args()
    sys.exit(main(args.csv_path))
