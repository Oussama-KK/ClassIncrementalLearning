from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(path):
    """Save one PNG only (no duplicate SVG output)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def _line_plot(df, x, columns, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for column, label in columns:
        ax.plot(df[x], df[column], marker="o", markersize=3, label=label)
    ax.set_title(title)
    ax.set_xlabel("Epoch" if x == "epoch" else "Task")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    ax.legend()
    if "Accuracy" in ylabel:
        ax.set_ylim(0, 100)
    save_figure(path)


def task_history_plots(history, out):
    """Plot only the epochs *within one task*; do not concatenate tasks."""
    out = Path(out)
    _line_plot(history, "epoch", [("train_loss", "Training"), ("val_loss", "Validation")],
               "Training and validation loss", "Loss", out / "loss_curve.png")
    _line_plot(history, "epoch", [("train_accuracy", "Training"), ("val_accuracy", "Validation")],
               "Training and validation accuracy", "Accuracy (%)", out / "accuracy_curve.png")


def incremental_accuracy_plot(task_metrics, path):
    """One value per task, evaluated on all classes encountered so far."""
    _line_plot(task_metrics, "task", [("test_accuracy", "Test accuracy")],
               "Incremental test accuracy (all seen classes)", "Accuracy (%)", path)
