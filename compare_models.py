"""Compare ONLY test accuracy on all seen classes from saved compatible runs.

This script neither loads model checkpoints nor downloads datasets nor retrains.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import uuid

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluation.plotting import save_figure

MODEL_SLUGS = ("fine_tuning", "rehearsal", "rehearsal_kd", "all_seen")
MODEL_NAMES = {
    "fine_tuning": "Fine-Tuning",
    "rehearsal": "Rehearsal",
    "rehearsal_kd": "Rehearsal + Knowledge Distillation",
    "all_seen": "All Seen",
}
COMPARISON_COLUMNS = ("method", "seed", "run_id", "task", "seen_classes", "test_accuracy")


def collect_saved_runs(output_root, include_partial=False):
    """Read matching experiments only (same split, class order and task coverage)."""
    root = Path(output_root)
    curves = []
    reference_key = None
    for slug in MODEL_SLUGS:
        for summary_file in sorted((root / slug).glob("run_*/summary.json")):
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            if not summary.get("complete", False) and not include_partial:
                continue
            if not summary.get("completed_tasks"):
                continue
            run_dir = summary_file.parent
            key = (tuple(summary["class_order"]), summary["dataset_signature"],
                   summary["parameters"]["split_seed"],
                   summary["completed_tasks"], summary["final_seen_classes"])
            if reference_key is None:
                reference_key = key
            if key != reference_key:
                print(f"Skipping incomparable run (split/order/completion differs): {run_dir}")
                continue
            task_file = run_dir / "task_metrics.csv"
            if not task_file.is_file():
                print(f"Skipping run without task metrics: {run_dir}")
                continue
            curve = pd.read_csv(task_file)
            if list(curve.columns) != ["task", "seen_classes", "test_accuracy"]:
                print(f"Skipping run with unsupported metrics schema: {run_dir}")
                continue
            if len(curve) != summary["completed_tasks"]:
                print(f"Skipping run with incomplete task metrics: {run_dir}")
                continue
            curve.insert(0, "method", MODEL_NAMES[slug])
            curve.insert(1, "seed", summary["seed"])
            curve.insert(2, "run_id", run_dir.name)
            curves.append(curve[list(COMPARISON_COLUMNS)])
    return pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=COMPARISON_COLUMNS)


def compare(output_root="outputs", include_partial=False):
    results = collect_saved_runs(output_root, include_partial)
    if results.empty:
        raise RuntimeError("No compatible saved runs found. Train models first; "
                           "use --include-partial for short smoke runs.")
    out = (Path(output_root) / "comparisons" /
           ("comparison_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            + "_" + uuid.uuid4().hex[:6]))
    out.mkdir(parents=True, exist_ok=False)
    results.to_csv(out / "comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    for method, subset in results.groupby("method", sort=False):
        # Mean over seeds for the same method and task; no extra metrics reported.
        means = subset.groupby("task", sort=False)["test_accuracy"].mean()
        ax.plot(means.index, means.values, marker="o", label=method)
    ax.set_xlabel("Task")
    ax.set_ylabel("Test accuracy on all seen classes (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Class-incremental test accuracy: model comparison")
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(out / "incremental_comparison.png")
    print("Comparison saved to:", out.resolve())
    return out


def main():
    parser = argparse.ArgumentParser(description="Compare saved CIL task test accuracies")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--include-partial", action="store_true")
    args = parser.parse_args()
    compare(args.output_root, args.include_partial)


if __name__ == "__main__":
    main()
