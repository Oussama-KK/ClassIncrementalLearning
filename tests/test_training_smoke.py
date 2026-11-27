"""Offline synthetic-data end-to-end test for the six-metric output contract."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from models.classifier import ExpandableClassifier
from training import incremental as engine
from evaluation.evaluator import evaluate as actual_evaluate
from compare_models import compare, collect_saved_runs


class TinyNetwork(nn.Module):
    def __init__(self, num_classes=2, pretrained=False, freeze_bn_stats=True):
        super().__init__()
        self.backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 512), nn.ReLU())
        self.classifier = ExpandableClassifier(512, num_classes)

    def forward(self, x):
        return self.classifier(self.backbone(x))

    def expand_classifier(self, n):
        self.classifier.expand(n)


def test_full_pipeline_without_download(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "CILNetwork", TinyNetwork)
    train_samples = []
    test_samples = []
    for cls in range(4):
        for track in range(3):
            for frame in range(2):
                p = tmp_path / "fake" / f"{cls:05d}_{track:05d}_{frame:05d}.png"
                p.parent.mkdir(exist_ok=True, parents=True)
                Image.fromarray(np.full((12, 12, 3), cls * 55 + frame, dtype=np.uint8)).save(p)
                train_samples.append((str(p), cls))
        p = tmp_path / "fake_test" / f"{cls:05d}_test.png"
        p.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(np.full((12, 12, 3), cls * 55, dtype=np.uint8)).save(p)
        test_samples.append((str(p), cls))

    monkeypatch.setattr(engine, "load_samples", lambda root, split, download:
                        train_samples if split == "train" else test_samples)

    # Check exact classes evaluated after each task, not just the newest classes.
    evaluation_class_sets = []

    def track_evaluation(model, loader, device):
        evaluation_class_sets.append({label for _, label in loader.dataset.samples})
        return actual_evaluate(model, loader, device)

    monkeypatch.setattr(engine, "evaluate", track_evaluation)

    # Guard the original method-specific train/validation class scopes.
    observed_loaders = []
    original_fit = engine.fit_task

    def track_fit(*args, **kwargs):
        train_loader, val_loader = args[1], args[2]
        settings, stage = args[4], args[5]
        observed_loaders.append((settings.method, stage,
                                 {label for _, label in train_loader.dataset.samples},
                                 {label for _, label in val_loader.dataset.samples}))
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(engine, "fit_task", track_fit)
    for method in ("fine_tuning", "rehearsal", "rehearsal_kd", "all_seen"):
        settings = engine.ExperimentSettings(
            method=method, seed=42, data_root=str(tmp_path / "data"),
            output_root=str(tmp_path / "outputs"), pretrained=False,
            image_size=8, initial_classes=2, increment=2, max_tasks=2,
            epochs_initial=1, epochs_incremental=1,
            batch_size=4, memory_capacity=8, num_workers=0,
        )
        path = engine.run_experiment(settings)
        assert (path / "summary.json").is_file()
        assert (path / "checkpoints" / "t1.pth").is_file()
        assert (path / "plots" / "incremental_test_accuracy.png").is_file()
        assert (path / "tasks" / "t0" / "loss_curve.png").is_file()
        assert (path / "tasks" / "t0" / "accuracy_curve.png").is_file()
        assert (path / "tasks" / "t1" / "loss_curve.png").is_file()
        assert (path / "tasks" / "t1" / "accuracy_curve.png").is_file()
        if method in ("rehearsal", "rehearsal_kd"):
            assert (path / "checkpoints" / "t1_memory.pth").exists()

        epochs = pd.read_csv(path / "epoch_metrics.csv")
        tasks = pd.read_csv(path / "task_metrics.csv")
        assert list(epochs.columns) == engine.EPOCH_COLUMNS
        assert list(tasks.columns) == engine.TASK_COLUMNS
        assert list(epochs["task"]) == ["t0", "t1"]
        assert list(tasks["seen_classes"]) == [2, 4]
        assert len(epochs) == len(tasks) == 2
        assert all(0 <= acc <= 100 for acc in tasks["test_accuracy"])
        assert list(path.rglob("*.csv")) and len(list(path.rglob("*.csv"))) == 2
        assert len(list(path.rglob("*.png"))) == 5
        assert not list(path.rglob("*.svg"))
        assert len(list(path.rglob("*.json"))) == 1
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        assert summary["final_seen_classes"] == 4
        assert summary["final_test_accuracy"] == tasks.iloc[-1]["test_accuracy"]
        assert not summary["complete"]
    assert evaluation_class_sets == [{0, 1}, {0, 1, 2, 3}] * 4
    by_method_stage = {(method, stage): (train, val)
                       for method, stage, train, val in observed_loaders}
    assert by_method_stage[("fine_tuning", 1)] == ({2, 3}, {2, 3})
    assert by_method_stage[("rehearsal", 1)] == ({0, 1, 2, 3}, {2, 3})
    assert by_method_stage[("rehearsal_kd", 1)] == ({0, 1, 2, 3}, {2, 3})
    assert by_method_stage[("all_seen", 1)] == ({0, 1, 2, 3}, {0, 1, 2, 3})

    comparison = compare(str(tmp_path / "outputs"), include_partial=True)
    assert (comparison / "comparison.csv").exists()
    assert (comparison / "incremental_comparison.png").exists()
    assert len(list(comparison.iterdir())) == 2
    compared = pd.read_csv(comparison / "comparison.csv")
    assert len(compared) == 8  # Four methods x two tasks.
    assert list(compared.columns) == list(__import__("compare_models").COMPARISON_COLUMNS)
    assert len(collect_saved_runs(str(tmp_path / "outputs"))) == 0  # Incomplete runs excluded.
