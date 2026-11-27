"""Interrupted runs follow the same learning trajectory as uninterrupted runs."""
from dataclasses import replace

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from test_training_smoke import TinyNetwork
from training import incremental, trainer
from training.checkpoints import load_checkpoint


@pytest.mark.parametrize("method", ["fine_tuning", "all_seen", "rehearsal", "rehearsal_kd"])
def test_resumes_second_task_without_repeating_epochs(tmp_path, monkeypatch, method):
    monkeypatch.setattr(incremental, "CILNetwork", TinyNetwork)
    samples = []
    generator = np.random.default_rng(0)
    for label in range(4):
        for track in range(5):
            image = tmp_path / f"{label:05}_{track:05}_00000.png"
            Image.fromarray(generator.integers(0, 256, (10, 10, 3), dtype=np.uint8)).save(image)
            samples.append((str(image), label))
    monkeypatch.setattr(incremental, "load_samples", lambda *args: samples)
    settings = incremental.ExperimentSettings(
        method, data_root=str(tmp_path / "data"), output_root=str(tmp_path / "control"),
        pretrained=False, device="cpu", batch_size=4, image_size=8, initial_classes=2,
        increment=2, max_tasks=2, epochs_initial=2, epochs_incremental=3,
    )
    control = incremental.run_experiment(settings)
    interrupted = replace(settings, output_root=str(tmp_path / "interrupted"))
    write = trainer.atomic_save

    def stop_after_commit(payload, path):
        write(payload, path)
        if path.name == "latest.pt" and (payload["stage"], payload["epoch"]) == (1, 1):
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "atomic_save", stop_after_commit)
        with pytest.raises(KeyboardInterrupt):
            incremental.run_experiment(interrupted)

    epochs_run = []
    train_epoch = trainer.train_one_epoch

    def count_epoch(*args, **kwargs):
        epochs_run.append(1)
        return train_epoch(*args, **kwargs)

    monkeypatch.setattr(trainer, "train_one_epoch", count_epoch)
    recovered = incremental.run_experiment(interrupted)
    assert len(epochs_run) == 2
    assert incremental.run_experiment(interrupted) == recovered
    assert len(epochs_run) == 2
    for name in ("latest.pt", "best.pt", "t1.pth"):
        expected = load_checkpoint(control / "checkpoints" / name)
        actual = load_checkpoint(recovered / "checkpoints" / name)
        for key, tensor in expected["model_state"].items():
            assert torch.equal(actual["model_state"][key], tensor)
    for name in ("task_metrics.csv", "epoch_metrics.csv"):
        left, right = (pd.read_csv(p / name).drop(columns="epoch_seconds", errors="ignore")
                       for p in (control, recovered))
        pd.testing.assert_frame_equal(left, right, check_exact=True)
    final_task = pd.read_csv(recovered / "epoch_metrics.csv").query("task == 't1'")
    minimum = final_task.loc[final_task.train_loss.idxmin()]
    assert load_checkpoint(recovered / "checkpoints" / "best.pt")["best_epoch"] == minimum.epoch
