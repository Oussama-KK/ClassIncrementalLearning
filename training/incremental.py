"""Four GTSRB class-incremental methods; six common reporting metrics only.

Learning policies, dataset splits, class order, validation selection and checkpoint
selection are intentionally unchanged from the original project.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
from datetime import datetime, timezone
import argparse
import platform

import pandas as pd
import torch
import torchvision

from data.gtsrb import load_samples
from data.splits import load_or_create_split
from data.tasks import TaskStream, select_classes
from data.datasets import ImagePathDataset
from data.dataloaders import make_loader
from preprocessing.transforms import make_transforms
from models.network import CILNetwork
from memory.buffer import ReplayBuffer
from memory.sampler import ReplayBatchSampler
from methods.rehearsal_kd import make_teacher
from methods.all_seen import training_samples as cumulative_samples
from utils.seeds import seed_everything
from utils.device import select_device
from utils.logging import setup_logger
from utils.run_paths import experiment_directory
from training.checkpoints import atomic_save, load_checkpoint
from training.trainer import fit_task
from evaluation.evaluator import evaluate
from evaluation.plotting import task_history_plots, incremental_accuracy_plot
from evaluation.reports import save_csv, save_json

METHOD_LABELS = {
    "fine_tuning": "Fine-Tuning",
    "rehearsal": "Rehearsal",
    "rehearsal_kd": "Rehearsal + Knowledge Distillation",
    "all_seen": "All Seen",
}

# These are the only reported performance/timing measurements.
EPOCH_COLUMNS = ["task", "epoch", "train_loss", "train_accuracy", "val_loss",
                 "val_accuracy", "epoch_seconds"]
TASK_COLUMNS = ["task", "seen_classes", "test_accuracy"]


@dataclass
class ExperimentSettings:
    method: str
    seed: int = 42
    split_seed: int = 2026
    class_order_seed: int | None = None
    data_root: str = "datasets"
    output_root: str = "outputs"
    download: bool = True
    pretrained: bool = True
    device: str = "auto"
    image_size: int = 64
    batch_size: int = 64
    num_workers: int = 0
    epochs_initial: int = 50
    epochs_incremental: int = 30
    early_stopping_patience: int = 8
    backbone_lr: float = 0.001
    classifier_lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0001
    grad_clip: float = 5.0
    val_fraction: float = 0.15
    initial_classes: int = 13
    increment: int = 5
    memory_capacity: int = 430
    replay_fraction: float = 0.5
    kd_temperature: float = 2.0
    kd_weight: float = 1.0
    max_tasks: int | None = None


def add_standard_cli(parser: argparse.ArgumentParser):
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs-initial", type=int, default=None)
    parser.add_argument("--epochs-incremental", type=int, default=None)
    parser.add_argument("--max-tasks", type=int, default=None,
                        help="Run first N tasks only (e.g. --max-tasks 2 for smoke test)")
    parser.add_argument("--class-order-seed", type=int, default=None,
                        help="Optional seeded class permutation instead of original ID order")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Disable ImageNet pretrained weights (for offline smoke testing)")
    parser.add_argument("--no-download", action="store_true",
                        help="Require an already downloaded GTSRB dataset")
    return parser


def override_settings(settings, args):
    for field in ("seed", "device", "data_root", "output_root", "batch_size", "num_workers",
                  "epochs_initial", "epochs_incremental", "max_tasks", "class_order_seed"):
        value = getattr(args, field, None)
        if value is not None:
            setattr(settings, field, value)
    if getattr(args, "no_pretrained", False):
        settings.pretrained = False
    if getattr(args, "no_download", False):
        settings.download = False
    return settings


def run_experiment(settings: ExperimentSettings):
    with experiment_directory(settings) as paths:
        if (paths / "completed").is_file():
            print(f"Reusing finished {METHOD_LABELS[settings.method]} run: {paths}")
            return paths
        return _train(settings, paths)


def _train(settings, paths):
    if settings.method not in METHOD_LABELS:
        raise ValueError(f"Invalid method: {settings.method}")
    if settings.batch_size < 2 or (settings.max_tasks is not None and settings.max_tasks < 1):
        raise ValueError("Invalid batch size or maximum task count")
    seed_everything(settings.seed)
    device = select_device(settings.device)
    logger = setup_logger(paths / "logs" / "training.log")
    logger.info("Starting %s on device %s", METHOD_LABELS[settings.method], device)
    logger.info("Run directory: %s", paths.resolve())

    train_all = load_samples(settings.data_root, "train", settings.download)
    test_all = load_samples(settings.data_root, "test", settings.download)
    split_file = Path(settings.data_root) / f"split_seed_{settings.split_seed}.json"
    train_base, val_base, signature = load_or_create_split(
        train_all, split_file, settings.val_fraction, settings.split_seed
    )
    stream = TaskStream(initial_classes=settings.initial_classes, increment=settings.increment,
                        class_order_seed=settings.class_order_seed)
    order = stream.class_order
    mapper = stream.label_to_index
    seed_everything(settings.seed)  # Downloads and dataset splitting must not change model RNG.
    train_transform = make_transforms(settings.image_size, train=True)
    eval_transform = make_transforms(settings.image_size, train=False)
    memory = (ReplayBuffer(settings.memory_capacity, settings.seed)
              if settings.method in ("rehearsal", "rehearsal_kd") else None)
    model = None
    epoch_rows = []
    task_rows = []
    planned_tasks = len(stream)
    total_tasks = min(planned_tasks, settings.max_tasks or planned_tasks)
    summary = {
        "method": METHOD_LABELS[settings.method],
        "method_slug": settings.method,
        "seed": settings.seed,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": asdict(settings),
        "dataset_signature": signature,
        "class_order": list(order),
        "planned_tasks": planned_tasks,
        "completed_tasks": 0,
        "final_seen_classes": 0,
        "final_test_accuracy": None,
        "complete": False,
        "validation_scope": ("all_seen" if settings.method == "all_seen" else "current_task"),
        "device": str(device),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "python_version": platform.python_version(),
    }
    latest = paths / "checkpoints" / "latest.pt"
    resume = load_checkpoint(latest) if latest.exists() else None
    first_stage = 0
    if resume is not None:
        saved = resume["context"]
        if saved["signature"] != signature or saved["order"] != list(order):
            raise RuntimeError("Dataset or class order differs from the saved run.")
        first_stage = resume["stage"]
        if memory is not None:
            memory.load_state_dict(saved["memory"])
        epoch_rows = list(saved["previous_epochs"])
        task_rows = list(saved["previous_tasks"])
        summary = dict(saved["summary"])
        task_name = list(stream)[first_stage].name
        epoch_rows.extend({"task": task_name, **row} for row in resume["history"])
    save_json(summary, paths / "summary.json")
    save_csv(epoch_rows, paths / "epoch_metrics.csv", EPOCH_COLUMNS)
    save_csv(task_rows, paths / "task_metrics.csv", TASK_COLUMNS)

    for task in list(stream)[first_stage:total_tasks]:
        logger.info("=== %s: new original classes %s, known total %d ===",
                    task.name, task.new_classes, len(task.seen_classes))
        current_train = select_classes(train_base, task.new_classes)
        current_val = select_classes(val_base, task.new_classes)
        teacher = None
        old_count = len(task.seen_classes) - len(task.new_classes)

        if settings.method == "all_seen":
            # Fresh ImageNet initialization at every stage; train on all seen data.
            seed_everything(settings.seed)
            model = CILNetwork(len(task.seen_classes), settings.pretrained and resume is None).to(device)
            train_samples = cumulative_samples(train_base, task.seen_classes)
            select_val = select_classes(val_base, task.seen_classes)
            replay_samples = []
        else:
            if model is None:
                model = CILNetwork(len(task.seen_classes), settings.pretrained and resume is None).to(device)
            else:
                if settings.method == "rehearsal_kd":
                    teacher = make_teacher(model).to(device)
                model.expand_classifier(len(task.seen_classes))
            replay_samples = memory.samples() if memory is not None else []
            train_samples = current_train + replay_samples
            # Original protocol: incremental models select checkpoints using only
            # validation examples from the *current task*, not all seen classes.
            select_val = current_val

        if resume is not None and saved["teacher"] is not None:
            teacher = CILNetwork(old_count, pretrained=False).to(device)
            teacher.load_state_dict(saved["teacher"])
            teacher.requires_grad_(False).eval()

        # History and replay memory at task entry stay fixed throughout the task.
        context = {
            "signature": signature, "order": list(order), "summary": dict(summary),
            "previous_epochs": [row for row in epoch_rows if row["task"] != task.name],
            "previous_tasks": list(task_rows),
            "memory": memory.state_dict() if memory is not None else None,
            "teacher": teacher.state_dict() if teacher is not None else None,
        }
        train_dataset = ImagePathDataset(train_samples, mapper, train_transform)
        batch_sampler = None
        if replay_samples and settings.method in ("rehearsal", "rehearsal_kd"):
            batch_sampler = ReplayBatchSampler(
                len(current_train), len(replay_samples), settings.batch_size,
                settings.replay_fraction, settings.seed + task.index * 67
            )
        train_loader = make_loader(train_dataset, settings.batch_size,
                                   shuffle=batch_sampler is None,
                                   num_workers=settings.num_workers,
                                   seed=settings.seed + task.index,
                                   batch_sampler=batch_sampler)
        validation_loader = make_loader(
            ImagePathDataset(select_val, mapper, eval_transform), settings.batch_size,
            num_workers=settings.num_workers, seed=settings.seed
        )
        task_dir = paths / "tasks" / task.name
        task_dir.mkdir(parents=True, exist_ok=True)

        def record_epoch(row):
            # Save once per epoch, so Colab users retain metrics for completed epochs.
            epoch_rows.append({"task": task.name, **row})
            save_csv(epoch_rows, paths / "epoch_metrics.csv", EPOCH_COLUMNS)

        result = fit_task(
            model, train_loader, validation_loader, device, settings, task.index,
            METHOD_LABELS[settings.method], paths / "checkpoints" / f"{task.name}.pth",
            order, logger, teacher, old_count, on_epoch=record_epoch,
            resume=resume, context=context
        )
        resume = None
        saved = None
        history = pd.DataFrame(result["history"])
        task_history_plots(history, task_dir)

        # Test ONLY after the task. Always use the official test images of ALL
        # classes learned so far, regardless of training / validation policy.
        seen_test = select_classes(test_all, task.seen_classes)
        test_loader = make_loader(
            ImagePathDataset(seen_test, mapper, eval_transform), settings.batch_size,
            num_workers=settings.num_workers, seed=settings.seed
        )
        test_accuracy = evaluate(model, test_loader, device)
        task_rows.append({"task": task.name,
                          "seen_classes": len(task.seen_classes),
                          "test_accuracy": test_accuracy})
        save_csv(task_rows, paths / "task_metrics.csv", TASK_COLUMNS)
        incremental_accuracy_plot(pd.DataFrame(task_rows), paths / "plots" / "incremental_test_accuracy.png")

        if memory is not None:
            memory.update(current_train, task.seen_classes)
            # Memory *state* is essential to reconstruct/restart replay training.
            # It is not a separate statistical report.
            atomic_save(memory.state_dict(), paths / "checkpoints" / f"{task.name}_memory.pth")

        summary.update(completed_tasks=task.index + 1,
                       final_seen_classes=len(task.seen_classes),
                       final_test_accuracy=test_accuracy,
                       complete=(task.index + 1 == planned_tasks))
        save_json(summary, paths / "summary.json")
        logger.info("%s complete | classes tested %d | test accuracy %.2f%%",
                    task.name, len(task.seen_classes), test_accuracy)

    (paths / "completed").touch()
    logger.info("Finished %s | seen classes %d | test accuracy %.2f%% | output %s",
                METHOD_LABELS[settings.method], summary["final_seen_classes"],
                summary["final_test_accuracy"], paths)
    return paths
