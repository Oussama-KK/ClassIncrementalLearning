"""Save stage checkpoints with model/optimizer/scheduler/RNG snapshots."""
from pathlib import Path
import random
import numpy as np
import torch


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def save_checkpoint(path, model, optimizer, scheduler, stage, best_epoch, val_loss,
                    method, class_order, extra=None):
    atomic_save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                 "scheduler_state": scheduler.state_dict(), "rng_state": rng_state(),
                 "stage": stage, "best_epoch": best_epoch, "val_loss": val_loss,
                 "num_classes": model.classifier.out_features, "method": method,
                 "class_order": list(class_order), "extra": extra or {}}, path)


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def load_checkpoint(path, map_location="cpu"):
    # Explicitly load only trusted checkpoint files; includes RNG objects and metadata.
    return torch.load(path, map_location=map_location, weights_only=False)
