"""Task training, epoch metrics, early stopping and checkpoint selection."""
import copy
import time
import torch
import torch.nn.functional as F
from .optimizers import make_optimizer, make_scheduler
from .checkpoints import atomic_save, restore_rng, rng_state, save_checkpoint


def train_one_epoch(model, loader, optimizer, device, method, teacher=None,
                    old_count=0, kd_temperature=2.0, kd_weight=1.0, grad_clip=5.0):
    model.train()
    loss_sum = 0.0
    correct, samples = 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        if teacher is not None:
            from methods.rehearsal_kd import compute_losses
            # CE and KD still contribute to optimization. Only the combined loss
            # is reported; no separate method-specific diagnostic is created.
            loss = compute_losses(logits, targets, images, teacher, old_count,
                                  kd_temperature, kd_weight)["total_loss"]
        else:
            from losses.classification import classification_loss
            loss = classification_loss(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        batch_size = targets.size(0)
        samples += batch_size
        correct += int((logits.argmax(1) == targets).sum().item())
        loss_sum += float(loss.detach()) * batch_size
    if samples == 0:
        raise ValueError("Cannot train with an empty DataLoader")
    return {"train_loss": loss_sum / samples,
            "train_accuracy": 100.0 * correct / samples}


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss, correct, samples = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
        correct += int((logits.argmax(1) == targets).sum().item())
        samples += targets.numel()
    if samples == 0:
        raise ValueError("Empty validation set")
    return {"val_loss": total_loss / samples,
            "val_accuracy": 100.0 * correct / samples}


def training_best_weights(latest, model, method, class_order):
    return {
        "model_state": latest["model_state"], "stage": latest["stage"],
        "best_epoch": latest["epoch"], "train_loss": latest["history"][-1]["train_loss"],
        "method": method, "class_order": list(class_order),
        "num_classes": model.classifier.out_features,
    }


def fit_task(model, train_loader, val_loader, device, settings, stage, method, out_checkpoint,
             class_order, logger, teacher=None, old_count=0, on_epoch=None, resume=None, context=None):
    """Call `on_epoch` after each epoch to persist the six-metric reporting data."""
    optimizer = make_optimizer(model, settings.backbone_lr, settings.classifier_lr,
                               settings.momentum, settings.weight_decay)
    limit = settings.epochs_initial if stage == 0 else settings.epochs_incremental
    scheduler = make_scheduler(optimizer, limit)
    history = []
    best_val, best_epoch, patience = float("inf"), -1, 0
    latest_path = out_checkpoint.parent / "latest.pt"
    best_path = out_checkpoint.parent / "best.pt"
    best = None
    training_best_epoch, training_best_loss = 0, float("inf")
    if resume is not None:
        model.load_state_dict(resume["model_state"])
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])
        train_loader.generator.set_state(resume["train_generator"])
        val_loader.generator.set_state(resume["val_generator"])
        restore_rng(resume["rng_state"])
        history, patience, best = resume["history"], resume["patience"], resume["best"]
        best_val, best_epoch = best["val_loss"], best["best_epoch"]
        training_best_epoch = resume["training_best_epoch"]
        training_best_loss = history[training_best_epoch - 1]["train_loss"]
        if training_best_epoch == resume["epoch"]:
            atomic_save(training_best_weights(resume, model, method, class_order), best_path)
        logger.info("Resuming task %d after epoch %d", stage, len(history))
    for epoch in range(len(history) + 1, limit + 1):
        if patience >= settings.early_stopping_patience and history:
            break
        start = time.perf_counter()
        sampler = getattr(train_loader, "batch_sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        tr = train_one_epoch(model, train_loader, optimizer, device, method, teacher,
                             old_count, settings.kd_temperature, settings.kd_weight, settings.grad_clip)
        val = validate(model, val_loader, device)
        elapsed = time.perf_counter() - start
        row = {"epoch": epoch, **tr, **val, "epoch_seconds": elapsed}
        history.append(row)
        logger.info("T%d epoch %d/%d | train_loss %.4f | val_loss %.4f | train_acc %.2f%% | val_acc %.2f%%",
                    stage, epoch, limit, row["train_loss"], row["val_loss"],
                    row["train_accuracy"], row["val_accuracy"])
        if val["val_loss"] < best_val - 1e-6:
            best_val = val["val_loss"]
            best_epoch = epoch
            patience = 0
            best = copy.deepcopy({
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "val_loss": best_val, "stage": stage,
                "method": method, "class_order": list(class_order), "best_epoch": best_epoch,
                "num_classes": model.classifier.out_features, "rng_state": rng_state(),
            })
        else:
            patience += 1
        scheduler.step()
        # Commit the resumable state first. It can repair best.pt after an interrupted write.
        if epoch == 1 or row["train_loss"] < training_best_loss:
            training_best_epoch, training_best_loss = epoch, row["train_loss"]
        latest = {
            "training_best_epoch": training_best_epoch, "stage": stage, "epoch": epoch, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "rng_state": rng_state(), "train_generator": train_loader.generator.get_state(),
            "val_generator": val_loader.generator.get_state(), "best": best,
            "patience": patience, "history": history, "context": context,
        }
        atomic_save(latest, latest_path)
        if epoch == training_best_epoch:
            atomic_save(training_best_weights(latest, model, method, class_order), best_path)
        del latest
        if on_epoch is not None:
            on_epoch(row)
        if patience >= settings.early_stopping_patience:
            logger.info("T%d early stopping at epoch %d; selected best epoch %d",
                        stage, epoch, best_epoch)
            break
    model.load_state_dict(best["model_state"])
    optimizer.load_state_dict(best["optimizer_state"])
    scheduler.load_state_dict(best["scheduler_state"])
    save_checkpoint(out_checkpoint, model, optimizer, scheduler, stage, best_epoch, best_val,
                    method, class_order, extra={"used_epochs": len(history)})
    return {"history": history}
