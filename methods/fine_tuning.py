"""Model 1: Sequential Fine-Tuning, with no replay or teacher."""
from losses.classification import classification_loss

METHOD_NAME = "Fine-Tuning"
OUTPUT_SLUG = "fine_tuning"


def training_samples(new_samples, *unused):
    return list(new_samples)


def compute_losses(logits, labels):
    ce = classification_loss(logits, labels)
    return {"total_loss": ce, "ce_loss": ce}
