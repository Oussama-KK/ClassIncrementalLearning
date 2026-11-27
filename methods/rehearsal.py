"""Model 2: Current-task examples plus a strictly bounded replay memory."""
from losses.classification import classification_loss

METHOD_NAME = "Rehearsal"
OUTPUT_SLUG = "rehearsal"


def training_samples(new_samples, memory_samples):
    return list(new_samples) + list(memory_samples)


def compute_losses(logits, labels):
    ce = classification_loss(logits, labels)
    return {"total_loss": ce, "ce_loss": ce}
