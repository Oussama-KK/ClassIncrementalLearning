"""Model 4: Reinitialize and train on all classes seen to date."""
from losses.classification import classification_loss

METHOD_NAME = "All Seen"
OUTPUT_SLUG = "all_seen"


def training_samples(all_train_samples, seen_classes):
    labels = set(seen_classes)
    return [(path, label) for path, label in all_train_samples if label in labels]


def compute_losses(logits, labels):
    ce = classification_loss(logits, labels)
    return {"total_loss": ce, "ce_loss": ce}
