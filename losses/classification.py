import torch.nn.functional as F


def classification_loss(logits, targets):
    return F.cross_entropy(logits, targets)
