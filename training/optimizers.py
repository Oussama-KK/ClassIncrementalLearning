"""Shared SGD and cosine learning-rate scheduling."""
import torch


def make_optimizer(model, backbone_lr=0.001, classifier_lr=0.01, momentum=0.9, weight_decay=0.0001):
    return torch.optim.SGD([
        {"params": model.backbone.parameters(), "lr": backbone_lr},
        {"params": model.classifier.parameters(), "lr": classifier_lr},
    ], momentum=momentum, weight_decay=weight_decay)


def make_scheduler(optimizer, epochs):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1,epochs))
