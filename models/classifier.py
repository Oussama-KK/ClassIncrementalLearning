"""Linear classifier that preserves old class weight rows when expanded."""
from torch import nn
import torch


class ExpandableClassifier(nn.Module):
    def __init__(self, in_features: int = 512, num_classes: int = 13):
        super().__init__()
        self.layer = nn.Linear(in_features, num_classes)

    @property
    def out_features(self):
        return self.layer.out_features

    def expand(self, new_num_classes: int):
        old = self.layer
        if new_num_classes < old.out_features:
            raise ValueError("Cannot shrink classifier in an incremental stage")
        if new_num_classes == old.out_features:
            return
        new = nn.Linear(old.in_features, new_num_classes, device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight[:old.out_features].copy_(old.weight)
            new.bias[:old.out_features].copy_(old.bias)
        self.layer = new

    def forward(self, features):
        return self.layer(features)
