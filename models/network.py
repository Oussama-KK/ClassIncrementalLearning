"""Model shared by the three CIL methods and the All Seen reference."""
from torch import nn
from .resnet import build_backbone
from .classifier import ExpandableClassifier


class CILNetwork(nn.Module):
    def __init__(self, num_classes=13, pretrained=True, freeze_bn_stats=True):
        super().__init__()
        self.backbone = build_backbone(pretrained=pretrained)
        self.classifier = ExpandableClassifier(512, num_classes)
        self.freeze_bn_stats = freeze_bn_stats

    def forward(self, images):
        features = self.backbone(images)
        return self.classifier(features)

    def expand_classifier(self, num_classes):
        self.classifier.expand(num_classes)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_bn_stats:
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()  # affine weight/bias can still have gradients
        return self
