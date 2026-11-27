"""ImageNet ResNet-18 features with a 512-dimensional representation."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_backbone(pretrained=True):
    try:
        net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    except Exception as exc:
        if pretrained:
            raise RuntimeError("Could not load pretrained ResNet-18 weights; connect to the internet once, "
                               "or run the training script with --no-pretrained") from exc
        raise
    net.fc = nn.Identity()
    return net
