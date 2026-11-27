import torch
from .metrics import accuracy_percent


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Return test accuracy as a percentage, without updating the model."""
    model.eval()
    correct = total = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        predicted = model(images).argmax(dim=1)
        correct += int((predicted == targets).sum().item())
        total += targets.numel()
    return accuracy_percent(correct, total)
