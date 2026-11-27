"""Choose training device with actionable errors."""
import torch


def select_device(choice="auto"):
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA GPU is available. Use --device cpu or --device auto")
    if choice not in ("cpu", "cuda"):
        raise ValueError(f"Unknown device: {choice}")
    return torch.device(choice)
