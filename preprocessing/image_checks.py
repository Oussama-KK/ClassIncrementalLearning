"""Input validation helpers."""
import torch


def check_image_batch(images: torch.Tensor, size: int = 64) -> None:
    expected = (3, size, size)
    if images.ndim != 4 or tuple(images.shape[1:]) != expected:
        raise ValueError(f"Expected BCHW images of shape (B, {expected}), got {tuple(images.shape)}")
    if not torch.isfinite(images).all():
        raise ValueError("Batch contains NaN or infinite pixel values")
