"""GTSRB transformations, shared by all four methods."""
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_transforms(image_size: int = 64, train: bool = True):
    operations = [transforms.Resize((image_size, image_size))]
    if train:
        # Horizontal flips are intentionally excluded: they change road sign meaning.
        operations += [
            transforms.RandomRotation(10, fill=(128, 128, 128)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        ]
    operations += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(operations)
