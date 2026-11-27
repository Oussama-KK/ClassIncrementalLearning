from PIL import Image
from torch.utils.data import Dataset


class ImagePathDataset(Dataset):
    def __init__(self, samples, label_to_index, transform):
        self.samples = list(samples)
        self.label_to_index = label_to_index
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, original_label = self.samples[idx]
        with Image.open(path) as image:
            image = image.convert("RGB")
            x = self.transform(image) if self.transform else image.copy()
        return x, self.label_to_index[original_label]
