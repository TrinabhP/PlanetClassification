import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from .data import DATA_DIR


def load_images(paths):
    """Load images into a uint8 tensor of shape (N, 3, 64, 64)."""
    arr = np.stack([np.asarray(Image.open(DATA_DIR / p).convert("RGB")) for p in paths])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def channel_stats(paths):
    """Per-channel mean/std in [0, 1] units. Compute on TRAIN only."""
    x = load_images(paths).float() / 255
    return x.mean(dim=(0, 2, 3)).tolist(), x.std(dim=(0, 2, 3)).tolist()


class EuroSATDataset(Dataset):
    def __init__(self, df, mean, std, augment=False, corrupt=None):
        self.x = load_images(df.path)
        self.y = torch.tensor(df.label.values, dtype=torch.long)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.augment = augment
        self.corrupt = corrupt


    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i].float() / 255
        if self.augment:                       # satellite images have no "up": flips are label-safe
            if torch.rand(1) < 0.5: x = x.flip(2)   # horizontal
            if torch.rand(1) < 0.5: x = x.flip(1)   # vertical

        if self.corrupt is not None:
            x = self.corrupt(x)
        return (x - self.mean) / self.std, self.y[i]