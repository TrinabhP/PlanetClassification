import numpy as np
import torch
import torch.nn.functional as F
from .data import DATA_DIR
from .datasets import load_images

# DINOv2 was pretrained with ImageNet normalization, so use ITS stats, not EuroSAT's
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
EMB_DIR = DATA_DIR / "embeddings"   # inside data/, so it's gitignored


def load_dinov2(name="dinov2_vits14"):
    return torch.hub.load("facebookresearch/dinov2", name, trust_repo=True).eval()


@torch.no_grad()
def embed(model, paths, device, batch_size=128, size=224):
    """64x64 images -> upsampled to 224 (DINOv2 uses 14px patches) -> CLS embedding."""
    imgs = load_images(paths)
    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    out = []
    for i in range(0, len(imgs), batch_size):
        x = imgs[i:i + batch_size].to(device).float() / 255
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
        out.append(model((x - mean) / std).cpu())
    return torch.cat(out).numpy()

@torch.no_grad()
def embed_images(model, imgs, device, batch_size=128, size=224):
    """Same as embed(), but takes a float tensor (N, 3, H, W) in [0, 1], e.g. corrupted images."""
    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    out = []
    for i in range(0, len(imgs), batch_size):
        x = imgs[i:i + batch_size].to(device)
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
        out.append(model((x - mean) / std).cpu())
    return torch.cat(out).numpy()


def cached_embeddings(model_name, split_name, paths, device):
    """Compute once, then load from disk. Refuses to load if the image list changed."""
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    f = EMB_DIR / f"{model_name}_{split_name}.npz"
    paths = list(paths)
    if f.exists():
        d = np.load(f)
        assert list(d["paths"]) == paths, f"{f.name} was built from a different image list"
        return d["X"]
    model = load_dinov2(model_name).to(device)
    X = embed(model, paths, device)
    np.savez(f, X=X, paths=np.array(paths))
    return X