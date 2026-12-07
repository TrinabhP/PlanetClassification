import time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

from .data import ROOT, get_train
from .datasets import load_images
from .models import SmallCNN, FineTuneResNet18
from .embeddings import load_dinov2, embed_images, cached_embeddings
from .corruptions import SEVERITIES, get_corruption

MODEL_DIR = ROOT / "models"
NN_MODELS = {"small_cnn": SmallCNN, "resnet18_finetune": FineTuneResNet18}


def conditions():
    yield "clean", 0, None
    for name in SEVERITIES:
        for level in (1, 2, 3):
            yield name, level, get_corruption(name, level)


def hist_from_images(imgs, bins=8):
    """Float (N,3,H,W) in [0,1] -> identical features to features.color_hist on the same pixels."""
    a = (imgs * 255).round().clamp(0, 255).numpy()
    n_pix = a.shape[2] * a.shape[3]
    return np.stack([np.concatenate([np.histogram(img[ch], bins=bins, range=(0, 256))[0] for ch in range(3)]) / n_pix
                     for img in a])


@torch.no_grad()
def predict_nn(model, imgs, mean, std, device, batch_size=512):
    mean = torch.tensor(mean).view(1, 3, 1, 1).to(device)
    std = torch.tensor(std).view(1, 3, 1, 1).to(device)
    preds = [model(((imgs[i:i + batch_size].to(device)) - mean) / std).argmax(1).cpu()
             for i in range(0, len(imgs), batch_size)]
    return torch.cat(preds).numpy()


def stress_eval(df, device, budgets=("10", "all"), seeds=(0, 1, 2)):
    """Evaluate all four model types on df (val now, test at the freeze) under every corruption."""
    y = df.label.values
    clean = load_images(df.path).float() / 255

    # --- Feature models: refit on clean TRAIN features (deterministic, identical to Phases 2-3)
    train_all = get_train()
    H_tr = hist_from_images(load_images(train_all.path).float() / 255)
    E_tr = cached_embeddings("dinov2_vits14", "train", train_all.path, device)
    row_of = {p: i for i, p in enumerate(train_all.path)}
    feat_models = {}
    for budget in budgets:
        for seed in seeds:
            sub = train_all if budget == "all" else get_train(seed, int(budget))
            ii = [row_of[p] for p in sub.path]
            feat_models[("hist_lr", budget, seed)] = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)).fit(H_tr[ii], sub.label.values)
            feat_models[("dinov2_linear_probe", budget, seed)] = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed)).fit(E_tr[ii], sub.label.values)

    # --- Neural nets: load frozen checkpoints once
    nets = {}
    for name, make in NN_MODELS.items():
        for budget in budgets:
            for seed in seeds:
                c = torch.load(MODEL_DIR / f"{name}_b{budget}_s{seed}.pt", weights_only=False)
                m = make(); m.load_state_dict(c["state_dict"]); m.to(device).eval()
                nets[(name, budget, seed)] = (m, c["mean"], c["std"])

    dino = load_dinov2().to(device)
    rows = []
    clean_preds = {}
    for corruption, level, fn in conditions():
        t = time.time()
        x = clean if fn is None else fn(clean)
        H, E = hist_from_images(x), embed_images(dino, x, device)
        for (name, budget, seed), m in feat_models.items():
            pred = m.predict(H if name == "hist_lr" else E)
            if corruption == "clean":
                clean_preds[(name, budget, seed)] = pred
            rows.append({"model": name, "budget": budget, "seed": seed, "corruption": corruption,
                         "level": level, "macro_f1": f1_score(y, pred, average="macro")})
        for (name, budget, seed), (m, mean, std) in nets.items():
            pred = predict_nn(m, x, mean, std, device)
            if corruption == "clean":
                clean_preds[(name, budget, seed)] = pred
            rows.append({"model": name, "budget": budget, "seed": seed, "corruption": corruption,
                         "level": level, "macro_f1": f1_score(y, pred, average="macro")})
        print(f"{corruption:>8} level {level} done in {time.time() - t:.0f}s", flush=True)
    return pd.DataFrame(rows), clean_preds