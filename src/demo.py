import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .data import ROOT, CLASSES, get_train
from .train import get_device
from .embeddings import load_dinov2, embed_images, cached_embeddings
from .models import FineTuneResNet18
from .corruptions import get_corruption


class Demo:
    """Everything the app needs: DINOv2 probe, nearest neighbours, and ResNet-18 for comparison."""

    def __init__(self):
        self.device = get_device()
        self.train = get_train()                       # neighbours come from TRAIN only
        self.E_tr = cached_embeddings("dinov2_vits14", "train", self.train.path, self.device)
        self.E_unit = self.E_tr / np.linalg.norm(self.E_tr, axis=1, keepdims=True)
        self.row_of = {p: i for i, p in enumerate(self.train.path)}
        self.dino = load_dinov2().to(self.device)
        self.probes = {}

        c = torch.load(ROOT / "models" / "resnet18_finetune_ball_s0.pt", weights_only=False)
        self.resnet = FineTuneResNet18()
        self.resnet.load_state_dict(c["state_dict"])
        self.resnet.to(self.device).eval()
        self.rn_mean = torch.tensor(c["mean"]).view(1, 3, 1, 1).to(self.device)
        self.rn_std = torch.tensor(c["std"]).view(1, 3, 1, 1).to(self.device)

    def probe(self, budget):
        """Linear probe for a label budget (seed 0), fitted once and cached."""
        if budget not in self.probes:
            sub = self.train if budget == "all" else get_train(0, int(budget))
            ii = [self.row_of[p] for p in sub.path]
            self.probes[budget] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(
                self.E_tr[ii], sub.label.values)
        return self.probes[budget]

    @staticmethod
    def to_tensor(img):
        """Any PIL image -> (1, 3, 64, 64) float in [0, 1], the format the models were trained on."""
        arr = np.array(img.convert("RGB").resize((64, 64), Image.BILINEAR))
        return torch.from_numpy(arr).permute(2, 0, 1).float().unsqueeze(0) / 255

    @torch.no_grad()
    def predict(self, img, budget="all", corruption=None, level=1, k=5):
        x = self.to_tensor(img)
        if corruption:
            x = get_corruption(corruption, level)(x)

        e = embed_images(self.dino, x, self.device)                   # (1, 384)
        probs = self.probe(budget).predict_proba(e)[0]                # class order = CLASSES

        sims = self.E_unit @ (e[0] / np.linalg.norm(e[0]))            # cosine similarity to every train image
        top = np.argsort(-sims)[:k]
        neighbours = [(self.train.path[i], CLASSES[self.train.label[i]], float(sims[i])) for i in top]

        logits = self.resnet((x.to(self.device) - self.rn_mean) / self.rn_std)
        rn_probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        return {"image": x[0].permute(1, 2, 0).numpy(), "probs": probs,
                "neighbours": neighbours, "resnet_probs": rn_probs}