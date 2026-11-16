import copy, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, ds, device, batch_size=512):
    """Returns (predictions, mean cross-entropy loss) on a dataset."""
    model.eval()
    preds, losses = [], []
    for x, y in DataLoader(ds, batch_size=batch_size, shuffle=False):
        logits = model(x.to(device))
        losses.append(nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item())
        preds.append(logits.argmax(1).cpu())
    return torch.cat(preds).numpy(), sum(losses) / len(ds)


def train_cnn(make_model, train_ds, val_ds, seed, total_steps=3000, eval_every=100,
              lr=1e-3, weight_decay=1e-4, batch_size=64):
    """Train for a fixed number of steps; keep the checkpoint with the best val macro-F1."""
    set_seed(seed)                       # seed BEFORE building the model, so init weights are seeded too
    device = get_device()
    model = make_model().to(device)

    loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    loss_fn = nn.CrossEntropyLoss()
    y_val = val_ds.y.numpy()

    history, best, running, step = [], {"f1": -1.0}, [], 0
    while step < total_steps:
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            running.append(loss.item()); step += 1

            if step % eval_every == 0 or step == total_steps:
                pred, val_loss = evaluate(model, val_ds, device)
                f1 = f1_score(y_val, pred, average="macro")
                history.append({"step": step, "train_loss": float(np.mean(running)),
                                "val_loss": val_loss, "val_macro_f1": f1})
                running = []
                if f1 > best["f1"]:
                    best = {"f1": f1, "step": step, "pred": pred,
                            "state": copy.deepcopy(model.state_dict())}
                model.train()
            if step >= total_steps:
                break

    model.load_state_dict(best["state"])
    return model, best, history