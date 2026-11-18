"""Train one model type across all label budgets x seeds, saving every best-on-val checkpoint.

Usage (from repo root):  python -m src.run_grid --model cnn
                         python -m src.run_grid --model finetune
Resumable: runs whose checkpoint already exists are skipped.
"""
import argparse, os, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import pandas as pd
import torch

from .data import ROOT, get_train, get_val
from .datasets import EuroSATDataset, channel_stats
from .models import SmallCNN, FineTuneResNet18
from .train import train_cnn

IMNET_MEAN, IMNET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CONFIGS = {
    "cnn":      dict(name="small_cnn", make=SmallCNN, steps=3000, eval_every=100, lr=1e-3),
    "finetune": dict(name="resnet18_finetune", make=FineTuneResNet18, steps=1000, eval_every=50, lr=3e-4),
}
BUDGETS, SEEDS = ["10", "50", "200", "all"], [0, 1, 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=CONFIGS, required=True)
    cfg = CONFIGS[parser.parse_args().model]

    train, val = get_train(), get_val()
    mean, std = channel_stats(train.path) if cfg["name"] == "small_cnn" else (IMNET_MEAN, IMNET_STD)
    val_ds = EuroSATDataset(val, mean, std)

    model_dir, res_dir = ROOT / "models", ROOT / "results"
    model_dir.mkdir(exist_ok=True)
    rows, hists = [], []

    for budget in BUDGETS:
        for seed in SEEDS:
            ckpt = model_dir / f"{cfg['name']}_b{budget}_s{seed}.pt"
            if ckpt.exists():
                c = torch.load(ckpt, weights_only=False)
                print(f"skip {ckpt.name} (exists)", flush=True)
            else:
                sub = train if budget == "all" else get_train(seed, int(budget))
                tr_ds = EuroSATDataset(sub, mean, std, augment=True)
                t = time.time()
                model, best, hist = train_cnn(cfg["make"], tr_ds, val_ds, seed=seed,
                                              total_steps=cfg["steps"], eval_every=cfg["eval_every"], lr=cfg["lr"])
                c = {"state_dict": model.state_dict(), "mean": mean, "std": std,
                     "budget": budget, "seed": seed, "val_macro_f1": best["f1"],
                     "best_step": best["step"], "train_seconds": time.time() - t, "history": hist}
                torch.save(c, ckpt)

            rows.append({"model": cfg["name"], "budget": budget, "seed": seed, "macro_f1": c["val_macro_f1"],
                         "best_step": c["best_step"], "train_seconds": c["train_seconds"]})
            hists += [{**h, "budget": budget, "seed": seed} for h in c["history"]]
            pd.DataFrame(rows).to_csv(res_dir / f"{cfg['name']}.csv", index=False)
            pd.DataFrame(hists).to_csv(res_dir / f"{cfg['name']}_history.csv", index=False)
            print(f"{cfg['name']} | budget {budget:>3} | seed {seed} | val macro-F1 {c['val_macro_f1']:.3f} "
                  f"| best step {c['best_step']:>4} | {c['train_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()