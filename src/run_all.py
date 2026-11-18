"""Reproduce the main results end to end:  python -m src.run_all

1. download EuroSAT if missing      2. verify split files against LOCK.json
3. histogram + DINOv2 probe (val)   4. CNN + fine-tune grids (skips existing checkpoints)
5. frozen test evaluation           6. compare everything with the committed results
Outputs go to results/reproduced/ so the official frozen results are never overwritten.
"""
import os, sys, json, hashlib, subprocess, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

from .data import ROOT, DATA_DIR, SPLIT_DIR, get_train, get_val, load_splits
from .features import histogram_features
from .embeddings import cached_embeddings
from .train import get_device
from .evaluate import stress_eval

RES = ROOT / "results"
OUT = RES / "reproduced"
ORDER = ["10", "50", "200", "all"]


def step(msg):
    print(f"\n=== {msg} ===", flush=True)


def ensure_data():
    if not (DATA_DIR / "eurosat" / "2750").exists():
        import torchvision
        torchvision.datasets.EuroSAT(root=str(DATA_DIR), download=True)


def verify_lock():
    lock = json.loads((SPLIT_DIR / "LOCK.json").read_text())
    for fname, key in [("splits.csv", "splits_sha256"), ("budgets.csv", "budgets_sha256")]:
        digest = hashlib.sha256((SPLIT_DIR / fname).read_bytes()).hexdigest()
        assert digest == lock[key], f"{fname} does not match LOCK.json"
    print("split files match LOCK.json")


def feature_models_val(device):
    train, val = get_train(), get_val()
    row_of = {p: i for i, p in enumerate(train.path)}
    feats = {
        "hist_lr": (histogram_features(train.path), histogram_features(val.path), 2000),
        "dinov2_linear_probe": (cached_embeddings("dinov2_vits14", "train", train.path, device),
                                cached_embeddings("dinov2_vits14", "val", val.path, device), 3000),
    }
    rows = []
    for name, (Ftr, Fva, iters) in feats.items():
        for budget in ORDER:
            for seed in ([0] if budget == "all" else [0, 1, 2]):
                sub = train if budget == "all" else get_train(seed, int(budget))
                ii = [row_of[p] for p in sub.path]
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=iters)).fit(Ftr[ii], sub.label.values)
                rows.append({"model": name, "budget": budget, "seed": seed,
                             "macro_f1": f1_score(val.label.values, m.predict(Fva), average="macro")})
    return pd.DataFrame(rows)


def compare(new, official_path, keys):
    old = pd.read_csv(official_path, dtype={"budget": str})
    merged = old.merge(new, on=keys, suffixes=("_official", "_reproduced"))
    assert len(merged) == len(old) == len(new), f"row mismatch for {official_path.name}"
    diff = (merged.macro_f1_official - merged.macro_f1_reproduced).abs().max()
    status = "MATCH" if diff < 1e-6 else f"DIFFERS (max |diff| = {diff:.4f})"
    print(f"{official_path.name:<28} {status}")
    return diff


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = get_device()

    step("1-2. Data and locked split"); ensure_data(); verify_lock()

    step("3. Histogram + DINOv2 probe (val)")
    fm = feature_models_val(device)
    fm.to_csv(OUT / "feature_models_val.csv", index=False)

    step("4. CNN and fine-tune grids (existing checkpoints are reused)")
    for m in ["cnn", "finetune"]:
        subprocess.run([sys.executable, "-m", "src.run_grid", "--model", m], check=True, cwd=ROOT)

    step("5. Frozen test evaluation")
    test = load_splits(include_test=True).query("split == 'test'").reset_index(drop=True)
    final, _ = stress_eval(test, device, budgets=tuple(ORDER))
    final.to_csv(OUT / "FINAL_test_results.csv", index=False)

    step("6. Compare with committed results")
    keys = ["model", "budget", "seed"]
    diffs = [compare(fm[fm.model == "hist_lr"], RES / "hist_lr.csv", keys),
             compare(fm[fm.model == "dinov2_linear_probe"], RES / "linear_probe.csv", keys),
             compare(final.drop(columns=[c for c in ["git_commit", "opened_at"] if c in final]),
                     RES / "FINAL_test_results.csv", keys + ["corruption", "level"])]

    clean = final[final.corruption == "clean"].groupby(["model", "budget"]).macro_f1.agg(["mean", "std"]).fillna(0)
    table = clean.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1).unstack("budget")[ORDER]
    table.to_csv(OUT / "FINAL_results_table.csv")
    print("\nMain results table (clean test macro-F1):\n", table.to_string())
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. "
          f"{'ALL RESULTS REPRODUCED' if max(diffs) < 1e-6 else 'SOME RESULTS DIFFER, see above'}")


if __name__ == "__main__":
    main()