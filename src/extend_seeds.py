"""Give the budget="all" hist_lr and DINOv2-probe points 3 seeds:  python -m src.extend_seeds

These models are StandardScaler + LogisticRegression(lbfgs) fit on the full train split in its fixed row
order. lbfgs uses no randomness, so seeds 0/1/2 give the same model. This script:
  1. fits seeds 0/1/2 (LogisticRegression(random_state=seed), same row order) and PROVES the fitted models
     and their val predictions are bit-identical -> results/seed_extension_proof.json (stops if not);
  2. checks seed 0 reproduces the committed val "all" row;
  3. appends seed 1/2 val rows to results/hist_lr.csv and results/linear_probe.csv;
  4. copies the seed-0 "all" rows of FINAL_test_results.csv / FINAL_test_predictions.csv to seeds 1 and 2
     (identical models => identical test outputs; the test split is NOT loaded here);
  5. regenerates figures/learning_curve.png and results/FINAL_results_table.csv.
Existing rows are never rewritten: new rows are appended as text. Re-running is a no-op for rows that exist.
"""
import os, csv, json, hashlib, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

from .data import ROOT, CLASSES, get_train, get_val
from .features import histogram_features
from .embeddings import cached_embeddings
from .train import get_device

RES = ROOT / "results"
FIG = ROOT / "figures"
ORDER = ["10", "50", "200", "all"]
SEEDS = [0, 1, 2]
NEW_SEEDS = [1, 2]
VAL_FILE = {"hist_lr": "hist_lr.csv", "dinov2_linear_probe": "linear_probe.csv"}
NAMES = {"hist_lr": "Color histogram + LR", "small_cnn": "Small CNN (scratch)",
         "dinov2_linear_probe": "DINOv2 + linear probe", "resnet18_finetune": "ResNet-18 fine-tuned"}


# ------------------------------------------------------------------ helpers: append-only CSV edits
def read_rows(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        return header, list(r)


def append_rows(path, rows):
    if not rows:
        return
    text = path.read_bytes()
    with open(path, "a", newline="") as f:
        if text and not text.endswith(b"\n"):
            f.write("\n")
        csv.writer(f, lineterminator="\n").writerows(rows)


def existing_seeds(header, rows, model):
    im, ib, is_ = header.index("model"), header.index("budget"), header.index("seed")
    return {int(r[is_]) for r in rows if r[im] == model and r[ib] == "all"}


# ------------------------------------------------------------------ 1-2. fit, prove, check seed 0
def fit_and_prove(device):
    train, val = get_train(), get_val()
    ytr, yva = train.label.values, val.label.values
    feats = {
        "hist_lr": (histogram_features(train.path), histogram_features(val.path), 2000),
        "dinov2_linear_probe": (cached_embeddings("dinov2_vits14", "train", train.path, device),
                                cached_embeddings("dinov2_vits14", "val", val.path, device), 3000),
    }
    proof, val_f1, fit_secs = {}, {}, {}
    problems = []
    for name, (Ftr, Fva, iters) in feats.items():
        fits = {}
        for seed in SEEDS:
            t = time.time()
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=iters, random_state=seed)).fit(Ftr, ytr)
            fit_secs[(name, seed)] = time.time() - t
            fits[seed] = (m, m.predict(Fva))
        ref_m, ref_p = fits[0]
        ref_sc, ref_lr = ref_m[0], ref_m[1]
        for seed in NEW_SEEDS:
            m, p = fits[seed]
            for attr, a, b in [("coef_", ref_lr.coef_, m[1].coef_), ("intercept_", ref_lr.intercept_, m[1].intercept_),
                               ("scaler.mean_", ref_sc.mean_, m[0].mean_), ("scaler.scale_", ref_sc.scale_, m[0].scale_),
                               ("val_predictions", ref_p, p)]:
                if not np.array_equal(a, b):
                    problems.append(f"{name}: seed {seed} {attr} differs from seed 0")
        f1 = {s: float(f1_score(yva, fits[s][1], average="macro")) for s in SEEDS}
        val_f1[name] = f1
        proof[name] = {
            "max_iter": iters,
            "n_iter": {str(s): int(fits[s][0][1].n_iter_[0]) for s in SEEDS},
            "coef_sha256": {str(s): hashlib.sha256(np.ascontiguousarray(fits[s][0][1].coef_).tobytes()).hexdigest()
                            for s in SEEDS},
            "val_macro_f1": {str(s): f1[s] for s in SEEDS},
        }
    identical = not problems
    out = {"description": "budget='all' refits with LogisticRegression(random_state=seed), full train split, "
                          "original row order; compared coef_, intercept_, scaler mean_/scale_ and val predictions "
                          "with np.array_equal",
           "identical": identical, "models": proof}
    if problems:
        out["differences"] = problems
    (RES / "seed_extension_proof.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    if problems:
        print("\nPROOF FAILED: models are not bit-identical across seeds. Stopping; no results files changed.")
        sys.exit(1)

    # seed 0 must reproduce the committed val "all" row
    for name, fname in VAL_FILE.items():
        o = pd.read_csv(RES / fname, dtype={"budget": str}).query("budget == 'all' and seed == 0").macro_f1
        assert len(o) == 1, fname
        d = abs(val_f1[name][0] - o.iloc[0])
        print(f"{name}: seed-0 refit {val_f1[name][0]:.10f} vs {fname} {o.iloc[0]:.10f}  |diff|={d:.2e}")
        if d >= 1e-6:
            print("Seed-0 refit does not match the committed val result. Stopping; no results files changed.")
            sys.exit(1)
    return val_f1, fit_secs


# ------------------------------------------------------------------ 3. extend val CSVs
def extend_val(val_f1, fit_secs):
    for name, fname in VAL_FILE.items():
        path = RES / fname
        header, rows = read_rows(path)
        have = existing_seeds(header, rows, name)
        new = []
        for seed in NEW_SEEDS:
            if seed in have:
                continue
            vals = {"model": name, "budget": "all", "seed": str(seed), "macro_f1": repr(val_f1[name][seed]),
                    "train_seconds": repr(fit_secs[(name, seed)])}
            missing = set(header) - set(vals)
            assert not missing, f"{fname}: don't know how to fill {missing}"
            new.append([vals[c] for c in header])
        append_rows(path, new)
        print(f"{fname}: appended {len(new)} row(s)")


# ------------------------------------------------------------------ 4. copy seed-0 test rows
def extend_test():
    for fname in ["FINAL_test_results.csv", "FINAL_test_predictions.csv"]:
        path = RES / fname
        header, rows = read_rows(path)
        im, ib, is_ = header.index("model"), header.index("budget"), header.index("seed")
        new = []
        for name in VAL_FILE:
            have = existing_seeds(header, rows, name)
            src = [r for r in rows if r[im] == name and r[ib] == "all" and r[is_] == "0"]
            assert src, f"{fname}: no seed-0 'all' rows for {name}"
            for seed in NEW_SEEDS:
                if seed in have:
                    continue
                for r in src:
                    r2 = list(r); r2[is_] = str(seed); new.append(r2)
        append_rows(path, new)
        print(f"{fname}: appended {len(new)} row(s)")


# ------------------------------------------------------------------ 5. derived outputs (no test access)
def regenerate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = ["hist_lr.csv", "small_cnn.csv", "linear_probe.csv", "resnet18_finetune.csv"]
    res = pd.concat([pd.read_csv(RES / f, dtype={"budget": str}) for f in files])
    x_of = {"10": 10, "50": 50, "200": 200, "all": len(get_train()) / len(CLASSES)}   # ≈ 1,890 per class
    summary = res.groupby(["model", "budget"]).macro_f1.agg(["mean", "std", "count"]).reset_index()
    summary["x"] = summary.budget.map(x_of)
    labels = {"hist_lr": "Color histogram + LR", "small_cnn": "Small CNN (from scratch)",
              "dinov2_linear_probe": "DINOv2 + linear probe", "resnet18_finetune": "ResNet-18 fine-tuned"}

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for key, label in labels.items():
        s = summary[summary.model == key].sort_values("x")
        ax.errorbar(s.x, s["mean"], yerr=s["std"], marker="o", capsize=3, label=label)
    ax.set_xscale("log")
    ax.set_xticks(list(x_of.values()))
    ax.set_xticklabels(["10", "50", "200", "all\n(~1,890)"])
    ax.set_xlabel("labeled training images per class")
    ax.set_ylabel("validation macro-F1")
    ax.set_ylim(0.4, 1.0)
    ax.grid(alpha=0.3)
    ax.set_title("EuroSAT learning curves (mean ± std across seeds)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG / "learning_curve.png", dpi=200)
    plt.close(fig)

    counts = summary.pivot(index="budget", columns="model", values="count").reindex(ORDER)
    print("\nseeds per (budget, model), val:\n" + counts.to_string())
    assert (counts == 3).all().all(), "some learning-curve point does not have 3 seeds"

    T = pd.read_csv(RES / "FINAL_test_results.csv", dtype={"budget": str})
    tcounts = T[T.corruption == "clean"].groupby(["model", "budget"]).size().unstack("budget")[ORDER]
    print("\nseeds per (model, budget), clean test:\n" + tcounts.to_string())
    assert (tcounts == 3).all().all(), "some test cell does not have 3 seeds"

    clean_t = T[T.corruption == "clean"].groupby(["model", "budget"]).macro_f1.agg(["mean", "std"])
    fmt = clean_t.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1).unstack("budget")[ORDER]
    fmt = fmt.reindex(list(NAMES)).rename(index=NAMES)
    old = pd.read_csv(RES / "FINAL_results_table.csv", index_col=0)
    assert old.equals(fmt.astype(str)), f"results table changed:\n{old}\nvs\n{fmt}"
    fmt.to_csv(RES / "FINAL_results_table.csv")
    print("\nFINAL_results_table.csv (unchanged):\n" + fmt.to_string())


def main():
    val_f1, fit_secs = fit_and_prove(get_device())
    extend_val(val_f1, fit_secs)
    extend_test()
    regenerate()


if __name__ == "__main__":
    main()
