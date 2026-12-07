"""Row-order check for the "all"-label points, and bootstrap CIs on test:  python -m src.uncertainty

A. VAL: refit hist_lr and the DINOv2 probe on the full train split with seeds 0/1/2 (row order permuted,
   LR random_state=seed) to measure how sensitive the "all" points are to training-row order. (The official
   3 seeds keep the original row order and are bit-identical; see src/extend_seeds.py.)
B. TEST: paired bootstrap 95% CIs (1,000 resamples of image indices, shared across models) computed only
   from the saved results/FINAL_test_predictions.csv. The test split itself is never loaded here.
Writes only new files: all_labels_seed_check.csv, FINAL_test_bootstrap_ci.csv, FINAL_test_paired_diff.csv.
"""
import os, sys, subprocess, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

from .data import ROOT, get_train, get_val
from .features import histogram_features
from .embeddings import cached_embeddings
from .train import get_device

RES = ROOT / "results"
ORDER = ["10", "50", "200", "all"]
MODELS = ["hist_lr", "small_cnn", "dinov2_linear_probe", "resnet18_finetune"]
SEEDS = [0, 1, 2]
N_BOOT, N_TEST, K = 1000, 4050, 10


# ---------------------------------------------------------------- Part A: seed check on VAL
def seed_check():
    train, val = get_train(), get_val()
    ytr, yva = train.label.values, val.label.values
    device = get_device()
    feats = {
        "hist_lr": (histogram_features(train.path), histogram_features(val.path), 2000),
        "dinov2_linear_probe": (cached_embeddings("dinov2_vits14", "train", train.path, device),
                                cached_embeddings("dinov2_vits14", "val", val.path, device), 3000),
    }
    rows, unpermuted = [], {}
    for name, (Ftr, Fva, iters) in feats.items():
        # Committed runs used the original row order; refit that way to tie back to them
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=iters)).fit(Ftr, ytr)
        unpermuted[name] = f1_score(yva, m.predict(Fva), average="macro")
        for seed in SEEDS:
            perm = np.random.default_rng(seed).permutation(len(train))
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=iters, random_state=seed))
            m.fit(Ftr[perm], ytr[perm])
            rows.append({"model": name, "budget": "all", "seed": seed,
                         "macro_f1": f1_score(yva, m.predict(Fva), average="macro")})
    A = pd.DataFrame(rows)
    A.to_csv(RES / "all_labels_seed_check.csv", index=False)
    summary = A.groupby("model").macro_f1.agg(["mean", "std", "min", "max"])
    print(A.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(summary.assign(range=summary["max"] - summary["min"]).to_string(float_format=lambda v: f"{v:.6f}"))

    # Check 1: the original (unpermuted) fit reproduces the committed val numbers, and the 3 permuted
    # seeds agree closely. LR with lbfgs ignores random_state; row order changes float summation order,
    # so the solver stops at a marginally different point and a few val predictions flip.
    official = {"hist_lr": "hist_lr.csv", "dinov2_linear_probe": "linear_probe.csv"}
    problems = []
    for name, fname in official.items():
        o = pd.read_csv(RES / fname, dtype={"budget": str}).query("budget == 'all' and seed == 0").macro_f1
        assert len(o) == 1, fname
        print(f"{name}: unpermuted fit {unpermuted[name]:.6f} vs {fname} {o.iloc[0]:.6f}")
        if abs(unpermuted[name] - o.iloc[0]) >= 1e-6:
            problems.append(f"{name}: unpermuted fit differs from {fname}")
        if summary.loc[name, "std"] >= 2e-3:
            problems.append(f"{name}: std across permuted seeds = {summary.loc[name, 'std']:.3g} (>= 0.002)")
    if problems:
        print("\nCHECK 1 FAILED; stopping for review.\n" + "\n".join(problems))
        sys.exit(1)
    print("check 1 OK: unpermuted fit matches committed val results; std across permuted seeds < 0.002")
    return A


# ---------------------------------------------------------------- Part B: bootstrap CIs on TEST
def macro_f1_boot(y, p, R):
    """Macro-F1 for each bootstrap resample (rows of R), vectorised via per-resample confusion counts.
    Classes absent from both y and p in a resample are dropped, as sklearn does."""
    B = R.shape[0]
    code = (np.arange(B)[:, None] * K * K + y[R] * K + p[R]).ravel()
    cm = np.bincount(code, minlength=B * K * K).reshape(B, K, K)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    denom = cm.sum(axis=2) + cm.sum(axis=1)          # (tp + fn) + (tp + fp)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(denom > 0, 2 * tp / denom, np.nan)
    return np.nanmean(f1, axis=1)


def bootstrap():
    P = pd.read_csv(RES / "FINAL_test_predictions.csv", dtype={"budget": str})
    groups = {k: g for k, g in P.groupby(["model", "budget", "seed"], sort=False)}
    ref = next(iter(groups.values())).path.values
    for k, g in groups.items():
        assert len(g) == N_TEST and (g.path.values == ref).all(), f"image order differs for {k}"
    y = next(iter(groups.values())).label.values
    for g in groups.values():
        assert (g.label.values == y).all()

    R = np.random.default_rng(0).integers(0, N_TEST, size=(N_BOOT, N_TEST))   # shared => paired
    rows, boot = [], {}
    for model in MODELS:
        for budget in ORDER:
            seeds = sorted(s for (m, b, s) in groups if m == model and b == budget)
            preds = [groups[(model, budget, s)].pred.values for s in seeds]
            point = np.mean([f1_score(y, p, average="macro") for p in preds])
            dist = np.mean([macro_f1_boot(y, p, R) for p in preds], axis=0)
            boot[(model, budget)] = (point, dist)
            lo, hi = np.percentile(dist, [2.5, 97.5])
            rows.append({"model": model, "budget": budget, "n_seeds": len(seeds),
                         "macro_f1": point, "ci_low": lo, "ci_high": hi})
    CI = pd.DataFrame(rows)

    # Check 2: point estimates equal the frozen clean-test means
    T = pd.read_csv(RES / "FINAL_test_results.csv", dtype={"budget": str})
    clean = T[T.corruption == "clean"].groupby(["model", "budget"]).macro_f1.mean()
    m = CI.set_index(["model", "budget"]).macro_f1
    assert len(clean) == len(m) == 16
    assert (m - clean.reindex(m.index)).abs().max() < 1e-6, "point estimates differ from FINAL_test_results.csv"
    # Check 3: every CI contains its point estimate
    assert ((CI.ci_low <= CI.macro_f1) & (CI.macro_f1 <= CI.ci_high)).all(), "a CI excludes its point estimate"
    print("check 2 OK: point estimates match FINAL_test_results.csv (clean)")
    print("check 3 OK: every CI contains its point estimate")
    CI.to_csv(RES / "FINAL_test_bootstrap_ci.csv", index=False)

    fmt = CI.assign(s=CI.apply(lambda r: f"{r.macro_f1:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1))
    pivot = fmt.pivot(index="model", columns="budget", values="s").reindex(index=MODELS, columns=ORDER)
    print("\nTEST macro-F1 (clean), seed mean [bootstrap 95% CI]")
    print(pivot.to_string())

    diffs = []
    for other in ["resnet18_finetune", "small_cnn"]:
        for budget in ORDER:
            (pa, da), (pb, db) = boot[("dinov2_linear_probe", budget)], boot[(other, budget)]
            lo, hi = np.percentile(da - db, [2.5, 97.5])
            diffs.append({"comparison": f"dinov2_linear_probe - {other}", "budget": budget,
                          "diff": pa - pb, "ci_low": lo, "ci_high": hi})
    D = pd.DataFrame(diffs)
    D.to_csv(RES / "FINAL_test_paired_diff.csv", index=False)
    print("\nPaired difference in seed-mean macro-F1 (test), bootstrap 95% CI")
    print(D.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    return CI, D


def grep_check():
    # Built at runtime (not a foldable constant) so neither this file nor its .pyc matches the grep
    pattern = "=".join(["include_test", "True"])
    out = subprocess.run(["grep", "-rn", pattern, "src", "notebooks", "app.py"],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip().splitlines()
    print(f"\ngrep -rn \"{pattern}\" src notebooks app.py -> {len(out)} matches")
    for line in out:
        print("  " + line[:120])
    assert len(out) == 2, "test-loading call sites changed"
    print("check 4 OK")


def main():
    t0 = time.time()
    print("=== A. Seed check on VAL (budget 'all') ===")
    seed_check()
    print("\n=== B. Bootstrap CIs on saved TEST predictions ===")
    bootstrap()
    grep_check()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
