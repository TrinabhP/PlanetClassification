# Reading the Planet with Few Labels

How few labeled satellite images does a model need once it can build on a pretrained vision model?
EuroSAT (Sentinel-2 RGB, 27,000 patches, 10 land-use classes), Intro to AI ML Final Project — Option A.

## Recommendation

> With as few as **10 labels per class**, use a **frozen DINOv2 + linear probe**: expect **~0.83 macro-F1** on clean
> imagery and **~0.77** averaged over haze, blur, and lighting changes. Fine-tuning ResNet-18 adds ~3 points on clean
> imagery but loses up to 0.7 under the same shifts. No model tested is reliable on heavily blurred imagery.

## Main results (test set, clean, macro-F1, mean ± std over seeds)

| Model | 10/class | 50/class | 200/class | all (~1,890/class) |
|---|---|---|---|---|
| Color histogram + logistic regression | 0.447 ± 0.025 | 0.538 ± 0.017 | 0.568 ± 0.011 | 0.570 ± 0.000 |
| Small CNN (from scratch) | 0.720 ± 0.015 | 0.869 ± 0.014 | 0.932 ± 0.003 | 0.955 ± 0.002 |
| DINOv2 ViT-S/14 + linear probe | 0.829 ± 0.009 | 0.897 ± 0.003 | 0.930 ± 0.002 | 0.953 ± 0.000 |
| ResNet-18 fine-tuned (ImageNet init) | **0.857 ± 0.005** | **0.939 ± 0.006** | **0.967 ± 0.003** | **0.984 ± 0.002** |

Mean macro-F1 across all 12 corrupted conditions (test): DINOv2 probe **0.773 / 0.844 / 0.873 / 0.872**,
ResNet-18 fine-tuned 0.566 / 0.672 / 0.693 / 0.717.

All points use 3 seeds. For the histogram and DINOv2 probe trained on all labels, the three seeded runs
produce bit-identical models (lbfgs is deterministic; proof in results/seed_extension_proof.json), so their
spread is 0. Test rows for seeds 1–2 were derived from seed 0 on that basis; the test set was not reopened.

### Uncertainty

**Row-order sensitivity of the "all"-label points.** The histogram and DINOv2-probe "all" points were rerun on val with
3 seeds (training rows shuffled with each seed, `LogisticRegression(random_state=seed)`). `random_state` has
no effect on the lbfgs solver; only the row order matters, through floating-point summation order. The
3 seeds agree closely: histogram 0.5651 ± 0.0003 (range 0.0005), probe 0.9509 ± 0.0007 (range 0.0013),
an order of magnitude below the seed spread at the 10/50/200 budgets. Fitting in the original row order
reproduces the committed val numbers exactly. See `results/all_labels_seed_check.csv`.

**Test confidence intervals.** Test uncertainty is reported as paired bootstrap 95% CIs (1,000 resamples
of the 4,050 test images, one shared set of resamples for all models), computed from the saved
`results/FINAL_test_predictions.csv` with no new access to the test set (`python -m src.uncertainty`).
Each resample averages macro-F1 over a cell's seeds (3 for every cell).

| Model | 10/class | 50/class | 200/class | all (~1,890/class) |
|---|---|---|---|---|
| Color histogram + logistic regression | 0.447 [0.436, 0.458] | 0.538 [0.526, 0.550] | 0.568 [0.555, 0.583] | 0.570 [0.556, 0.584] |
| Small CNN (from scratch) | 0.720 [0.710, 0.730] | 0.869 [0.861, 0.877] | 0.932 [0.925, 0.938] | 0.955 [0.949, 0.961] |
| DINOv2 ViT-S/14 + linear probe | 0.829 [0.819, 0.837] | 0.897 [0.889, 0.905] | 0.930 [0.924, 0.936] | 0.953 [0.947, 0.959] |
| ResNet-18 fine-tuned (ImageNet init) | 0.857 [0.849, 0.865] | 0.939 [0.933, 0.944] | 0.967 [0.962, 0.971] | 0.984 [0.981, 0.987] |

Paired differences (`results/FINAL_test_paired_diff.csv`): the probe trails ResNet-18 fine-tuning at every
budget (−0.028 to −0.041, all CIs exclude 0). It beats the small CNN at 10/class (+0.108 [0.097, 0.120]) and
50/class (+0.028 [0.019, 0.038]), and is indistinguishable from it at 200/class and all (−0.002 [−0.009, 0.005]).

## Quickstart

Tested on macOS (Apple M3 Pro, MPS), Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.run_all        # reproduce everything and check against committed results
streamlit run app.py         # demo
```

**Runtime of `run_all`:** ~13 min if `models/` already has checkpoints; ~1.5 h from a fresh clone on an M3 Pro
(two training grids of ~30 min each). Much slower on CPU-only machines. It downloads EuroSAT (~90 MB) if missing.

## Repository layout

```
src/                 all reusable code
  data.py            split loading (test rows hidden unless include_test=True)
  features.py        color-histogram features
  datasets.py        in-memory image dataset, normalization, flip augmentation
  models.py          SmallCNN, FineTuneResNet18
  train.py           training loop (fixed steps, best-on-val checkpoint)
  embeddings.py      DINOv2 embedding extraction + caching
  corruptions.py     haze / blur / darken / brighten, 3 severities
  evaluate.py        one evaluation function used for val and the frozen test run
  run_grid.py        train a model across all budgets x seeds, save checkpoints
  run_all.py         one-command reproduction
  extend_seeds.py    seeds 1-2 for the deterministic "all" points + bit-identity proof (no test access)
  uncertainty.py     row-order check of the "all" points (val) + bootstrap CIs from saved test predictions
  demo.py            backend for the Streamlit app
app.py               Streamlit demo
notebooks/           01 data audit · 02 baselines · 03 foundation models · 04 stress test, freeze, error gallery
splits/              splits.csv, budgets.csv, LOCK.json (hashes of the split files)
results/             all metrics as CSV; FINAL_* files are the frozen test results
figures/             all plots used in the report
```

## Evaluation protocol

- **Split:** 70/15/15 stratified, seed 42, created once in `01_data_audit.ipynb`. `splits/LOCK.json` stores SHA-256
  hashes; `run_all` refuses to run if the split files change.
- **Label budgets:** 10/50/200 per class × 3 seeds, sampled from train only, nested (10 ⊂ 50 ⊂ 200).
- **All model selection used validation data only.** Metric: macro-F1 (classes range from 2,000 to 3,000 images).
- **Test freeze:** the test set was opened once, in `04_stress_test.ipynb`, at **2026-11-18 14:36:52** with code at
  commit **`549c185b`**, after the pipeline was verified on validation. No model was changed afterward.
- **Reproduction re-opens test** (`run_all` step 5) only to re-evaluate the same frozen checkpoints. It writes to
  `results/reproduced/` and checks against the committed `FINAL_test_results.csv`. It does not overwrite them.

## Notes

- Re-running `run_grid` on the same machine reproduced every validation score exactly. Bit-exact results on other
  hardware are not guaranteed (MPS/CUDA non-determinism).
- When checkpoints exist, `run_grid` prints `skip ...` followed by the **original** training time stored in the
  checkpoint, not time spent in the current run.
- `xFormers is not available` warnings from DINOv2 are harmless.
- macOS + python.org Python: if downloads fail with `CERTIFICATE_VERIFY_FAILED`, run
  `/Applications/Python 3.12/Install Certificates.command`.

## Data and model credits

See [CITATIONS.md](CITATIONS.md).
