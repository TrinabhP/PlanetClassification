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
| Color histogram + logistic regression | 0.447 ± 0.025 | 0.538 ± 0.017 | 0.568 ± 0.011 | 0.570 |
| Small CNN (from scratch) | 0.720 ± 0.015 | 0.869 ± 0.014 | 0.932 ± 0.003 | 0.955 ± 0.002 |
| DINOv2 ViT-S/14 + linear probe | 0.829 ± 0.009 | 0.897 ± 0.003 | 0.930 ± 0.002 | 0.953 |
| ResNet-18 fine-tuned (ImageNet init) | **0.857 ± 0.005** | **0.939 ± 0.006** | **0.967 ± 0.003** | **0.984 ± 0.002** |

Mean macro-F1 across all 12 corrupted conditions (test): DINOv2 probe **0.773 / 0.844 / 0.873 / 0.872**,
ResNet-18 fine-tuned 0.566 / 0.672 / 0.693 / 0.717.

Single-run "all" entries for the histogram and probe are deterministic (logistic regression on fixed features),
so repeated seeds would give identical results.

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
