# APTOS 2019 — Diabetic Retinopathy grading with XAI

Deep-learning pipeline on the [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) dataset (3,662 labelled fundus photos, grades 0–4). The pipeline covers:

| Task | Labels | Head / loss | Main metrics |
|---|---|---|---|
| `grade5` | 0 · 1 · 2 · 3 · 4 | 1-output regression (SmoothL1) + QWK-optimised thresholds | QWK, accuracy, macro-F1, per-grade recall |
| `dr_any` | No DR (0) vs DR (1–4) | BCE | AUC, accuracy, sensitivity, specificity, F1 |
| `referable` | 0–1 vs referable 2–4 | BCE | AUC, accuracy, sensitivity, specificity, F1 |

- **Backbones compared:** EfficientNet-B4 (NS-JFT, 380 px), ConvNeXt-Tiny (IN-22k, 384 px), Swin-Tiny (IN-22k, 448 px), plus their ensemble.
- **Protocol:** about 14% of the data is held out as a test set, and 5-fold CV runs on the rest. Both are stratified by grade and grouped by **near-duplicate images** (difference hash), so duplicates can't leak between splits.
- **External validation:** Messidor-2 (adjudicated grades), evaluated zero-shot.
- **XAI:** Grad-CAM, Grad-CAM++, Score-CAM and EigenCAM, scored for faithfulness with **ROAD**.

## Files

| File | Purpose |
|---|---|
| `kaggle_runner.ipynb` | **The only notebook you open on Kaggle.** It clones this repo, runs one stage with papermill, and shows the results |
| `dr_utils.py` | Shared code: preprocessing (crop, pad, Ben Graham), duplicate grouping, splits, dataset/augmentations, timm models, training loop (AMP, AdamW, cosine warm-up, early stopping), metrics, threshold search, CAM layer helpers |
| `notebooks/00_preprocess.ipynb` | Crops and resizes to 512 px, finds duplicates, makes the split/folds, prepares the external set |
| `notebooks/01_train.ipynb` | Trains one backbone × 3 tasks × 5 folds and saves checkpoints + OOF predictions |
| `notebooks/02_evaluate.ipynb` | Computes CV mean ± std, held-out test and external metrics, ensemble, confusion matrices, ROC curves, and `best_models.json` |
| `notebooks/03_xai.ipynb` | Produces CAM grids (correct and misclassified), ROAD faithfulness scores, and the mean CAM per grade |

Each stage notebook has a cell tagged `parameters`. The runner's `PARAMS` dict overrides the values in that cell.

## Quick start: everything in one Kaggle session

Import [`kaggle_full_pipeline.ipynb`](kaggle_full_pipeline.ipynb) into Kaggle (*File → Import Notebook → Link*), using:
`https://raw.githubusercontent.com/MohammadHaghighat/Aptos2019-DR-XAi/main/kaggle_full_pipeline.ipynb`

1. Set the accelerator to **GPU P100/T4** and turn **Internet ON**.
2. Add these inputs: competition `aptos2019-blindness-detection` and dataset `google-brain/messidor2-dr-grades`.
3. Run *Save Version → Save & Run All*.

The notebook runs preprocess → train → evaluate → XAI in order. At the end it shows all metric tables, confusion matrices, ROC curves, learning curves, CAM grids and ROAD scores.

- Use **GPU T4 x2**: one worker runs per GPU (`train_worker.py`), so two folds train at the same time.
- Run it with **Save Version** (commit). Interactive editor sessions stop when the browser is idle or closed, and their outputs are lost.
- `PRESET = "debug"` takes about 20 minutes and is a pipeline check. `"standard"` (3 backbones × 3 tasks × 5 folds, 10 epochs) takes about 7–8 h on T4 x2.
- After every run, the best checkpoint is tested on the held-out test set. Those metrics are printed and saved as `models/test__*.json`.
- **Time guard + resume:** training stops early enough that evaluation and XAI still fit in Kaggle's 12 h limit. If runs are missing, start a new version with the previous output attached as an input. Finished models are reused and only the missing runs are trained.

## How to run on Kaggle, stage by stage (code pulled from GitHub)

1. On Kaggle, go to *Create → New Notebook → File → Import Notebook*. Choose the GitHub tab and import `kaggle_runner.ipynb` from this repo, or upload the file.
2. In the notebook settings, turn **Internet ON**.
3. Make one **copy per stage** (*File → Save a copy*). For each copy, set `STAGE` / `PARAMS`, attach the inputs, and run *Save Version → Save & Run All*:

| Copy | `STAGE` | `PARAMS` | Accelerator | Add Input |
|---|---|---|---|---|
| `dr-00-preprocess` | `preprocess` | `{}` | None | competition `aptos2019-blindness-detection` (accept its rules first), dataset `google-brain/messidor2-dr-grades` |
| `dr-01-train-effnet-b4` | `train` | `{"BACKBONE": "effnet_b4"}` | GPU P100/T4 | output of `dr-00-preprocess` |
| `dr-01-train-convnext-tiny` | `train` | `{"BACKBONE": "convnext_tiny"}` | GPU | output of `dr-00-preprocess` |
| `dr-01-train-swin-tiny` | `train` | `{"BACKBONE": "swin_tiny"}` | GPU | output of `dr-00-preprocess` |
| `dr-02-evaluate` | `evaluate` | `{}` | GPU | outputs of `dr-00` + the three `dr-01` |
| `dr-03-xai` | `xai` | `{}` | GPU | outputs of `dr-00`, the three `dr-01`, `dr-02` |

- Start with `PARAMS = {"BACKBONE": "effnet_b4", "DEBUG": True}` for a quick end-to-end check of about 3 minutes.
- If a training run would exceed Kaggle's 12 h limit, split it across copies with `"TASKS"` / `"FOLDS"` in `PARAMS`. `02_evaluate` collects every checkpoint it finds.
- To update the code, change it locally and run `git push`, then re-run the Kaggle copy. The runner always clones the latest commit of `BRANCH`, and its first output line prints the commit hash.

Kaggle's GPU quota is about 30 h/week. The full run (45 trainings + evaluation + XAI) fits in roughly 1–2 weeks of quota.

## Notes
- `grade5` thresholds are fitted **only on out-of-fold predictions** and then applied unchanged to the test and external sets.
- Model selection for XAI uses CV scores only. The held-out test set is never used to choose anything.
- To use **IDRiD** instead of Messidor-2, change the four `EXT_*` settings in `00_preprocess`.
- Ben Graham filtering is applied on the fly. The saved images stay natural, so the CAM overlays are readable.

## Reference results (self-reported, different splits)
| Work | Task | Reported |
|---|---|---|
| Kaggle APTOS 2019 winner (private LB) | 5-class | QWK 0.936 |
| EfficientNet-B3 ensemble (BMC Med Inform Decis Mak, 2024) | 5-class | QWK 0.967 |
| Dual-branch network (arXiv 2308.09945) | 5-class | QWK 0.930, acc 89.6 % |
| Spatial-frequency framework (Springer, 2025) | 5-class | QWK 0.947, acc 90.8 % |
| EfficientNet/ResNet transfer learning (arXiv 2507.17121) | No DR vs DR | acc 98.9 %, AUC 0.994 |
