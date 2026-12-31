# Factory Sensor Anomaly Detection — Gradient-Boosting Ensemble

![CI](https://github.com/Pankaj837/Summer_Anomaly/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-%7C%20LightGBM%20%7C%20CatBoost-EB5B00)
![Optuna](https://img.shields.io/badge/Optuna-tuning-2C5BB4)
![License](https://img.shields.io/badge/License-MIT-green)

> **Result:** out-of-fold anomaly F1 **0.835** (precision 0.867, recall 0.805) and macro F1 **0.917** on 1.6 M rows with a
> 116 : 1 class imbalance, from a weighted XGBoost + LightGBM + CatBoost blend. Always answering "normal" gives anomaly F1 0
> and macro F1 0.498. ROC-AUC is 0.995, which looks better than it is when anomalies are this rare. Notebook: [`24b0328_Summer_Anomaly.ipynb`](24b0328_Summer_Anomaly.ipynb)

## What this is
A binary anomaly detection model for factory sensor readings. Given 5 sensor features (`X1`–`X5`) recorded over time, the goal is to flag anomalous readings vs. normal ones. Built as a Summer project around a Kaggle-style competition.

The core challenge here isn't modeling complexity, it's the **class imbalance**. Anomalies make up less than 1% of the data, so most of the effort went into handling that properly rather than throwing a fancier model at it.

## The data
- **Train:** 1,639,424 rows × 7 columns
- **Test:** 409,856 rows
- **Features:** `Date`, `X1`–`X5`, plus `target` (train only)
- No missing values anywhere, one less thing to worry about.
- **Class split:** 99.14% normal vs. 0.86% anomaly → ~116 : 1 imbalance. This ratio (`scale_pos_weight`) gets fed directly into the gradient boosting models later.

## EDA — what stood out
- `X1` and `X2` have a meaningful chunk of outliers (~2.9% and ~2.5% via IQR).
- `X3` and `X4` have extreme-value tails (43,406 and 35,747 rows respectively) and were log-transformed (`log_X3`, `log_X4`) because of their range. This matters for the linear, KNN and MLP models; the splits of a tree model hardly change under a log.
- Of everything, **`log_X4` and `log_X3` correlate most with the target** (0.38 and 0.33). This is a linear correlation only, not a full measure of how informative a feature is.

## Feature engineering
Went from 5 raw features to 28, built off a few ideas:
- **Log transforms** for the skewed features (`log_X3`, `log_X4`) plus an `exp_X5`
- **Calendar features** — year, month, day, day-of-week, quarter, day-of-year, weekend flag (since the data is timestamped, seasonality felt worth checking)
- **Extreme-value flags** for `X3`/`X4` past a threshold
- **Interaction terms** — ratios, products, and differences between features (`X1_X2_ratio`, `X2_X5`, `X1_squared`, etc.)
- **Whole-day stats** — mean/std of `X1` and `X2` over each full day, and each row's deviation from that day's average (`X1_dev_daily`), to catch readings that look normal in isolation but are off relative to that day's baseline. They use readings from later the same day, so they work for scoring a finished day, not for a live alarm.

## Modeling — two stages

**Stage 1: baseline sweep.** Ran six classical models on an 80/20 stratified hold-out split to get a feel for the problem (SGD, Decision Tree, KNN, Linear SVM, Random Forest, MLP). Random Forest had the best hold-out score:

| Model | Val F1 |
|---|---|
| Random Forest | **0.908** |
| MLP | 0.835 |
| SGD | 0.809 |
| Decision Tree | 0.629 |
| KNN (50k sample) | 0.498 |
| Linear SVM (50k sample) | 0.219 |

Val F1 is macro F1 on the hold-out 20%. For SGD, Random Forest and MLP the decision threshold was tuned on that same
hold-out set; the other three use the default threshold. SGD's tuned threshold (0.98) is the last point of the search
grid, so its best threshold may lie above the range searched. The KNN and Linear SVM scores are understated by a bug
in the recorded run (see [Known limitations](#known-limitations)).

This table is not a fair ranking: the models used different amounts of training data and different threshold rules, and always
answering "normal" already gives 0.498. In the 3-fold CV on subsamples, which does not have the bug, KNN (0.804 ± 0.036) and
Random Forest (0.804 ± 0.010) are level.

**Stage 2: the real model.** Ran Optuna (50 trials, TPE sampler) to tune XGBoost (best trial F1: 0.9035), then trained a 3-model ensemble, **XGBoost + LightGBM + CatBoost**, across a 5-fold stratified CV, with GPU training (the three models are trained one after another in each fold, which keeps runs stable). Final predictions combine the three models with a **fixed weighted blend** (XGB 0.40 / LGBM 0.35 / CatBoost 0.25) rather than a learned meta-model — kept deliberately simple.

## Results

- **5-fold ensemble F1 (per-fold blend):** 0.9175 ± 0.0034, very stable across folds (0.912–0.921 range)
- **Final OOF macro F1:** 0.9167 at the applied threshold 0.86 (the notebook prints 0.9171, which is the F1 at
  0.855; see [Known limitations](#known-limitations))
- **On the actual anomaly class:** precision 0.867, recall 0.805, F1 0.835: it finds 11,302 of the 14,038 anomalies, misses
  2,736 and raises 1,738 false alarms
- **OOF accuracy:** 0.9973 (always answering "normal": 0.9914)
- **ROC-AUC:** 0.9953. For rare anomalies the precision-recall curve says more: its average precision is about 0.89, read from
  the saved plot (chance level: 0.0086)
- **Solo model comparison (OOF F1):** XGBoost 0.917, LightGBM 0.910, CatBoost 0.847. At the threshold actually applied the weighted blend (0.9167) is not above XGBoost alone (0.9168), so the blend gives no gain in OOF F1 here; the "+0.0003" printed in the notebook uses the blend's F1 at 0.855, not at the applied 0.86. These solo scores do not rank the three libraries, because only XGBoost was tuned (see [Known limitations](#known-limitations))
- **Test set predictions:** 0.77% flagged as anomalies (3,148 out of 409,856)

A stacked version (logistic-regression meta-learner) was tried in a separate experiment that is not in this notebook. Its recorded
precision (0.62) and F1 (0.73) are lower than the blend's 0.87 and 0.83, but together they imply a recall of about 0.89, against
0.81 for the blend. The two results sit at different thresholds, and at that recall the blend's own precision is also only about
0.67 (read from the saved precision-recall plot), so this does not show which method is better.

## Stack
`pandas` / `numpy` for data wrangling, `scikit-learn` for baselines + CV + metrics, `xgboost` / `lightgbm` / `catboost` for the main models (GPU-accelerated), `optuna` for hyperparameter search, `matplotlib` / `seaborn` for all the plots.

## Known limitations

The notebook outputs are from the original Kaggle run and were kept as the record of the results. A later review found
the following; the first four points concern the ensemble results above.

- **Slightly optimistic OOF score.** The final threshold (0.86) is chosen on the same out-of-fold predictions whose
  F1 is reported, the per-fold scores use a threshold tuned on each fold's own validation data, and all three boosting
  models use the validation fold they are then scored on for early stopping (LightGBM never triggered it, see below). The Optuna search also used 60% of the training
  data that later forms the OOF folds. With 1.6 M rows and a single tuned threshold the bias should be small, but a
  held-out test period would be the clean estimate.
- **Threshold rounding.** `best_threshold_f1` returns the threshold rounded to 2 decimals, but the OOF search uses a
  0.005 grid. The best OOF point was 0.855 (F1 0.9171) and came back as 0.86, which is the threshold applied to the
  OOF and test predictions; at 0.86 the macro F1 is 0.9167 (mean of the stored per-class F1, 0.9986 and 0.8348). The
  printed 0.9171 (also in the threshold plot label) and the "+0.0003 over XGBoost" line therefore refer to 0.855, not
  to the applied threshold. The stored outputs are kept as recorded; notes in the notebook mark this.
- **Uneven set-up of the three boosting models.** Only XGBoost had a parameter search. LightGBM reached its limit of 2,000 trees
  in all five folds with the loss still falling, so it is under-trained. Where CatBoost stopped was not logged.
- **Random, not time-based, CV.** Train and test cover the same dates (Dec 2020 to Dec 2024), so stratified random
  folds match the test setup; they would probably overstate performance on future dates. The plots over time (cell "OOF Performance Over Time") group
  these random-fold predictions by date; they are not a backtest. The daily `X1`/`X2` statistics are
  computed from training rows only, so a test row's "deviation from the daily mean" is measured against a mean that
  excludes it, while a training row's includes it.
- **KNN and Linear SVM baseline bug.** Both pipelines were fit on raw features but scored on already-standardised
  validation features, which the pipeline then scaled a second time. Their recorded Val F1 (0.498 and 0.219) is
  therefore too low; their 3-fold CV F1 on the subsample (0.804 and 0.617), which does not have the bug, is a better
  guide. The cell now passes raw features; the stored output is from the buggy run. This does not affect the
  boosting ensemble.
- **Changed after the recorded run (source only):** the evaluation cell also prints the average precision and the always-normal
  baseline; the plots over time are no longer called a backtest; the submission now takes its `ID` column from `test.parquet`
  instead of a hard-coded `range(409856, ...)`; a broken Optuna plotting call (its `TypeError` is still visible in the
  stored output) was removed because the next cell makes the same plots; unused imports were dropped; GPU use and data
  paths are configurable. Execution counts are not sequential because the notebook was run across more than one
  session.

## Run it

```bash
pip install -r requirements.txt
DATA_DIR=/path/to/data WORK_DIR=./outputs jupyter notebook 24b0328_Summer_Anomaly.ipynb
```

The competition data (`train.parquet`, `test.parquet`, `sample_submission.parquet`) is not included in the repo; on
Kaggle the default paths work unchanged. The recorded run used a Kaggle T4 GPU. To run without a GPU set `USE_GPU=0`
(XGBoost, LightGBM and CatBoost then train on CPU, which is much slower); LightGBM's GPU mode needs a GPU-enabled
LightGBM build, as on Kaggle.

CI runs `ruff check .` and validates the notebook format on every push.

## Outputs

Running the notebook writes to `WORK_DIR` (not committed):
- `submission_final.csv` / `.parquet` — final test predictions
- `oof_predictions.csv` / `.parquet` — out-of-fold predictions for auditing

## License

[MIT](LICENSE)
