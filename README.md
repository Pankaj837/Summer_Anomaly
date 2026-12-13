# Factory Sensor Anomaly Detection — Gradient-Boosting Ensemble

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-%7C%20LightGBM%20%7C%20CatBoost-EB5B00)
![Optuna](https://img.shields.io/badge/Optuna-tuning-2C5BB4)
![License](https://img.shields.io/badge/License-MIT-green)

> **Result:** out-of-fold macro F1 **0.917**, ROC-AUC **0.995** on 1.6 M rows with a 116 : 1 class imbalance, from a
> weighted XGBoost + LightGBM + CatBoost blend. Notebook: [`24b0328_Summer_Anomaly.ipynb`](24b0328_Summer_Anomaly.ipynb)

## What this is
A binary anomaly detection model for factory sensor readings. Given 5 sensor features (`X1`–`X5`) recorded over time, the goal is to flag anomalous readings vs. normal ones. Built as a Summer project around a Kaggle-style competition.

The core challenge here isn't modeling complexity, it's the **class imbalance**. Anomalies make up less than 1% of the data, so most of the effort went into handling that properly rather than throwing a fancier model at it.

## The data
- **Train:** 1,639,424 rows × 7 columns
- **Test:** 409,856 rows
- **Features:** `Date`, `X1`–`X5`, plus `target` (train only)
- No missing values anywhere, one less thing to worry about.
- **Class split:** 99.14% normal vs. 0.86% anomaly → ~116:1 imbalance. This ratio (`scale_pos_weight`) gets fed directly into the gradient boosting models later.

## EDA — what stood out
- `X1` and `X2` have a meaningful chunk of outliers (~2.9% and ~2.5% via IQR).
- `X3` and `X4` have extreme-value tails (43,406 and 35,747 rows respectively) that needed log-transforming (`log_X3`, `log_X4`) before they were usable.
- Of everything, **`log_X4` and `log_X3` correlate most with the target** (0.38 and 0.33), these turned out to be the most informative raw signals in the whole dataset.

## Feature engineering
Went from 5 raw features to 28, built off a few ideas:
- **Log transforms** for the skewed features (`log_X3`, `log_X4`) plus an `exp_X5`
- **Calendar features** — year, month, day, day-of-week, quarter, weekend flag (since the data is timestamped, seasonality felt worth checking)
- **Extreme-value flags** for `X3`/`X4` past a threshold
- **Interaction terms** — ratios, products, and differences between features (`X1_X2_ratio`, `X2_X5`, `X1_squared`, etc.)
- **Daily rolling stats** — mean/std of `X1` and `X2` per day, and each row's deviation from that day's average (`X1_dev_daily`), to catch readings that look normal in isolation but are off relative to that day's baseline.

## Modeling — two stages

**Stage 1: baseline sweep.** Ran six classical models to get a feel for the problem (SGD, Decision Tree, KNN, Linear SVM, Random Forest, MLP). Random Forest came out on top by a good margin:

| Model | Val F1 |
|---|---|
| Random Forest | **0.908** |
| MLP | 0.835 |
| SGD | 0.809 |
| Decision Tree | 0.629 |
| KNN (50k sample) | 0.498 |
| Linear SVM (50k sample) | 0.219 |

**Stage 2: the real model.** Ran Optuna (50 trials, TPE sampler) to tune XGBoost (best trial F1: 0.9035), then trained a 3-model ensemble, **XGBoost + LightGBM + CatBoost**, across a 5-fold stratified CV, with GPU training (the three models are trained one after another in each fold, which keeps runs stable). Final predictions combine the three models with a **fixed weighted blend** (XGB 0.40 / LGBM 0.35 / CatBoost 0.25) rather than a learned meta-model — kept deliberately simple.

## Results

- **5-fold ensemble F1 (per-fold blend):** 0.9175 ± 0.0034, very stable across folds (0.912–0.921 range)
- **Final OOF macro F1:** 0.9171 at threshold 0.86
- **OOF accuracy:** 0.9973
- **ROC-AUC:** 0.9953
- **On the actual anomaly class:** precision 0.87, recall 0.81, F1 0.83
- **Solo model comparison (OOF F1):** XGBoost 0.917, LightGBM 0.910, CatBoost 0.847, the weighted blend edges out even the best individual model
- **Test set predictions:** 0.77% flagged as anomalies (3,148 out of 409,856)

The simple weighted blend performs noticeably better here than a stacked (logistic-regression meta-learner) version tried separately, better anomaly precision (0.87 vs. 0.62) and F1 (0.83 vs. 0.73) on the same data and features. A good reminder that a more complex ensembling method isn't automatically a better one, worth validating both rather than assuming.

## Stack
`pandas` / `numpy` for data wrangling, `scikit-learn` for baselines + CV + metrics, `xgboost` / `lightgbm` / `catboost` for the main models (GPU-accelerated), `optuna` for hyperparameter search, `matplotlib` / `seaborn` for all the plots.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook 24b0328_Summer_Anomaly.ipynb
```

The competition data (train/test parquet files) is not included in the repo. A GPU speeds up the boosting models but is
optional.

## Outputs

Running the notebook writes (not committed):
- `submission_final.csv` / `.parquet` — final test predictions
- `oof_predictions.csv` / `.parquet` — out-of-fold predictions for auditing

## License

[MIT](LICENSE)
