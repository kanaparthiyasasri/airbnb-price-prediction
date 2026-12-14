# Predicting Airbnb Nightly Prices

LDS7003M Artificial Intelligence and Machine Learning, group presentation (Component 2).

**Group:** Yasa Sri Kanaparthi (260179292), Dhatri Kavya Kollisetty (260215844), Lavanya Illuri (260160773)

We predict the average nightly price (USD) of an Airbnb listing from details known before it has any bookings, and compare five regression models.

## Dataset

*Global Airbnb Listings and Market Metrics (2026)*, Kadepurkar (2026), Kaggle, CC0 licence.
47,951 listings from 172 cities in 65 countries after cleaning. See `data/README.md` for download steps.

## Repository structure

```
LDS7003M_airbnb_price_regression.ipynb   main notebook, with outputs
analysis.py                              the same code as a Python script
requirements.txt                         Python packages
data/                                    put the Kaggle files here (not included)
outputs/figures/                         charts produced by the notebook
outputs/tables/                          result tables (CSV)
outputs/results.json                     key results
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook LDS7003M_airbnb_price_regression.ipynb
```

Or run everything from the command line:

```bash
python analysis.py
```

Options:

- `DATA_DIR=/path/to/data python analysis.py` if the data is in another folder.
- `QUICK=1 python analysis.py` for a short test run on 8,000 rows (about 3 minutes).

A full run takes about 40 minutes on a 2-core machine. The random seed is fixed at 42.

## Method

1. Data audit and cleaning: column-shifted rows, impossible prices, inconsistent labels, missing values, personal data.
2. Exploratory analysis: price distribution, correlations, outliers, VIF.
3. Removal of 28 leaky columns (`ttm_*`, `l90d_*`) that are derived from past prices.
4. Feature engineering: amenity flags, title keywords, ratios, log transforms, target encoding for city and country.
5. Five models with 5-fold cross-validation: Linear Regression, Ridge, SVR (RBF), Random Forest, HistGradientBoosting, plus a median baseline.
6. Feature selection: RFECV (Ridge), RFE (Random Forest), mutual information.
7. Hyperparameter tuning: GridSearchCV (Ridge, SVR) and RandomizedSearchCV (Random Forest, HistGradientBoosting).
8. Evaluation on a 20% hold-out set with RMSE, MAE and R², plus a corrected resampled t-test.
9. Learning curve, unseen-country cross-validation, error analysis, prediction intervals, leakage test, outlier sensitivity.
10. Permutation importance, partial dependence, privacy and ethics checks.

## Main results (hold-out set)

| Model | RMSE (log) | MAE (log) | R² |
|---|---|---|---|
| HistGradientBoosting | 0.325 | 0.240 | 0.863 |
| Random Forest | 0.352 | 0.260 | 0.838 |
| SVR (RBF) | 0.378 | 0.284 | 0.814 |
| Ridge | 0.401 | 0.302 | 0.791 |
| Median baseline | 0.876 | 0.707 | 0.000 |

On countries the model has not seen, R² falls to about 0.55.
