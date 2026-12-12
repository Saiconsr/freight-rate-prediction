# Spotter.AI Freight Rate Prediction Assessment

A reproducible machine-learning solution for the Spotter.AI Machine Learning Engineer freight-rate prediction assessment. The workflow includes exploratory data analysis (EDA), data-quality handling, time-aware validation, CatBoost regression, final predictions, and the required December chart.

## Project contents

- `eda.py` — performs EDA and creates five visualizations plus Markdown/JSON findings.
- `eda/figures/` — target distribution, rate-versus-distance, equipment rate-per-mile, monthly trend, and data-quality charts.
- `eda/eda_summary.md` — concise, data-backed EDA findings.
- `train_predict.py` — feature engineering, rolling temporal validation, CatBoost training, and predictions for the validation and December inputs. It also runs EDA automatically and saves a copy under `outputs/eda/`.
- `score.py` — the supplied assessment scorer; validates both output files and creates the fixed December chart.
- `requirements.txt` — Python dependencies.
- `reports/assessment_report.pdf` — technical report with EDA visualizations, modelling approach, validation results, and December chart.
- `scorer_results/candidate_december.png` — December chart produced by the supplied scorer.

The assessment-provided CSV files and per-load predictions are intentionally excluded from this public repository. Place the original input CSVs in `data/` locally. Submit `validation_predictions.csv` separately as required by the assessment.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Input data

Place these assessment-provided files in `data/`:

```text
data/
├── train_test.csv
├── validation.csv
├── validation_predictions_template.csv
└── december_chart_inputs.csv
```

The CSV files are excluded from Git by `.gitignore`.

## Run EDA

```bash
python eda.py --train data/train_test.csv --output-dir eda
```

The EDA explores the posted-rate distribution, distance relationship, equipment-level rate-per-mile distributions, monthly rate-per-mile movement, and missing/invalid values. It writes five PNG charts, `eda_summary.md`, and `eda_summary.json`.

### Main EDA findings

- The development data contains 48,000 labeled loads from 2025-01-01 to 2025-10-31.
- Posted rate is right-skewed (skewness 1.90); median is $2,030.76 and mean is $2,373.98. The 103 rates above $10,000 were retained because the available fields do not establish that they are errors.
- Distance and posted rate have a strong positive Pearson correlation (0.909), supporting distance-aware features and the rate-per-mile target transformation.
- Median rate per mile differs by equipment: Reefer $2.31, Flatbed $2.22, and Dry Van $2.05.
- Data-quality checks found 300 missing weights, 292 non-positive weights, and 374 missing market-index values. Non-positive weights are converted to missing and flagged; CatBoost handles numeric missing values natively.
- No duplicate full rows were found. The 64 city names have consistent coordinates in the development data.

### EDA visual highlights

**Posted-rate distribution:** the target is right-skewed, so high-rate observations are visible and retained rather than automatically removed.

![Posted-rate distribution](eda/figures/01_posted_rate_distribution.png)

**Distance relationship:** posted rate has a strong positive association with distance (Pearson r = 0.909).

![Posted rate versus distance](eda/figures/02_rate_vs_distance.png)

**Equipment differences:** median rate per mile differs across Reefer, Flatbed, and Dry Van loads.

![Rate per mile by equipment](eda/figures/03_equipment_rate_per_mile.png)

Additional monthly-trend and data-quality charts are available in `eda/figures/`.

## Train, validate, and generate predictions

```bash
python train_predict.py --data-dir data --output-dir outputs
```

This command runs EDA automatically, creates route/geospatial/calendar/weight features, performs three expanding-window validation folds, trains the final models, and writes:

- `outputs/validation_predictions.csv` — exactly `load_id,predicted_rate` for all 12,000 validation loads.
- `outputs/december_chart_inputs.csv` — the 31 December inputs with `predicted_rate` populated.
- `outputs/metrics.json` and `outputs/rolling_cv_metrics.csv` — holdout and rolling validation metrics.
- `outputs/feature_importance.csv` — model feature importance.
- `outputs/validation_model.cbm` and `outputs/december_model.cbm` — fitted CatBoost models.
- `outputs/eda/` — EDA summary and charts generated during the training run.

### Validation design

The primary chronological holdout trains on 2025-01-01 through 2025-08-31 (38,477 rows) and evaluates on 2025-09-01 through 2025-10-31 (9,523 rows). Two earlier expanding-window folds evaluate May–June and July–August. This avoids random splitting and better reflects prediction on future-dated loads. The final model iteration count is based on the median best iteration across the three folds, then the model is refit on all labeled rows.

The target is `posted_rate / distance`; predictions are multiplied by distance to recover the dollar rate. CatBoost is used because it supports categorical features and missing numeric values while learning nonlinear feature interactions.

## Run the supplied scorer

```bash
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv --output-dir scorer_results
```

The scorer checks the 12,000 validation IDs, required columns, positive predictions, and the 31 fixed December dates and route inputs. It then writes `scorer_results/candidate_december.png`. The supplied scorer does not calculate hidden-validation accuracy; Spotter.AI calculates final metrics after submission.

## Internal chronological holdout results

| Model | MAE | RMSE | MAPE | R² |
|---|---:|---:|---:|---:|
| CatBoost — full features | $105.49 | $631.54 | 4.71% | 0.829 |
| Equipment median rate/mile baseline | $229.10 | $670.66 | 10.49% | 0.807 |
| CatBoost — December-available features | $107.35 | $631.30 | 4.76% | 0.829 |

The full-feature CatBoost model reduced MAE by approximately 54.0% versus the equipment-specific median baseline on the same September–October holdout. These are internal historical holdout estimates, not Spotter.AI's final score on the 12,000 unseen loads.
