# Predictive Maintenance: Remaining Useful Life of Turbofan Engines

How many more flights can this engine make before it fails? This project predicts the **Remaining Useful Life (RUL)** of aircraft engines from their sensor readings, using the NASA C-MAPSS benchmark. It covers the full path from raw data to a served model:

- exploratory analysis;
- leak-free feature engineering;
- a fair comparison of five models under grouped cross-validation;
- SHAP explanations;
- a REST API, an interactive dashboard, Docker, tests and CI.

![Prediction over the life of unseen test engines](reports/figures/results_engine_trajectory.png)

## Results

Test RMSE (in cycles) on the four official C-MAPSS test sets, scored at each engine's last observed cycle with RUL capped at 125. Lower is better.

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Mean baseline | 41.94 | 44.93 | 43.70 | 45.57 |
| Ridge regression | 15.51 | 15.68 | 16.53 | 18.86 |
| Random forest | 12.56 | 13.11 | 13.24 | 14.23 |
| **LightGBM** | **11.69** | **12.66** | **12.40** | **12.97** |
| 1D-CNN (PyTorch) | 16.24 | 17.90 | 17.71 | 20.71 |

LightGBM on engineered features is the best model on all four sub-datasets, and also on the asymmetric NASA scoring function, which punishes late failure predictions harder. The full tables, including NASA scores and 5-fold cross-validation (mean ± std), are in [reports/results.md](reports/results.md).

The cross-validation and test numbers agree closely: on FD001 the CV RMSE is 11.89 ± 0.53 and the test RMSE is 11.69. That agreement is evidence the evaluation does not leak.

![Model comparison](reports/figures/results_model_comparison.png)

### What I learned

- **Operating conditions hide the signal.** FD002 and FD004 mix six flight conditions, and each condition shifts every sensor by far more than wear does. Clustering the operating settings with K-means and z-scoring each sensor within its condition makes the degradation trend visible. The condition-normalised features let the same pipeline reach FD001-level accuracy on these harder subsets.

  ![Normalisation](reports/figures/eda_condition_normalisation.png)

- **Trend features beat raw readings.** The model relies most on short-window means (the current level, with noise removed) and 30-cycle slopes (how fast a sensor is drifting). See the SHAP summary below.
- **Deep learning did not win here.** With only 100–260 training engines per subset, the 1D-CNN generalised worse than gradient boosting on hand-built features. Better architectures and tuning could close the gap, but on small tabular-like data a strong boosted-tree baseline is hard to beat, and that is worth reporting honestly.
- **Capping the target matters.** Early in life an engine shows no measurable wear, so "125+ cycles left" is treated as a single healthy state, which is the standard practice in the literature. Without the cap, the model would be asked to predict something the sensors cannot reveal.

## Explainability

SHAP values for the FD001 LightGBM model on the test engines:

![SHAP summary](reports/figures/shap_summary.png)

- High readings of `s4` (LPT outlet temperature) and `s11` (HPC outlet static pressure) push the predicted RUL down, matching the sensor trends found in the EDA.
- `cycle`, the engine's age, also matters. It is legitimately known at prediction time.

The dashboard shows a per-engine SHAP waterfall for each prediction.

## Method

```
raw sensors ──► per-condition z-score ──► trailing-window features ──► model ──► RUL ──► status band
                (K-means on op settings,   mean / std / slope over
                 fitted on train only)     5, 15, 30 cycles (past only)
```

- **No leakage.** Everything learned from data (condition clusters, sensor statistics, which sensors are constant) is fitted on training engines only. All window features look backwards only. A unit test checks that cutting off an engine's future cycles does not change any earlier feature.
- **Grouped validation.** 5-fold `GroupKFold` over engines, so no engine appears in both the training and the scoring data.
- **Test protocol.** Models are refitted on all training engines and scored on the official test set at each engine's last cycle, the way results are reported in the literature.
- **Metrics.** RMSE, MAE and the PHM08 NASA score.
- **Status bands** for maintenance planning: `critical` under 30 cycles left, `warning` under 75, otherwise `healthy`. These thresholds are a policy choice, not learned.

## Exploratory analysis

| | |
|---|---|
| ![Sensor trends](reports/figures/eda_sensor_trends.png) | ![Correlation](reports/figures/eda_sensor_correlation.png) |

- Six of the 21 sensors are (almost) constant in FD001 and are dropped automatically.
- The informative sensors drift steadily as failure approaches.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[deep,explain,serve,app,dev]"

python scripts/download_data.py       # C-MAPSS files -> data/raw/ (row counts verified)
python -m pdm.train                   # CV + test evaluation of all models -> reports/, models/
python scripts/eda.py                 # EDA figures
python scripts/explain.py             # result + SHAP figures
```

`python -m pdm.train --subsets FD001 --skip-cnn` gives a fast run of a few minutes.

### Dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard has:
- a fleet overview sorted by urgency;
- each engine's predicted RUL over its life against the truth;
- a SHAP explanation of the latest prediction.

### REST API

```bash
uvicorn pdm.api:app --reload          # interactive docs at http://127.0.0.1:8000/docs
```

```http
POST /predict
{ "unit": 34, "cycles": [ { "cycle": 1, "op1": -0.0007, "op2": -0.0004, "op3": 100.0,
                            "sensors": [518.67, 641.82, ...21 values...] }, ... ] }

→ { "unit": 34, "last_cycle": 203, "predicted_rul": 5.6, "status": "critical", "model": "lightgbm_FD001" }
```

The input is validated: exactly 21 sensors, unique cycle numbers, and at most 5,000 cycles. Set `PDM_MODEL` to serve another sub-dataset's model.

### Docker

```bash
python -m pdm.train --subsets FD001 --skip-cnn     # the image serves models/lightgbm_FD001.joblib
docker build -t rul-api .
docker run -p 8000:8000 rul-api
```

### Tests

```bash
pytest
```

The tests use synthetic engines, so they run without the dataset. They cover:
- RUL labelling;
- metrics;
- feature leakage;
- condition normalisation;
- sequence windowing;
- the API.

GitHub Actions runs them on Python 3.10–3.12.

## Project layout

```
src/pdm/
  data.py        loading C-MAPSS, RUL labels (train: run-to-failure; test: from RUL file)
  features.py    condition normalisation, trailing-window features, CNN sequences
  models.py      baselines, random forest, LightGBM, 1D-CNN (PyTorch)
  metrics.py     RMSE, MAE, NASA score
  train.py       grouped CV + official test evaluation, saves models and reports
  predict.py     inference + health status bands
  api.py         FastAPI service
app/dashboard.py Streamlit dashboard
scripts/         download_data.py, eda.py, explain.py
reports/         results.md, metrics.json, figures/
tests/           pytest suite (synthetic data)
```

## Data

The data is the NASA C-MAPSS Turbofan Engine Degradation Simulation dataset (A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008), from the NASA Prognostics Center of Excellence Data Repository.

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 249 | 248 | 6 | 2 |

The data files are not committed. `scripts/download_data.py` fetches them.
