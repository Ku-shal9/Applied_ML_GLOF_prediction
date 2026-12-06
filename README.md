# GLOF Prediction

Binary classifier that flags glacial lakes likely to reach critical area (`0.50 km²`) within 50 years, paired with a Streamlit dashboard that runs a 60-minute moraine breach simulation.

Built on `11,904` lake-year records (`2,329` Himalayan lakes, `2017–2024`) with `227` positive events (`1.91%`) across `32` unique critical basins. See [CHARTER.md](CHARTER.md) for framing and [MONITORING.md](MONITORING.md) for post-deployment checks.

## Architecture

![Architecture Overview](docs/architecture.png)

`src/` splits config, leakage-checked data loading, training, evaluation, and validation-guarded inference from the Streamlit app. Every training run logs CV spread and held-out metrics to MLflow while saving `models/model.joblib` and `models/model.json`; the Dockerized UI serves port `8501` with a built-in health probe.

## Project Structure

```
├── data/
│   ├── build_ml_GLOF.csv        # raw catalog (11,904 rows × 16 cols)
│   └── glof_clean.csv           # cleaned catalog with derived ratios (26 cols)
├── docs/
│   ├── architecture.png         # white-canvas system overview
│   └── figures/                 # evaluation charts for notebooks and slides
├── notebooks/                   # EDA, leakage checks, model selection, plots
├── src/
│   ├── config.py                # paths, seed (42), 5 features, leakage list, threshold
│   ├── data.py                  # leakage assertions + lake-stratified grouped split
│   ├── features.py              # StandardScaler -> RandomForest pipeline
│   ├── train.py                 # 5-fold StratifiedGroupKFold CV, MLflow log, export
│   ├── evaluate.py              # CV fold spread, PR-AUC baseline, confusion matrix, slices
│   └── predict.py               # input validation + model scoring interface
├── models/
│   ├── model.joblib             # fitted scikit-learn pipeline
│   └── model.json               # CV spread, test metrics, confusion matrix metadata
├── app/
│   └── dashboard.py             # streamlit UI + plotly 60-min breach simulation
├── CHARTER.md                   # one-page project charter
├── MONITORING.md                # data, slice, and container monitoring plan
├── Dockerfile                   # python:3.13-slim + healthcheck on port 8501
└── requirements.txt
```

## Features & Leakage Guardrails

Only five morphometric inputs enter `StandardScaler` -> `RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)`:

| Feature | Units | What it captures |
|---|---|---|
| `mean_depth` | m | Water depth (`volume / area`) driving hydrostatic pressure |
| `volume_dam` | 10⁶ m³ | Dam bulk opposing water load (`volume * dam_height`) |
| `volume_gap` | ratio | Freeboard gap between lake volume and dam box |
| `uncertainty_frac` | ratio | Polygon area uncertainty normalized by lake area |
| `expansion_frac` | ratio | Annual area expansion normalized by lake area |

Target-derived and leakage columns (`yrs_to_critical_area`, `pct_of_critical_area`, `yrs_capped`, `already_past_critical`, `peak_discharge_m3s`) never enter training features; `src/data.py` asserts zero overlap at load time.

Two early failures shaped this pipeline:

- **Stratified lake grouping stopped leakage and split bias:** Random row splits leaked `1,459` identical lakes across train and test, while unstratified lake splits put `30` positive lakes in train and only `2` in test. Stratifying the `80/20` split at the `lake_id` level places `26` positive lakes in train (`191` rows) and `6` unseen positive lakes in test (`36` rows), with an explicit disjoint assertion.
- **No SMOTE:** Oversampling created unphysical lake geometries (deep basins paired with tiny dams), lowering test precision in our ablation runs (`0.865` without SMOTE vs `0.846` with SMOTE on the stratified lake holdout).

## Model Results & Evaluation

With `1.91%` positive prevalence (`0.0148` baseline PR-AUC on the test split), we evaluate with 5-fold `StratifiedGroupKFold` CV spread and held-out PR-AUC (`models/model.json`):

| Evaluation | PR-AUC | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Random Baseline (Test) | `0.0148` | `0.0148` | `n/a` | `n/a` |
| 5-Fold StratifiedGroupKFold CV | `0.9732 ± 0.0398` (`0.895–1.000`) | `0.9427 ± 0.0495` | `0.8695 ± 0.0679` | `0.9041 ± 0.0567` |
| Held-Out Grouped Test (`n=2,433`) | `0.9142` | `0.8649` | `0.8889` | `0.8767` |

Test confusion matrix across `466` unseen lakes: `TN = 2,392`, `FP = 5`, `FN = 4`, `TP = 32` (`99.63%` accuracy). Dataset limitation: only `32` unique lakes in the `11,904`-row catalog ever hit positive status, and lake volumes follow a deterministic area power law (`R² = 0.999`), which constrains real-world generalization headroom.

## Setup & Usage

Requires Python `3.13+`.

```bash
git clone https://github.com/Ku-shal9/Applied_ML_GLOF_prediction.git
cd Applied_ML_GLOF_prediction

python -m venv .env
source .env/bin/activate
pip install -r requirements.txt
```

Train the model, run 5-fold `StratifiedGroupKFold` CV, update `models/`, and log to MLflow:

```bash
python -m src.train
```

Print CV fold spread, held-out metrics, confusion counts, and `expansion_frac` median slices:

```bash
python -m src.evaluate
```

Score new observations in Python (`predict()` enforces column, `NaN`, and positive bound checks via `validate_inputs()`):

```python
import pandas as pd
from src.predict import load_model, predict

model = load_model("models/model.joblib")
sample = pd.DataFrame([{
    "mean_depth": 22.4,
    "volume_dam": 30.4,
    "volume_gap": 0.24,
    "uncertainty_frac": 0.17,
    "expansion_frac": 0.13,
}])

proba, pred = predict(sample, model=model)
print(f"Risk: {'Critical' if pred[0] == 1 else 'Safe'} ({proba[0]:.1%})")
```

## Experiment Tracking (MLflow)

`src/train.py` logs run parameters (`seed`, `cv_strategy`, `split_strategy`, lake counts), CV mean/std metrics (`cv_average_precision_mean/std`, `cv_f1_mean/std`), held-out test metrics (`baseline_pr_auc`, `test_pr_auc`, `test_precision`, `test_recall`, `test_f1`), and model artifacts to `sqlite:///mlflow.db` under experiment `glof-critical-area`.

Launch the UI from the repo root (port `5001` avoids macOS AirPlay Receiver returning `403` on port `5000`):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

## Dashboard & Docker

Run Streamlit locally:

```bash
streamlit run app/dashboard.py
```

The left panel outputs risk probability and feature importances; the right panel animates moraine crest erosion and surge arrival at a downstream settlement (`8.5 km`) over `0–60` minutes.

Or run the published Docker image (`python:3.13-slim`, port `8501`, built-in `_stcore/health` check):

```bash
docker pull bambo9/glof-prediction-app:latest
docker run -p 8501:8501 bambo9/glof-prediction-app:latest
```

Build locally instead:

```bash
docker build -t glof-prediction-app .
docker run -p 8501:8501 glof-prediction-app
```

Open `http://localhost:8501` once running.

## Branches

- `main`: unified release with docs, production modules, model artifacts, and Docker setup
- `eda-data-prep`: data understanding, leakage diagnosis, and cleaning notebooks
- `model_experimentation`: model screening, SMOTE comparison, and MLflow logging
- `scripts`: decoupled `src/` pipeline and serialized `models/`
- `app`: Streamlit simulation dashboard and container config
