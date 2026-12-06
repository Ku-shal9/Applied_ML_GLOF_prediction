# Monitoring Plan

A glacial lake model trained on `2017–2024` inventories won't throw an exception when melt accelerates or cloud cover distorts a polygon. It'll silently emit overconfident probabilities instead. This plan connects pre-inference code guards, drift tracking, slice evaluation, MLflow logging, and container health checks.

## 1. Pre-Inference Input Checks (`src/predict.py`)

Before calling `predict_proba()`, `validate_inputs()` in `src/predict.py` blocks malformed batches by verifying that all five `FEATURES` columns exist, contain no `NaN` values, and satisfy strictly positive `mean_depth` and `volume_dam` bounds. Because `src/data.py` drops missing rows during training rather than imputing them, quarantine rejected rows for manual satellite inspection.

Compare incoming seasonal distributions against `data/glof_clean.csv` (`11,904` rows):

| Feature | Reference Min | Reference Median | Reference Max | Alert Condition |
|---|---|---|---|---|
| `mean_depth` | `6.90 m` | `15.92 m` | `52.63 m` | Value `<= 0` or `> 60 m` |
| `volume_dam` | `0.12` | `3.85` | `6,373.96` | Value `<= 0` |
| `volume_gap` | `-0.09` | `0.005` | `68.25` | Share `< -0.5` exceeds `5%` |
| `uncertainty_frac` | `0.027` | `0.334` | `1.272` | Batch median `> 0.60` (noisy imagery) |
| `expansion_frac` | `-2.30` | `0.000` | `31.19` | `> 10%` of lakes jump above `0.50` |

Spikes in `uncertainty_frac` usually point to mountain shadows or seasonal lake ice rather than real geomorphic change.

## 2. Feature & Prediction Drift

After each summer ablation update, compute Population Stability Index (PSI) for all five inputs against the training split; investigate when any feature crosses `PSI > 0.20`, starting with `mean_depth` (`28.2%` Gini importance) and `expansion_frac` (`27.3%`).

Track the positive alert rate at `THRESHOLD = 0.50` against the historical `1.91%` positive prevalence (`227 / 11,904`). If a batch flags fewer than `0.5%` or more than `5.0%` of lakes as critical, hold automated watchlists until a hydrologist audits the top `20` polygons by hand.

## 3. CV Spread, Slice Evaluation & MLflow Tracking

You can't wait 50 years for an outburst flood to verify recall. At the end of each melt season, hydrologists confirm whether expanding lakes moved toward the `0.50 km²` threshold, update validation labels, and run:

```bash
python -m src.evaluate
```

The script checks 5-fold `StratifiedGroupKFold` CV spread, held-out confusion counts (`tn=2392, fp=5, fn=4, tp=32`), PR-AUC vs baseline (`0.9142` vs `0.0148`), and both median `expansion_frac` slices (`low_expansion` keeps `0` false positives across `1,370` stable lakes; `high_expansion` carries all `36` positives at `0.865` precision and `0.889` recall).

Every training pass logs parameters, CV mean/std spread, test PR-AUC/F1/precision/recall, and serialized artifacts (`models/model.joblib`, `models/model.json`) to `sqlite:///mlflow.db` under experiment `glof-critical-area`. Launch MLflow UI on port `5001` (avoiding macOS AirPlay Receiver on `5000`) to track runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

## 4. Retraining Triggers & Rollback

Trigger `python -m src.train` when any condition fires:

- Cohort recall drops below `0.80`, or precision drops below `0.75`.
- Any metric falls more than two standard deviations below CV baseline (`PR-AUC < 0.894`, `F1 < 0.791`, `Recall < 0.734`).
- New satellite inventories add at least `500` unseen `lake_id` basins, or two consecutive seasons exceed `PSI > 0.20`.

If a retrained model degrades staging slices, pull the prior `model.joblib` and `model.json` artifacts from the previous `final-rf` run in `mlflow.db` and rebuild the Docker image.

## 5. Serving & Container Health

`Dockerfile` defines a `HEALTHCHECK` probing `http://localhost:8501/_stcore/health` every `30s`; orchestrators restart any `bambo9/glof-prediction-app:latest` container after three failures. Watch container RSS memory while `@st.cache_resource` holds the Random Forest pipeline in RAM and Plotly builds 24-frame breach waves per user session.
