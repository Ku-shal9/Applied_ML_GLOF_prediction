# Project Charter: GLOF Watch Classification

**Decision:** Flag which Himalayan glacial lakes need active hazard watch because they cross critical area (`0.50 km²`) within 50 years (`glof_within_50yr = 1`).
**Owner:** DHM / NDRRMA hydrologist triaging annual satellite lake inventories ahead of ablation-season field surveys.
**Unit of Analysis:** One lake in one year (`11,904` rows across `2,329` unique lakes, `2017–2024`; `32` unique lakes reach positive hazard status across `227` rows, `1.91%`).

## Why Binary Watch Replaced Regression

Two continuous targets in `data/build_ml_GLOF.csv` failed during exploratory analysis (`notebooks/01_data_understanding.ipynb`):

- **`peak_discharge_m3s` leaks a hydraulic formula:** Volume alone explains `82%` of discharge variance, and adding dam height pushes `R²` to `0.89`. Predicting discharge just recovers a known dam-break equation.
- **`yrs_to_critical_area` hits a 500-year ceiling:** Exactly `90.6%` of rows (`10,788` of `11,904`) sit capped at `500`, which codes "outside the forecast window" rather than an empirical wait time.

Converting `yrs_to_critical_area < 50` into a binary watch flag removes the censoring spike and matches the actual triage call.

## Data, Features, and Leakage Rules

Only five morphometric ratios enter the model (`src/config.py`): `mean_depth`, `volume_dam`, `volume_gap`, `uncertainty_frac`, and `expansion_frac`. Both `load_data()` and `split_data()` in `src/data.py` enforce leakage checks in code:

- `load_data()` asserts zero overlap between `FEATURES` and `LEAKAGE_COLS` (`yrs_to_critical_area`, `pct_of_critical_area`, `yrs_capped`, `already_past_critical`, `peak_discharge_m3s`, `glof_within_50yr`).
- `split_data()` stratifies at the `lake_id` level (`26` positive lakes in train, `6` in test) and asserts zero lake overlap between partitions, eliminating the `1,459`-lake leakage seen in naive random splits.

## Baselines, Cost Tradeoff, and Targets

Predicting `0` everywhere scores `98.1%` accuracy and `0.00` recall; a random ranking gives `0.0148` PR-AUC on the test split. Missing an outburst watch (`FN`) risks downstream mountain settlements, while false alarms (`FP`) send survey teams to stable moraines. Because only `1.91%` of rows are positive, we track PR-AUC, precision, recall, and F1 across 5-fold `StratifiedGroupKFold` CV (`src/evaluate.py`) rather than relying on ROC-AUC. Our locked Random Forest (`class_weight="balanced"`, no SMOTE) records `0.973 ± 0.040` CV PR-AUC and `0.904 ± 0.057` CV F1 (`0.914` PR-AUC, `0.865` precision, `0.889` recall, `0.877` F1 on held-out lakes).

## Out of Scope

This classifier screens basin expansion hazard; it doesn't replace downstream hydraulic flood routing, geotechnical moraine core drilling, or daily SAR avalanche monitoring. The Plotly curve in `app/dashboard.py` depicts breach mechanics rather than a site-calibrated flood map.
