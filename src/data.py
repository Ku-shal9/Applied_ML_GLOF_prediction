## data loading, leakage guardrails, and lake-stratified grouped splitting

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src.config import DATA_PATH, FEATURES, GROUP_COL, LEAKAGE_COLS, SEED, TARGET
except ImportError:
    from config import DATA_PATH, FEATURES, GROUP_COL, LEAKAGE_COLS, SEED, TARGET


# load dataset, verify zero leakage columns in features, and drop missing rows
def load_data(path=DATA_PATH):
    leaked = set(FEATURES) & set(LEAKAGE_COLS)
    assert not leaked, f"target or leakage columns found in features: {sorted(leaked)}"

    data = pd.read_csv(path)
    cols = FEATURES + [TARGET]
    data = data.dropna(subset=cols).reset_index(drop=True)
    X = data[FEATURES]
    y = data[TARGET]
    groups = data[GROUP_COL] if GROUP_COL in data.columns else pd.Series(np.arange(len(data)))
    return X, y, groups


# split data by lake_id stratified on lake-level hazard status to prevent leakage
def split_data(X, y, groups, test_size=0.2):
    lake_targets = pd.DataFrame({"lake": groups, "target": y}).groupby("lake", as_index=False)["target"].max()
    stratify_col = lake_targets["target"] if lake_targets["target"].value_counts().min() >= 2 else None
    train_lakes, _ = train_test_split(
        lake_targets["lake"].tolist(),
        test_size=test_size,
        random_state=SEED,
        stratify=stratify_col,
    )
    train_mask = groups.isin(train_lakes)
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]
    groups_train, groups_test = groups[train_mask], groups[~train_mask]

    assert set(groups_train).isdisjoint(set(groups_test)), "lake_id leakage detected between train and test"
    return X_train, X_test, y_train, y_test, groups_train, groups_test
