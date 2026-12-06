## stratified group cv, test-set metrics, confusion matrix, and slice evaluation

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

try:
    from src.config import CV_FOLDS, MODEL_PATH, THRESHOLD
    from src.data import load_data, split_data
    from src.features import get_pipeline
except ImportError:
    from config import CV_FOLDS, MODEL_PATH, THRESHOLD
    from data import load_data, split_data
    from features import get_pipeline


# compute imbalanced classification metrics and confusion counts for a subset
def compute_metrics(y_true, proba):
    pred = (proba >= THRESHOLD).astype(int)
    has_both_classes = y_true.nunique() > 1
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "baseline_pr_auc": round(float(y_true.mean()), 4),
        "average_precision": round(float(average_precision_score(y_true, proba)), 4) if has_both_classes else None,
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4) if has_both_classes else None,
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# compute stratified group k-fold cross-validation mean, std, and fold range
def evaluate_cv(pipeline, X_train, y_train, groups_train, n_splits=CV_FOLDS):
    cv = StratifiedGroupKFold(n_splits=n_splits)
    scoring = ["average_precision", "precision", "recall", "f1"]
    res = cross_validate(pipeline, X_train, y_train, groups=groups_train, cv=cv, scoring=scoring, n_jobs=-1)
    summary = {}
    for metric in scoring:
        vals = res[f"test_{metric}"]
        summary[metric] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
            "folds": [round(float(v), 4) for v in vals],
        }
    return summary


# evaluate cv fold spread, held-out test set, and expansion_frac median slices
def main():
    pipeline = joblib.load(MODEL_PATH)
    X, y, groups = load_data()
    X_train, X_test, y_train, y_test, groups_train, _ = split_data(X, y, groups)

    cv_summary = evaluate_cv(get_pipeline(), X_train, y_train, groups_train)
    print(f"{CV_FOLDS}-fold stratified group cv spread:")
    for name, stats in cv_summary.items():
        print(f"  {name:18s}: {stats['mean']:.4f} +/- {stats['std']:.4f} (range {stats['min']:.4f}..{stats['max']:.4f})")

    proba = pipeline.predict_proba(X_test)[:, 1]
    print("\noverall test metrics:", compute_metrics(y_test, proba))

    # slice evaluation across expansion_frac median
    median_exp = X_test["expansion_frac"].median()
    slices = {
        "low_expansion": X_test["expansion_frac"] <= median_exp,
        "high_expansion": X_test["expansion_frac"] > median_exp,
    }
    rows = []
    for name, mask in slices.items():
        row = compute_metrics(y_test[mask], proba[mask])
        row["slice"] = name
        rows.append(row)
    print("\nslice metrics:")
    print(pd.DataFrame(rows).set_index("slice"))


if __name__ == "__main__":
    main()
