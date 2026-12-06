## train random forest model, compute group cv spread, log to mlflow, and save artifacts

import json
import logging

import joblib
import mlflow

try:
    from src.config import (
        CV_FOLDS,
        FEATURES,
        METADATA_PATH,
        MLFLOW_EXPERIMENT,
        MLFLOW_URI,
        MODEL_PATH,
        SEED,
        THRESHOLD,
    )
    from src.data import load_data, split_data
    from src.evaluate import compute_metrics, evaluate_cv
    from src.features import get_pipeline
except ImportError:
    from config import (
        CV_FOLDS,
        FEATURES,
        METADATA_PATH,
        MLFLOW_EXPERIMENT,
        MLFLOW_URI,
        MODEL_PATH,
        SEED,
        THRESHOLD,
    )
    from data import load_data, split_data
    from evaluate import compute_metrics, evaluate_cv
    from features import get_pipeline

logging.getLogger("mlflow").setLevel(logging.WARNING)


# run stratified group cv, fit pipeline, log to mlflow, and save artifacts
def main():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    X, y, groups = load_data()
    X_train, X_test, y_train, y_test, groups_train, groups_test = split_data(X, y, groups)

    cv_summary = evaluate_cv(get_pipeline(), X_train, y_train, groups_train, n_splits=CV_FOLDS)
    pipeline = get_pipeline()

    with mlflow.start_run(run_name="final-rf"):
        mlflow.log_params({
            "seed": SEED,
            "model": "random_forest",
            "smote": False,
            "threshold": THRESHOLD,
            "cv_strategy": f"StratifiedGroupKFold-{CV_FOLDS}",
            "split_strategy": "lake_stratified_group_80_20",
            "n_train_lakes": int(groups_train.nunique()),
            "n_test_lakes": int(groups_test.nunique()),
        })

        for metric_name, stats in cv_summary.items():
            mlflow.log_metric(f"cv_{metric_name}_mean", stats["mean"])
            mlflow.log_metric(f"cv_{metric_name}_std", stats["std"])

        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, proba)

        mlflow.log_metrics({
            "baseline_pr_auc": test_metrics["baseline_pr_auc"],
            "test_pr_auc": test_metrics["average_precision"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_accuracy": test_metrics["accuracy"],
        })

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)

        meta = {
            "model": "random_forest",
            "smote": False,
            "threshold": THRESHOLD,
            "cv_folds": CV_FOLDS,
            "features": FEATURES,
            "cv_metrics": cv_summary,
            "metrics": {
                "baseline_pr_auc": test_metrics["baseline_pr_auc"],
                "average_precision": test_metrics["average_precision"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "accuracy": test_metrics["accuracy"],
            },
            "confusion_matrix": {
                "tn": test_metrics["tn"],
                "fp": test_metrics["fp"],
                "fn": test_metrics["fn"],
                "tp": test_metrics["tp"],
            },
        }
        with open(METADATA_PATH, "w") as f:
            json.dump(meta, f, indent=2)

        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(METADATA_PATH))

    print("cv summary (mean +/- std):")
    for metric_name, stats in cv_summary.items():
        print(f"  {metric_name:18s}: {stats['mean']:.4f} +/- {stats['std']:.4f}")
    print("test metrics:", test_metrics)


if __name__ == "__main__":
    main()
