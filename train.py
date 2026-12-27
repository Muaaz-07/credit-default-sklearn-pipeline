"""Train the pipeline, tune it, and save the final model."""

import json

import joblib

from config import METRICS_PATH, MODEL_PATH
from data import load_data, save_cleaned, split_data, summary
from evaluate import print_report, score_model
from pipeline import build_search


def main():
    data = load_data()
    print(summary(data))
    save_cleaned(data)

    x_train, x_test, y_train, y_test = split_data(data)
    print(f"Train: {len(x_train)} rows")
    print(f"Test:  {len(x_test)} rows")

    search = build_search()
    search.fit(x_train, y_train)

    print(f"Best params: {search.best_params_}")
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")

    metrics = score_model(search.best_estimator_, x_test, y_test)
    print_report(metrics)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)

    result = {
        "best_params": search.best_params_,
        "cv_roc_auc": round(float(search.best_score_), 4),
        "test": metrics,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "data": summary(data),
    }
    METRICS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
