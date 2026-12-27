"""Score a trained model on the held-out test set."""

import joblib
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import MODEL_PATH
from data import load_data, split_data


def score_model(model, x_test, y_test):
    probability = model.predict_proba(x_test)[:, 1]
    prediction = model.predict(x_test)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probability)), 4),
        "accuracy": round(float(accuracy_score(y_test, prediction)), 4),
        "precision": round(float(precision_score(y_test, prediction)), 4),
        "recall": round(float(recall_score(y_test, prediction)), 4),
        "f1": round(float(f1_score(y_test, prediction)), 4),
        "confusion_matrix": confusion_matrix(y_test, prediction).tolist(),
    }


def print_report(metrics):
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    print("Confusion matrix [[true 0, false 1], [false 0, true 1]]:")
    for row in metrics["confusion_matrix"]:
        print(row)


if __name__ == "__main__":
    data = load_data()
    _, x_test, _, y_test = split_data(data)
    trained = joblib.load(MODEL_PATH)
    print_report(score_model(trained, x_test, y_test))
