"""Train and compare ML models for churn prediction."""
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
from src.preprocessing import ChurnPreprocessor
import warnings
warnings.filterwarnings("ignore")


def train_models(data_path: Path, output_dir: Path):
    """Train Logistic Regression, Random Forest, and XGBoost."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records")

    # Preprocess
    preprocessor = ChurnPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
    preprocessor.save(output_dir / "preprocessor.pkl")
    print(f"Features: {len(preprocessor.feature_columns)}")

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_split=5,
            random_state=42, n_jobs=-1
        ),
    }

    # Try XGBoost if available
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            eval_metric="logloss", use_label_encoder=False
        )
    except ImportError:
        print("XGBoost not installed, skipping")

    results = {}
    best_model_name = None
    best_auc = 0.0

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)

        results[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1:        {f1:.4f}")
        print(f"  ROC-AUC:   {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_model_name = name
            joblib.dump(model, output_dir / "churn_model.pkl")

    # Save metrics
    results["best_model"] = best_model_name
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nBest model: {best_model_name} (ROC-AUC={best_auc:.4f})")
    print(f"Saved to {output_dir}")
    return results


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    train_models(
        data_path=project_root / "data" / "customer_churn.csv",
        output_dir=project_root / "models"
    )
