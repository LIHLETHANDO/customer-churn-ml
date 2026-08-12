"""Prediction wrapper for API."""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
import joblib
from preprocessing import ChurnPreprocessor


class ChurnPredictor:
    """Load model and make churn predictions."""

    def __init__(self, model_dir: Path | None = None):
        if model_dir is None:
            model_dir = Path(__file__).parent.parent / "models"
        self.model_dir = model_dir
        self.model = None
        self.preprocessor = None

    def load(self):
        self.model = joblib.load(self.model_dir / "churn_model.pkl")
        self.preprocessor = ChurnPreprocessor()
        self.preprocessor.load(self.model_dir / "preprocessor.pkl")

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return predictions with probability and risk level."""
        if self.model is None:
            raise RuntimeError("Predictor not loaded. Call load() first.")
        X = self.preprocessor.transform(df)
        proba = self.model.predict_proba(X)[:, 1]
        pred = (proba >= 0.5).astype(int)

        def risk_label(p):
            if p >= 0.75:
                return "High"
            elif p >= 0.5:
                return "Medium"
            else:
                return "Low"

        results = pd.DataFrame({
            "churn_prediction": pred,
            "churn_probability": np.round(proba, 4),
            "risk_level": [risk_label(p) for p in proba],
        })
        return results
