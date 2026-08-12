"""Batch prediction utility."""
import pandas as pd
import joblib
from pathlib import Path
from preprocessing import ChurnPreprocessor


class ChurnPredictor:
    """Load model and make churn predictions."""

    def __init__(self, model_dir: Path):
        self.model = joblib.load(model_dir / "churn_model.pkl")
        self.preprocessor = ChurnPreprocessor()
        self.preprocessor.load(model_dir / "preprocessor.pkl")

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return predictions with probability and risk level."""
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


if __name__ == "__main__":
    import numpy as np
    project_root = Path(__file__).parent.parent
    predictor = ChurnPredictor(project_root / "models")

    sample = pd.DataFrame({
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["No"],
        "Dependents": ["No"],
        "tenure": [2],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["No"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [70.0],
    })
    print(predictor.predict(sample))
