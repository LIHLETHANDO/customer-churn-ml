"""Unit tests for preprocessing."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from preprocessing import ChurnPreprocessor


def make_df(n=100, seed=42):
    np.random.seed(seed)
    return pd.DataFrame({
        "customerID": [f"C{i}" for i in range(n)],
        "gender": np.random.choice(["Male", "Female"], n),
        "SeniorCitizen": np.random.randint(0, 2, n),
        "Partner": np.random.choice(["Yes", "No"], n),
        "Dependents": np.random.choice(["Yes", "No"], n),
        "tenure": np.random.randint(1, 73, n),
        "PhoneService": np.random.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines": np.random.choice(["Yes", "No"], n),
        "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": np.random.choice(["Yes", "No"], n),
        "OnlineBackup": np.random.choice(["Yes", "No"], n),
        "DeviceProtection": np.random.choice(["Yes", "No"], n),
        "TechSupport": np.random.choice(["Yes", "No"], n),
        "StreamingTV": np.random.choice(["Yes", "No"], n),
        "StreamingMovies": np.random.choice(["Yes", "No"], n),
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": np.random.choice(["Yes", "No"], n),
        "PaymentMethod": np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
        "MonthlyCharges": np.round(np.random.uniform(20, 110, n), 2),
        "TotalCharges": np.round(np.random.uniform(100, 5000, n), 2),
        "Churn": np.random.binomial(1, 0.3, n),
    })


def test_preprocessor_fit_transform():
    df = make_df(100)
    preprocessor = ChurnPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert "customerID" not in X_train.columns
    assert "TotalCharges" not in X_train.columns
    assert "Churn" not in X_train.columns


def test_preprocessor_transform_new():
    df_train = make_df(100, seed=1)
    preprocessor = ChurnPreprocessor()
    preprocessor.fit_transform(df_train)

    df_new = pd.DataFrame({
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["No"],
        "Dependents": ["No"],
        "tenure": [5],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["No"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["No"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [60.0],
    })
    X_new = preprocessor.transform(df_new)
    assert X_new.shape[0] == 1
    assert len(X_new.columns) == len(preprocessor.feature_columns)
