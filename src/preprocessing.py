"""Data preprocessing pipeline for customer churn prediction."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
from pathlib import Path


class ChurnPreprocessor:
    """End-to-end preprocessing for churn data."""

    DROP_COLS = ["customerID", "TotalCharges"]
    TARGET = "Churn"
    BINARY_COLS = [
        "gender", "Partner", "Dependents", "PhoneService",
        "PaperlessBilling",
    ]
    CATEGORICAL_COLS = [
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract",
        "PaymentMethod",
    ]
    NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges"]

    def __init__(self):
        self.pipeline = None
        self.label_encoders = {}

    def fit_transform(self, df: pd.DataFrame) -> tuple:
        """Fit preprocessing and return X, y, X_test, y_test."""
        df = df.copy()

        # Drop ID and derived columns
        df = df.drop(columns=[c for c in self.DROP_COLS if c in df.columns], errors="ignore")

        # Handle missing values
        df[self.NUMERIC_COLS] = df[self.NUMERIC_COLS].replace(" ", np.nan)
        df[self.NUMERIC_COLS] = df[self.NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
        df[self.NUMERIC_COLS] = df[self.NUMERIC_COLS].fillna(df[self.NUMERIC_COLS].median())

        # Separate target
        y = df[self.TARGET].astype(int)
        X = df.drop(columns=[self.TARGET])

        # Binary encoding (Yes/No -> 1/0, Male/Female -> 1/0)
        for col in self.BINARY_COLS:
            if col in X.columns:
                X[col] = X[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})
                X[col] = X[col].fillna(0).astype(int)

        # One-hot encode categorical
        X = pd.get_dummies(X, columns=self.CATEGORICAL_COLS, drop_first=True)

        # Scale numeric
        scaler = StandardScaler()
        X[self.NUMERIC_COLS] = scaler.fit_transform(X[self.NUMERIC_COLS])
        self.scaler = scaler
        self.feature_columns = X.columns.tolist()

        # Train-test split
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        return X_train, X_test, y_train, y_test

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted preprocessing."""
        df = df.copy()
        df = df.drop(columns=[c for c in self.DROP_COLS if c in df.columns], errors="ignore")

        if self.TARGET in df.columns:
            df = df.drop(columns=[self.TARGET])

        df[self.NUMERIC_COLS] = df[self.NUMERIC_COLS].replace(" ", np.nan)
        df[self.NUMERIC_COLS] = df[self.NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
        df[self.NUMERIC_COLS] = df[self.NUMERIC_COLS].fillna(df[self.NUMERIC_COLS].median())

        for col in self.BINARY_COLS:
            if col in df.columns:
                df[col] = df[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})
                df[col] = df[col].fillna(0).astype(int)

        df = pd.get_dummies(df, columns=self.CATEGORICAL_COLS, drop_first=True)

        # Align columns with training
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_columns]

        df[self.NUMERIC_COLS] = self.scaler.transform(df[self.NUMERIC_COLS])
        return df

    def save(self, path: Path):
        joblib.dump({"scaler": self.scaler, "feature_columns": self.feature_columns}, path)

    def load(self, path: Path):
        data = joblib.load(path)
        self.scaler = data["scaler"]
        self.feature_columns = data["feature_columns"]
