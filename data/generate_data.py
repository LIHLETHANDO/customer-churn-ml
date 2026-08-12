"""Generate synthetic telecom customer churn dataset."""
import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)
N = 5000

# Customer IDs
customer_id = [f"CUST-{i:05d}" for i in range(N)]

# Demographics
age = np.random.randint(18, 75, N)
gender = np.random.choice(["Male", "Female"], N)
married = np.random.choice(["Yes", "No"], N, p=[0.55, 0.45])
dependents = np.random.choice(["Yes", "No"], N, p=[0.35, 0.65])

# Account info
tenure = np.random.randint(1, 73, N)
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20]
)
paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.65, 0.35])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    N,
    p=[0.40, 0.15, 0.25, 0.20],
)

# Services
phone_service = np.random.choice(["Yes", "No"], N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "Yes",
    np.random.choice(["Yes", "No"], N, p=[0.45, 0.55]),
    "No",
)
internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.20]
)
online_security = np.where(
    internet_service != "No",
    np.random.choice(["Yes", "No"], N, p=[0.30, 0.70]),
    "No",
)
online_backup = np.where(
    internet_service != "No",
    np.random.choice(["Yes", "No"], N, p=[0.40, 0.60]),
    "No",
)
device_protection = np.where(
    internet_service != "No",
    np.random.choice(["Yes", "No"], N, p=[0.35, 0.65]),
    "No",
)
tech_support = np.where(
    internet_service != "No",
    np.random.choice(["Yes", "No"], N, p=[0.30, 0.70]),
    "No",
)
streaming_tv = np.where(
    internet_service != "No",
    np.random.choice(["Yes", "No"], N, p=[0.50, 0.50]),
    "No",
)
streaming_movies = np.where(
    internet_service != "No",
    np.random.choice(["Yes", "No"], N, p=[0.50, 0.50]),
    "No",
)

# Charges
monthly_charges = np.where(
    internet_service == "Fiber optic",
    np.random.normal(85, 15, N),
    np.where(
        internet_service == "DSL",
        np.random.normal(55, 12, N),
        np.random.normal(25, 8, N),
    ),
)
monthly_charges = np.clip(monthly_charges, 15, 120)
monthly_charges = np.round(monthly_charges, 2)

total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 50, N), 2)
total_charges = np.clip(total_charges, 0, None)

# Churn target (engineered to reflect realistic patterns)
churn_prob = np.zeros(N)
churn_prob += (contract == "Month-to-month") * 0.25
churn_prob += (contract == "One year") * 0.08
churn_prob += (contract == "Two year") * 0.03
churn_prob += (tenure < 12) * 0.15
churn_prob += (tenure > 48) * -0.10
churn_prob += (monthly_charges > 80) * 0.15
churn_prob += (payment_method == "Electronic check") * 0.12
churn_prob += (tech_support == "No") * 0.08
churn_prob += (online_security == "No") * 0.08
churn_prob += (internet_service == "Fiber optic") * 0.10
churn_prob += (married == "No") * 0.05
churn_prob += (dependents == "No") * 0.05
churn_prob = np.clip(churn_prob, 0.05, 0.95)

churn = np.random.binomial(1, churn_prob)

df = pd.DataFrame(
    {
        "customerID": customer_id,
        "gender": gender,
        "SeniorCitizen": (age >= 65).astype(int),
        "Partner": married,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn,
    }
)

df.to_csv(Path(__file__).parent / "customer_churn.csv", index=False)
print(f"Generated {N} records at {Path(__file__).parent / 'customer_churn.csv'}")
