# Customer Churn Prediction Platform

End-to-end machine learning pipeline for predicting customer churn in a telecom scenario.

## Tech Stack

- **Python 3.10+** — ML development
- **Pandas / NumPy** — Data processing
- **Scikit-learn** — Machine learning (Logistic Regression, Random Forest)
- **XGBoost** — Gradient boosting model (optional)
- **FastAPI** — REST API for real-time predictions
- **Docker** — Containerization
- **GitHub Actions** — CI/CD pipeline
- **pytest** — Unit & integration tests

## Project Structure

```
customer-churn-ml/
├── data/
│   ├── generate_data.py          # Synthetic dataset generator
│   └── customer_churn.csv        # Generated dataset (5000 records)
├── src/
│   ├── preprocessing.py          # Data cleaning & feature engineering
│   ├── train.py                  # Model training & comparison
│   └── predict.py                # Batch prediction utility
├── api/
│   ├── main.py                   # FastAPI application
│   └── schemas.py                # Pydantic request/response models
├── models/
│   ├── churn_model.pkl           # Best trained model (auto-generated)
│   ├── preprocessor.pkl          # Fitted preprocessor (auto-generated)
│   └── metrics.json              # Model evaluation metrics
├── tests/
│   ├── test_preprocessing.py     # Unit tests for preprocessing
│   └── test_api.py               # API integration tests
├── Dockerfile                    # Multi-stage Docker build
├── docker-compose.yml            # Docker compose for local deploy
├── requirements.txt              # Python dependencies
├── .github/workflows/ci.yml      # CI/CD pipeline
└── README.md                     # This file
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Data & Train Model

```bash
python data/generate_data.py
python -m src.train
```

This will:
- Generate 5000 synthetic telecom customer records
- Train Logistic Regression, Random Forest, and XGBoost
- Compare models on Accuracy, Precision, Recall, F1, and ROC-AUC
- Save the best model to `models/churn_model.pkl`

### 3. Run API Locally

```bash
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000` with interactive Swagger docs at `/docs`.

### 4. Make a Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0
  }'
```

**Response:**
```json
{
  "churn_prediction": 1,
  "churn_probability": 0.82,
  "risk_level": "High"
}
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/predict` | POST | Single customer prediction |
| `/predict/batch` | POST | Batch predictions (max 1000) |
| `/docs` | GET | Interactive Swagger UI |
| `/redoc` | GET | ReDoc API documentation |

## Docker

### Build and run with Docker:

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

### Or use Docker Compose:

```bash
docker-compose up --build
```

## Testing

```bash
pytest tests/ -v
```

Tests cover:
- Preprocessing pipeline (fit/transform, column alignment)
- API endpoints (health, single prediction, batch prediction, validation errors)

## CI/CD Pipeline

The GitHub Actions workflow (`ci.yml`) runs on every push/PR:

1. **Test** across Python 3.10, 3.11, 3.12
2. **Train model** and upload artifact
3. **Run pytest** suite
4. **Build Docker image** and run integration tests (on main branch only)

## Model Performance

Models are evaluated on:
- **Accuracy** — Overall correct predictions
- **Precision** — True positives / predicted positives
- **Recall** — True positives / actual positives
- **F1-Score** — Harmonic mean of precision and recall
- **ROC-AUC** — Area under ROC curve (best model selector)

The best model (highest ROC-AUC) is automatically saved and deployed.

## Cloud Deployment Notes

### Azure Container Apps / App Service

1. Push Docker image to Azure Container Registry:
```bash
az acr build --registry <registry> --image churn-api:latest .
```

2. Deploy to Azure Container Apps or App Service with the image.

### AWS ECS / Fargate

1. Push to Amazon ECR:
```bash
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker tag churn-api:latest <account>.dkr.ecr.<region>.amazonaws.com/churn-api:latest
docker push <account>.dkr.ecr.<region>.amazonaws.com/churn-api:latest
```

2. Create ECS task definition and service pointing to the ECR image.

## License

MIT
