# Flight Delay Prediction Challenge

## Overview

This project implements a machine learning model to predict flight delays. The model is deployed as a REST API using FastAPI and hosted on Google Cloud Platform.

---

## Table of Contents

1. [Model Selection Rationale](#model-selection-rationale)
2. [Implementation Details](#implementation-details)
3. [API Documentation](#api-documentation)
4. [Deployment](#deployment)
5. [CI/CD Pipeline](#cicd-pipeline)
6. [Testing](#testing)
7. [Conclusions](#conclusions)

---

## Model Selection Rationale

### Models Evaluated

From the exploration notebook, multiple models were tested:

1. **XGBoost without balance**
2. **XGBoost with class balance (scale_pos_weight)**
3. **Logistic Regression without balance**
4. **Logistic Regression with class balance**

Additionally, experiments were conducted with:
- Using only top 10 features vs. all features
- With and without class balancing

### Final Decision: Logistic Regression with Class Balance (All Features)

**Rationale:**

1. **Avoiding Feature Selection Bug**: Using only the top 10 features would introduce a critical bug where the model couldn't score all incoming data. The production API receives flights with any airline, flight type, or month - if the model only saw 10 features during training, it would fail to properly process new combinations not seen during feature selection.

2. **Simplicity**: Logistic Regression is a simpler model that is easier to:
   - Debug and interpret
   - Explain to stakeholders
   - Maintain in production

3. **Interpretability**: LR coefficients clearly show how each feature influences the prediction, making it easier to understand model decisions.

4. **Performance**: The performance metrics (recall, F1-score) between XGBoost and Logistic Regression were not significantly different. Given similar performance, the simpler model was preferred.

5. **Class Imbalance Handling**: The model uses `class_weight` parameter to handle the imbalanced dataset (many more non-delays than delays), improving recall for the delay class.

---

## Implementation Details

### Architecture

The solution consists of three main components:

```
challenge/
├── api.py              # FastAPI application
├── model.py            # DelayModel class
├── label_transformer.py # Label transformation utilities
└── setup/
    └── generate_model.py # Script to train and save the model
```

### Key Implementation Choices

#### 1. DelayModel Class (`model.py`)

```python
class DelayModel:
    def __init__(self):
        self._model = None
        self._preprocessor = None
        self.is_fitted = False
```

**Design Decisions:**

- **Pipeline Structure**: Uses sklearn's ColumnTransformer for preprocessing and LogisticRegression as the final estimator
- **OneHotEncoder**: Applied to categorical features (`OPERA`, `TIPOVUELO`, `MES`) instead of pandas `get_dummies()` for better integration with sklearn pipelines
- **Class Weighting**: Automatically calculated based on the ratio of class 0 to class 1 in the training data

#### 2. Preprocessing Pipeline

```python
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ["OPERA", "TIPOVUELO", "MES"],
        )
    ],
    remainder="drop",
    verbose_feature_names_out=False
)
```

**Features Used:**
- `OPERA`: Airline operator (one-hot encoded)
- `TIPOVUELO`: Flight type - International/National (one-hot encoded)
- `MES`: Month (one-hot encoded)

#### 3. Label Transformation (`label_transformer.py`)

```python
def transform_labels(data, label, threshold_minutes=15):
    data['min_diff'] = data.apply(get_min_diff, axis=1)
    data[label] = data['min_diff'].apply(lambda x: 1 if x > threshold_minutes else 0)
    return pd.DataFrame(data[label])
```

The target is computed as the difference between actual (`Fecha-O`) and scheduled (`Fecha-I`) flight times.

#### 4. Class Weight Calculation

```python
y = target.values.ravel()
n_y0 = (y == 0).sum()
n_y1 = (y == 1).sum()

self._model = LogisticRegression(
    class_weight={
        1: n_y0 / len(y),  # Higher weight for minority class
        0: n_y1 / len(y)
    }
)
```

This automatically adjusts for class imbalance without manual hyperparameter tuning.

### Potential Improvements

While the implementation follows the challenge constraints, several improvements could be made:

1. **Full Pipeline Integration**: The ideal implementation would wrap the preprocessor and model in a single sklearn Pipeline for better serialization and deployment
2. **More Feature Engineering**: Add features like `high_season`, `period_day` from the exploration notebook
3. **Additional Models**: Test other algorithms like Random Forest, Gradient Boosting
4. **Hyperparameter Tuning**: Use grid search or random search for optimal hyperparameters

---

## API Documentation

### Endpoints

#### GET /health

Health check endpoint to verify the API is running.

**Response:**
```json
{
    "status": "OK"
}
```

#### POST /predict

Predict flight delays for a list of flights.

**Request Body:**
```json
{
    "flights": [
        {
            "OPERA": "Grupo LATAM",
            "TIPOVUELO": "N",
            "MES": 3
        }
    ]
}
```

**Response:**
```json
{
    "predict": [0]
}
```

**Prediction Values:**
- `0`: No delay expected
- `1`: Delay expected

### Request Validation

The API includes built-in validation:

- `MES`: Must be between 1 and 12
- `TIPOVUELO`: Must be either "N" (National) or "I" (International)
- `OPERA`: Must be a valid airline operator

Invalid requests return HTTP 422 (Unprocessable Entity).

### Example Usage

```python
import requests

url = "https://airline-delay-622476174180.us-central1.run.app/predict"
data = {
    "flights": [
        {"OPERA": "Grupo LATAM", "TIPOVUELO": "N", "MES": 3},
        {"OPERA": "Sky Airline", "TIPOVUELO": "I", "MES": 7}
    ]
}

response = requests.post(url, json=data)
print(response.json())
# Output: {"predict": [0, 1]}
```

---

## Deployment

### Platform

The API is deployed on **Google Cloud Platform (GCP)** using:

- **Cloud Run**: Serverless container platform for hosting the API
- **Container Registry / Artifact Registry**: For storing Docker images
- **Cloud Build**: For automated container builds

### Deployment URL

```
https://airline-delay-622476174180.us-central1.run.app
```

### Docker Configuration

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY challenge /app/challenge
COPY models /app/models
ENV PORT=8080
CMD ["uvicorn", "challenge.api:app", "--host", "0.0.0.0", "--port", "8080"]
```

### Model Persistence

The trained model is saved using Python's `pickle` module:

```python
import pickle

# Save model
with open("models/trained_model.pkl", 'wb') as f:
    pickle.dump(model, f)

# Load model
with open("models/trained_model.pkl", 'rb') as f:
    model = pickle.load(f)
```

The model file is included in the Docker image and loaded at API startup.

---

## CI/CD Pipeline

### Continuous Integration (CI)

The CI pipeline is configured in `.github/workflows/ci.yml`:

**Triggers:**
- On pull requests to `main` branch
- On pushes to `main` branch

**Steps:**
1. Checkout repository
2. Set up Python 3.11
3. Install dependencies
4. Run unit tests with pytest
5. Run linting with flake8

### Continuous Delivery (CD)

The CD pipeline is managed through **GCP Cloud Build**:

1. **Trigger**: GCP Cloud Build is configured to automatically trigger when new code is pushed to the `main` branch
2. **Build Process**:
   - Builds the Docker container
   - Pushes to Container Registry
   - Deploys/Updates the Cloud Run service
3. **Benefits**:
   - Zero downtime deployments
   - Automatic rollback on failure
   - No manual intervention required

**Workflow:**
```
GitHub Push → Cloud Build Trigger → Build Docker Image → Push to GCR → Deploy to Cloud Run
```

### GitFlow Methodology

The project follows a farily simple variation of the GitFlow branching model:

- **main**: Production-ready code (where deployments occur)
- **feat/***: Individual feature branches
- **hotfix/***: Emergency production fixes

---

## Testing

### Test Coverage

#### Unit Tests (Model)

Located in `tests/model/test_model.py`:

| Test | Description |
|------|-------------|
| `test_model_preprocess_for_training` | Validates preprocessing returns correct features and target |
| `test_model_preprocess_for_serving` | Validates preprocessing for prediction without target |
| `test_model_fit` | Validates model training and performance metrics |
| `test_model_predict` | Validates prediction returns list of integers |
| `test_save_model` | Validates model serialization |
| `test_load_model` | Validates model deserialization and prediction |

**Performance Thresholds:**
- Class 0 recall < 0.60
- Class 0 F1-score < 0.72
- Class 1 recall > 0.60
- Class 1 F1-score > 0.30

#### Integration Tests (API)

Located in `tests/api/test_api.py`:

| Test | Description |
|------|-------------|
| `test_should_get_predict` | Validates successful prediction |
| `test_should_failed_unkown_column_1` | Validates MES validation (out of range) |
| `test_should_failed_unkown_column_2` | Validates TIPOVUELO validation (invalid value) |
| `test_should_failed_unkown_column_3` | Validates combined validation failure |

#### Stress Tests

Located in `tests/stress/api_stress.py`:

- Tests API performance under concurrent load
- Configured to run 100 users for 60 seconds

### Running Tests

```bash
# Model tests
make model-test

# API tests
make api-test

# Stress tests
make stress-test
```

---

## Conclusions

### Key Achievements

1. **Successful Model Operationalization**: Transcribed the data science work from Jupyter notebook to production-ready Python code

2. **Robust API**: Implemented a FastAPI application with:
   - Input validation
   - Proper error handling
   - Health check endpoint
   - Clean, documented API

3. **Cloud Deployment**: Deployed the API on GCP Cloud Run with a public endpoint

4. **CI/CD Implementation**: 
   - GitHub Actions for continuous integration
   - GCP Cloud Build for automated deployments

5. **Code Quality**: 
   - All tests passing
   - Linting configured
   - Clean, documented code

### Lessons Learned

1. **Feature Selection Trade-offs**: The top-10 features approach from the notebook couldn't be directly applied in production because it would limit the model's ability to handle new, unseen feature combinations

2. **Simplicity Wins**: Choosing Logistic Regression over XGBoost provided better interpretability without significant performance loss

3. **Pipeline Benefits**: Using sklearn's preprocessing pipelines (ColumnTransformer, OneHotEncoder) would further improve the implementation's robustness

### Future Improvements

1. **Full Pipeline Integration**: Wrap preprocessor and model in a single sklearn Pipeline
2. **Additional Features**: Incorporate `high_season`, `period_day` from the notebook
3. **Model Monitoring**: Add logging and monitoring for model performance in production
4. **A/B Testing**: Implement framework for comparing model versions
5. **Feature Store**: Consider using a feature store for better feature management

---

## References

- **Repository**: [airline_delay](https://github.com/segamboa/airline_delay)
- **API URL**: https://airline-delay-622476174180.us-central1.run.app
- **Submission API**: https://advana-challenge-check-api-cr-k4hdbggvoq-uc.a.run.app/software-engineer

Evidences:
<img width="1268" height="93" alt="image" src="https://github.com/user-attachments/assets/094ad086-c29e-4d68-85a8-c02ede9de650" />
<img width="1263" height="118" alt="image" src="https://github.com/user-attachments/assets/ef1a11ab-c59c-4fa6-b78d-94b750d93558" />
<img width="1043" height="925" alt="image" src="https://github.com/user-attachments/assets/eb246b2a-80d3-44d1-abec-ebdb3c1dec68" />
<img width="1045" height="1021" alt="image" src="https://github.com/user-attachments/assets/bedd6431-7025-47e6-b04b-c7cb69ab7cb7" />


