# Rental Booking Probability and Pricing System

## 1. Project Overview

This project implements an end-to-end machine learning system that estimates the probability of an available rental night being booked within the next seven days. These probability estimates are used to identify upcoming rental nights at risk of not receiving a booking and recommend nightly prices that maximize estimated expected revenue.

The system covers the complete machine learning lifecycle, from data exploration and preparation to model training, evaluation, deployment and performance monitoring.

The main functionalities are:

- Predicting the seven-day booking probability of a rental night at a specified advertised price.
- Recommending a nightly price based on historical pricing information and predicted booking probabilities.
- Assessing and ranking eligible rental nights within the upcoming 60 days by booking risk.
- Investigating how booking likelihood and model performance vary across property characteristics, prices and calendar features.
- Recording API requests and experiment information to support traceability and reproducibility.
- Monitoring incoming data quality and detecting deterioration in model performance.

## 2. Repository Structure

| Path | Description |
|---|---|
| `data/` | Raw datasets, historical exchange rates and datasets generated during data preparation. |
| `docs/` | Definitions of the terminology used throughout the project. |
| `notebook/` | Exploratory data analysis, methodological decisions, experimental findings and system design. |
| `scripts/` | Data preparation, model training, evaluation, deployment, API request reproduction and monitoring pipeline execution. |
| `inference/` | API implementation, booking probability prediction, price recommendation, risk assessment and request logging. |
| `monitoring/` | Daily data validation, prediction generation, delayed evaluation, performance monitoring and execution tracking. |
| `models/` | Versioned deployment artifacts, including model weights, architecture configuration, fitted preprocessing configuration, model signature and software environment metadata. |
| `results/` | Training, tuning, evaluation, analysis and monitoring results. |
| `tests/` | Tests for model inference, API behavior, pricing, risk assessment, logging and monitoring. |
| `logs/` | API request logs generated during service operation. |
| `requirements.txt` | Python dependencies required to run the project. |
| `report.pdf` | Project report addressing the business questions, methodological choices, findings and limitations. |

## 3. Data Requirements

The project uses three original datasets in Parquet format.

| Dataset | Description |
|---|---|
| `listings.parquet` | Listing characteristics, including geographical information, property type, capacity and amenities. |
| `reservations.parquet` | Reservation records, including booking creation dates, stay dates and reservation statuses. |
| `snapshots.parquet` | Daily observations of rental nights, advertised prices and availability. |

Place the original datasets in the following locations:

```
data/
├── raw/
│   ├── listings.parquet
│   ├── reservations.parquet
│   └── snapshots.parquet
└── exchange_rates.csv
```

The `exchange_rates.csv` file contains historical exchange rates obtained from the European Central Bank. It is used to convert advertised nightly prices into EUR.

The original datasets and generated Parquet datasets are excluded from Git version control. Ensure that the original datasets are available locally before running the project.

The data preparation pipeline preserves the original datasets and saves processed datasets in separate directories.

## 4. Environment Setup

The project requires Python 3.11. The recorded deployment environment uses Python 3.11.15.

All commands in this README should be executed from the root directory of the repository.

### 4.1 Create a Virtual Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 4.2 Install Dependencies

The required dependencies and their versions are specified in `requirements.txt`.

**Linux**

Install the dependencies using the PyTorch CUDA 12.8 package index:

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

**macOS**

```bash
python -m pip install -r requirements.txt
```

The requirements file uses platform-specific PyTorch dependencies. Linux uses the CUDA 12.8 build, while macOS uses the standard PyTorch build.

Model training uses CUDA when available and otherwise runs on the CPU. The deployed model performs inference on the CPU.

## 5. Data Preparation Pipeline

The data preparation pipeline converts the original datasets into labeled, preprocessed datasets suitable for model training and evaluation.

Run the following steps in order.

### 5.1 Data Cleaning

```bash
python scripts/clean_listings.py
python scripts/clean_reservations.py
python scripts/clean_snapshots.py
```

These scripts clean listing attributes, standardize reservation information, remove duplicate snapshot records, handle invalid advertised prices and convert prices into EUR.

The cleaned datasets are saved in:

```
data/cleaned/
```

### 5.2 Target Construction

```bash
python scripts/build_targets.py
```

This script constructs the binary target `booked_within_7_days` for eligible snapshot records.

A positive label indicates that at least one qualifying reservation covering the requested listing and rental night was created within the seven calendar days following the snapshot date.

Records with incomplete prediction windows or uncertain booking outcomes are excluded.

The labeled dataset is saved in:

```
data/labeled/
```

### 5.3 Feature Engineering

```bash
python scripts/build_features.py
```

This script combines the labeled snapshots with the cleaned listing attributes and constructs calendar and temporal features.

The resulting dataset contains 20 original model features, identification and date columns, and the booking target.

The feature dataset is saved in:

```
data/features/
```

### 5.4 Temporal Data Splitting

```bash
python scripts/split_data.py
```

The dataset is divided chronologically into training, validation and testing datasets, targeting a 70/15/15 allocation based on unique snapshot dates.

A seven-calendar-day separation is applied between consecutive splits to prevent overlapping booking outcome windows from introducing data leakage.

The datasets and splitting configuration are saved in:

```
data/splits/
```

### 5.5 Preprocessing

```bash
python scripts/preprocess_data.py
```

Preprocessing includes median imputation, one-hot encoding and numerical standardization.

All data-dependent preprocessing parameters are fitted exclusively on the training dataset and applied unchanged to the validation and testing datasets.

The 20 original features are transformed into 67 model input features.

The preprocessed datasets and fitted preprocessing configuration are saved in:

```
data/preprocessed/
```

## 6. Model Training and Evaluation

The project uses a Multilayer Perceptron (MLP) implemented in PyTorch to estimate booking probabilities. A constant-probability baseline and a Logistic Regression model are used for comparison.

This section is required when reproducing the training experiments from scratch. Retraining is not necessary when using the existing deployment artifacts to run the API or monitoring pipeline.

### 6.1 Train the Logistic Regression Baseline

```bash
python scripts/train_logistic.py
```

The trained model, configuration and training summary are saved in:

```
results/baseline/logistic/
```

### 6.2 Hyperparameter Tuning

```bash
python scripts/tune_model.py
```

The tuning procedure evaluates eight hyperparameter configurations using two random seeds per configuration, resulting in 16 training runs.

The configuration with the lowest mean validation Log Loss is selected for final training.

Tuning configurations, training histories, checkpoints and summaries are saved in:

```
results/tuning/
```

### 6.3 Final Model Training

```bash
python scripts/train_model.py
```

The selected hyperparameter configuration is trained from scratch using three random seeds: 100, 101 and 102.

The best checkpoint from each run is selected using validation Log Loss. The model with the lowest validation Log Loss across the three runs is selected for deployment.

Final training artifacts are saved in:

```
results/training/
```

### 6.4 Training Checkpoints and Resumption

Each MLP training run maintains two checkpoints:

| Checkpoint | Purpose |
|---|---|
| `best.pt` | Stores the model checkpoint with the lowest validation Log Loss. |
| `latest.pt` | Stores the most recent training state, allowing interrupted training to resume. |

When an interrupted training command is executed again, the training procedure resumes from the latest completed epoch if a valid resumption checkpoint exists.

Completed runs with valid completion checkpoints are skipped.

The latest checkpoints and hyperparameter tuning checkpoints are excluded from Git version control. Automatic resumption therefore requires the original local checkpoints.

### 6.5 Model Evaluation

```bash
python scripts/evaluate_model.py
```

The evaluation procedure compares the following predictors on the held-out test dataset:

- Constant-probability baseline.
- Logistic Regression.
- MLP trained with seed 100.
- MLP trained with seed 101.
- MLP trained with seed 102.

The four evaluation metrics are Log Loss, Brier Score, ROC-AUC and Average Precision.

Evaluation results, test predictions and plots are saved in:

```
results/evaluation/
```

### 6.6 Model Analysis

```bash
python scripts/analyze_model.py
```

This script performs learning curve analysis, probability calibration analysis and subgroup analysis.

The subgroup analysis investigates booking outcomes and model performance across listing countries, property types, advertised prices, days until the rental night and days of the week.

Analysis results and plots are saved in:

```
results/analysis/
```

## 7. Model Deployment

The selected deployment model is the MLP trained using `config_01` with random seed 100.

The model has the following architecture:

```
67 → 128 → 64 → 32 → 1
```

ReLU activation functions are applied after each hidden layer. The output logit is converted into a booking probability using the sigmoid function.

The deployment artifacts are stored in a versioned directory:

```
models/
└── v1/
    ├── model.pt
    ├── preprocessing_config.json
    ├── config.json
    ├── signature.json
    └── environment.json
```

| Artifact | Description |
|---|---|
| `model.pt` | Trained model weights required for inference. |
| `preprocessing_config.json` | Fitted preprocessing parameters and exact model input feature order. |
| `config.json` | Model architecture, version, training references and artifact hashes. |
| `signature.json` | Expected model input features, data types, input and output shapes, and output interpretation. |
| `environment.json` | Python version, operating system and software dependency versions recorded during deployment metadata generation. |

To create the deployment artifacts from the selected training checkpoint, run:

```bash
python scripts/deploy_model.py
```

The deployment script creates `models/v1/` and generates all five deployment artifacts. It does not overwrite an existing deployment directory.

Preserve the existing deployment artifacts before attempting to recreate them, as historical request reproduction depends on their recorded hashes.

If the deployment artifacts are already available, this step can be skipped.

## 8. Running the API

The system provides a REST API implemented using FastAPI.

The API loads the deployed model, fitted preprocessing configuration, cleaned listing and snapshot datasets, and raw snapshot existence information during startup.

### 8.1 Required Files

The following files must be available before starting the API:

```
data/raw/snapshots.parquet
data/cleaned/listings.parquet
data/cleaned/snapshots.parquet
models/v1/model.pt
models/v1/preprocessing_config.json
models/v1/config.json
```

If the deployment artifacts are already available, only the required data cleaning steps need to be executed to prepare the API datasets. Model training and evaluation do not need to be repeated.

### 8.2 Start the API

```bash
python -m uvicorn inference.api:app --host 127.0.0.1 --port 8000
```

The API is available at:

```
http://127.0.0.1:8000
```

Interactive API documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### 8.3 Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check whether the API is running. |
| GET | `/ready` | Check whether the required inference components are available. |
| POST | `/v1/predict-booking-probability` | Estimate the booking probability of a rental night at a specified price. |
| POST | `/v1/recommend-price` | Recommend a nightly price that maximizes estimated expected revenue. |
| POST | `/v1/assess-risk` | Assess and rank eligible rental nights within the upcoming 60 days. |

### 8.4 Check Service Health and Readiness

```bash
curl http://127.0.0.1:8000/health
```

```bash
curl http://127.0.0.1:8000/ready
```

The readiness endpoint reports whether the required inference components are available and returns the deployed model version when the service is ready.

### 8.5 Predict Booking Probability

This endpoint estimates the probability that an available rental night will receive a booking within the seven calendar days following the snapshot date at a specified advertised price.

**Example request:**

```bash
curl -X POST \
  http://127.0.0.1:8000/v1/predict-booking-probability \
  -H "Content-Type: application/json" \
  -d '{
    "listing_id": "L0006",
    "night": "2026-11-20",
    "rate_eur": 130.0,
    "snapshot_date": "2026-11-01"
  }'
```

The response contains the request ID, model version, listing ID, rental night, snapshot date, advertised price and predicted booking probability.

### 8.6 Recommend a Nightly Price

This endpoint generates candidate prices using historical pricing information and selects the candidate with the highest estimated expected revenue.

Expected revenue is calculated as:

```
Expected Revenue = Candidate Price × Predicted Booking Probability
```

**Example request:**

```bash
curl -X POST \
  http://127.0.0.1:8000/v1/recommend-price \
  -H "Content-Type: application/json" \
  -d '{
    "listing_id": "L0006",
    "night": "2026-11-20",
    "snapshot_date": "2026-11-01"
  }'
```

The response contains the recommended nightly price, predicted booking probability at that price and estimated expected revenue, alongside the request and model identification information.

The endpoint requires sufficient historical pricing information for the requested listing or comparable listings in the same country.

### 8.7 Assess Upcoming Rental Nights

This endpoint evaluates eligible rental nights within the 60 calendar days following the snapshot date.

Booking risk is calculated as:

```
Risk = 1 − Predicted Booking Probability
```

Rental nights are ranked from highest to lowest risk based on their current advertised prices. Individual price recommendations are also generated when sufficient historical pricing information is available.

**Example request:**

```bash
curl -X POST \
  http://127.0.0.1:8000/v1/assess-risk \
  -H "Content-Type: application/json" \
  -d '{
    "listing_id": "L0006",
    "snapshot_date": "2026-11-01"
  }'
```

The response contains the number of requested, assessed and unassessed rental nights, together with the ranked rental nights, current prices, predicted booking probabilities, risk estimates and available price recommendations.

If historical pricing information is insufficient, the endpoint still returns the risk assessment and includes a pricing error explaining why recommendations could not be generated.

### 8.8 Request Requirements

- The supplied listing ID must exist in the cleaned listing dataset.
- Dates must use the `YYYY-MM-DD` format.
- The snapshot date is optional. When omitted, the API uses the current UTC date.
- Individual rental nights must be between 1 and 60 calendar days after the snapshot date.
- User-supplied prices must be finite numerical values greater than zero and expressed in EUR.
- Risk assessment requires snapshot records for the requested listing and exact snapshot date.

The example requests use historical dates because the supplied datasets contain historical snapshot records.

Unsuccessful business requests return a structured error response containing a unique request ID, an error code and an explanatory message.

## 9. API Request Logging and Reproduction

Business API requests are recorded in:

```
logs/requests.jsonl
```

Each request is assigned a unique identifier that can be used to locate its corresponding log entry.

The recorded information includes, where applicable:

- Request timestamp, endpoint and execution duration.
- Original request and returned response.
- Request outcome and HTTP status code.
- Deployed model version.
- Original inference features.
- Historical pricing source and candidate price evaluations.
- Risk rankings and individual price recommendations.
- Relevant dataset and model artifact references and SHA-256 hashes.
- Internal exception details for unexpected failures.

Log entries are appended without overwriting previous records. This information supports the investigation and reproduction of individual predictions and price recommendations.

The request log is excluded from Git version control.

### 9.1 Reproduce a Previous API Request

Previously successful or partially successful inference requests can be reproduced using their unique request identifiers.

```bash
python scripts/reproduce_request.py --request-id <request_id>
```

The script retrieves the original request from `logs/requests.jsonl`, verifies the model weights and preprocessing artifact hashes, and reconstructs the original inference inputs using the recorded feature values and candidate prices.

All three inference endpoints are supported:

- Booking probability prediction.
- Price recommendation.
- Risk assessment.

The reproduced predictions, candidate evaluations, risk rankings and price recommendations are compared against the recorded results, where applicable. Numerical comparisons use absolute and relative tolerances of `1e-6`.

The script requires the original request log and corresponding deployment artifacts. It does not require a running API server or access to the original datasets.

Reproduction results are displayed in the terminal without modifying existing logs or generating additional files.

## 10. Monitoring Pipeline

The monitoring pipeline simulates a production environment in which snapshot data arrives daily and booking outcomes become available after the seven-day prediction window.

The simulation uses the existing deployed model without repeating model training or fitting preprocessing parameters.

### 10.1 Simulation Configuration

| Setting | Value |
|---|---|
| First prediction date | October 24, 2026 |
| Last prediction date | November 1, 2026 |
| Last evaluation date | November 8, 2026 |
| Number of prediction dates | 9 |
| Booking outcome window | 7 calendar days |
| Rolling evaluation window | 3 consecutive snapshot dates |
| Performance reference | Validation dataset |
| Deterioration threshold | 20% relative increase |
| Deployed model version | v1 |

### 10.2 Run the Monitoring Pipeline

Ensure that the original datasets, historical exchange rates, preprocessed validation dataset and deployed model artifacts are available.

```bash
python scripts/run_monitoring_pipeline.py
```

For each simulated snapshot date, the pipeline:

1. Extracts the raw snapshot records belonging to that date.
2. Validates, cleans and filters the incoming records.
3. Generates and saves booking probability predictions for eligible rental nights.
4. Evaluates previously generated predictions once their complete seven-day booking outcome windows become available.
5. Calculates daily and three-day rolling performance metrics.
6. Compares performance against the fixed validation reference.
7. Records monitoring statuses, recommended actions and execution information.

Reservation information is used only during delayed evaluation and is not used when generating daily predictions.

### 10.3 Performance Monitoring

Log Loss and Brier Score are used to detect deterioration in booking probability estimates. ROC-AUC and Average Precision are recorded as supporting metrics.

| Status | Meaning |
|---|---|
| `normal` | Available performance indicators remain below the deterioration threshold. |
| `warning` | Daily Log Loss or Brier Score has increased by at least 20% relative to its validation reference, with no critical condition detected. |
| `critical` | Three-day rolling Log Loss or Brier Score has increased by at least 20% relative to its validation reference. |

When insufficient evaluation data is available, the corresponding metrics or monitoring status remain unavailable.

The monitoring pipeline recommends investigation or consideration of retraining when deterioration is detected. It does not automatically retrain or replace the deployed model.

### 10.4 Monitoring Outputs

Monitoring artifacts are saved in:

```
results/monitoring/
```

| Artifact | Description |
|---|---|
| `predictions/` | Original daily booking probability predictions. |
| `evaluated_predictions/` | Daily predictions with actual booking outcome labels. |
| `daily_data_quality.csv` | Daily incoming data quality statistics. |
| `validation_results.csv` | Daily data validation outcomes. |
| `validation(reference)_metrics.json` | Fixed validation reference metrics. |
| `daily_metrics.csv` | Evaluation metrics for individual snapshot dates. |
| `rolling_metrics.csv` | Evaluation metrics across consecutive three-day windows. |
| `performance_monitoring.csv` | Performance changes, monitoring statuses and recommended actions. |
| `monitoring_pipeline_run_history.jsonl` | Execution history and reproducibility information for monitoring runs. |

Running the monitoring pipeline again replaces previously generated monitoring outputs while preserving and appending to the execution history.

## 11. Testing

The project contains 53 defined tests covering model inference, API behavior, pricing, risk assessment, logging and monitoring.

Before running the tests, ensure that the required datasets, trained model artifacts and evaluation outputs have been generated.

Execute the test scripts individually from the project root:

```bash
python -m tests.test_model_and_preprocessing
python -m tests.test_successful_requests
python -m tests.test_unsuccessful_requests
python -m tests.test_pricing_and_risk_assessment
python -m tests.test_logging_and_reproducibility
python -m tests.test_monitoring_pipeline
```

| Test script | Number of tests | Coverage |
|---|---:|---|
| `test_model_and_preprocessing.py` | 10 | Model loading, model signature, software environment metadata, artifact integrity, preprocessing consistency and prediction consistency. |
| `test_successful_requests.py` | 6 | Successful API requests, health checks and readiness checks. |
| `test_unsuccessful_requests.py` | 11 | Invalid requests, unavailable data, internal errors and service readiness failures. |
| `test_pricing_and_risk_assessment.py` | 11 | Historical pricing selection, candidate generation, expected revenue, rental night eligibility and risk ranking. |
| `test_logging_and_reproducibility.py` | 10 | Request logging, artifact references and reproduction of predictions and recommendations. |
| `test_monitoring_pipeline.py` | 5 | Data validation, delayed evaluation, metric calculation, deterioration detection and pipeline reproducibility. |
| **Total** | **53** | |

Each test script reports the number of passed and failed tests and returns a non-zero exit code if any test fails.

The API tests use FastAPI's test client, so a separately running API server is not required.

## 12. Reproducibility

Reproducibility is supported throughout the project through:

- Pinned Python dependency versions.
- Fixed random seeds and deterministic PyTorch training operations.
- Chronological data splitting with recorded split configurations.
- Saved preprocessing parameters and exact model feature order.
- Recorded experiment configurations, training histories and evaluation metrics.
- Model checkpoints and automatic training resumption.
- Versioned deployment artifacts with explicit model signatures and software environment metadata.
- SHA-256 hashes of relevant datasets, configurations, source files and model artifacts.
- API request logs and append-only monitoring execution history.
- A standalone request reproduction script that verifies recorded inference and optimization results independently of the current datasets.

Large datasets, temporary training checkpoints, generated prediction datasets and API request logs are excluded from Git version control.

The deployed model, trained Logistic Regression baseline, best final MLP checkpoints, fitted preprocessing configurations and experiment summaries are retained to support reproducible inference and evaluation.

## 13. Limitations

The predicted booking probabilities and price recommendations should be interpreted as estimates rather than guaranteed outcomes.

The model learns relationships from historical observations. It does not establish the causal effect of changing an advertised price.

Missing advertised prices, incomplete snapshot coverage and uneven representation across geographical locations and property types limit the generalizability of the model.

Furthermore, the selected model systematically overestimates booking probabilities on the held-out test dataset. This may affect the reliability of estimated expected revenue and recommended prices.

The monitoring pipeline helps identify deterioration in model performance but does not eliminate these limitations.

Further discussion of the methodological decisions, experimental findings and business implications is provided in the project report.