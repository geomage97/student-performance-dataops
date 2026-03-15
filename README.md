# Student Performance Prediction — DataOps Platform

A complete **DataOps/MLOps pipeline** for predicting student academic performance, built as a diploma thesis project for the University of Piraeus MSc program.

**Thesis:** *"DataOps Systems Development with integration of machine learning techniques in Python"*

## Overview

This project demonstrates DataOps principles by building an end-to-end machine learning platform that:
- Ingests and validates student data with automated quality checks
- Engineers features and stores them in a versioned feature store
- Trains and compares 3 ML models with experiment tracking
- Serves predictions via a REST API
- Monitors for data drift with SPC control charts
- Visualizes everything through an interactive dashboard

## Architecture

```
Raw Data → Validation → Feature Engineering → Feature Store → Model Training → API Serving
                                                                    ↓
                                                              Monitoring ← Dashboard
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | [Prefect](https://www.prefect.io/) |
| Data Validation | Custom quality gates (pandas-based) |
| ML Training | scikit-learn, XGBoost |
| Experiment Tracking | [MLflow](https://mlflow.org/) |
| Model Serving | [FastAPI](https://fastapi.tiangolo.com/) |
| Dashboard | [Streamlit](https://streamlit.io/) |
| Monitoring | scipy (Kolmogorov-Smirnov test) |
| Feature Store | Versioned Parquet files |

## Dataset

[UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance) — 395 students, 33 features including demographics, social factors, and grades.

**Prediction target:** Will the student pass (final grade G3 ≥ 10)?

## Quick Start

### 1. Setup

```bash
git clone https://github.com/geomage97/student-performance-dataops.git
cd student-performance-dataops
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
python pipelines/full_pipeline.py
```

This runs the complete DataOps pipeline:
1. **Data Pipeline** — Ingest → Validate (13 quality checks) → Preprocess → Save to Feature Store
2. **Training Pipeline** — Load features → Train 3 models → Log to MLflow → Promote best model
3. **Monitoring Pipeline** — Detect data drift → Generate alerts

### 3. Explore Results

```bash
# Interactive Dashboard (4 pages)
streamlit run dashboard/app.py

# MLflow Experiment Tracker
mlflow ui

# Prediction API (with Swagger docs at /docs)
uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

### 4. Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
student-performance-dataops/
├── config/config.yaml              # Central configuration
├── data/
│   ├── raw/student-mat.csv         # Original dataset (never modified)
│   ├── processed/                  # Versioned feature store (Parquet)
│   └── artifacts/                  # Scaler + feature column list
├── src/
│   ├── data/                       # ingest, validate, preprocess, feature_store
│   ├── models/                     # train, evaluate, registry
│   ├── serving/                    # FastAPI prediction API
│   └── monitoring/                 # Drift detection + alerts
├── pipelines/                      # Prefect orchestration flows
├── dashboard/                      # Streamlit multi-page dashboard
│   └── pages/                      # Data, Experiments, Predictions, Monitoring
├── tests/                          # pytest test suite (14 tests)
├── docs/                           # Architecture + DataOps mapping
├── Dockerfile + docker-compose.yml # Optional containerization
└── .github/workflows/ci.yml       # CI/CD pipeline
```

## Model Results

| Model | Accuracy | F1 Score | AUC-ROC |
|-------|----------|----------|---------|
| Logistic Regression | 0.90 | 0.90 | 0.95 |
| Random Forest | 0.89 | 0.89 | 0.95 |
| XGBoost | 0.90 | 0.90 | 0.93 |

## Dashboard Pages

1. **Data Overview** — Dataset statistics, distributions, validation results, feature store versions
2. **Experiments** — Model comparison table, metrics bar charts, training times
3. **Predictions** — Interactive form for single predictions + batch CSV upload
4. **Monitoring** — Drift detection summary, SPC control charts, pipeline run history

## DataOps Principles Demonstrated

Based on *The DataOps Cookbook* (2nd Edition) by Christopher Bergh:

- **Value Pipeline** — Continuous data delivery from ingestion to predictions
- **Innovation Pipeline** — Experiment tracking and model comparison
- **Statistical Process Control** — Data quality gates + drift monitoring with control charts
- **7 Steps of DataOps** — Tests, version control, branching, multiple environments, data tests, parameterization, automation
- **4-Stage Maturity Model** — Reactive (notebooks) → Managed (pipelines) → Proactive (monitoring) → Optimized (CI/CD)

## License

This project is part of a diploma thesis at the University of Piraeus.
