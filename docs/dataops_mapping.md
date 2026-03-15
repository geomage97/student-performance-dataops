# DataOps Cookbook Concepts Mapping

This document maps project components to concepts from "The DataOps Cookbook" (2nd Edition) by Christopher Bergh, Gil Benghiat, and Eran Strod.

## Value Pipeline

The Value Pipeline delivers data to users on a continuous basis. In our project:

| Value Pipeline Stage | Implementation |
|---------------------|---------------|
| Data Source | UCI Student Performance dataset (CSV) |
| Data Ingestion | `src/data/ingest.py` |
| Quality Gate | `src/data/validate.py` — automated data checks |
| Data Transformation | `src/data/preprocess.py` — feature engineering |
| Data Storage | `src/data/feature_store.py` — versioned Parquet files |
| Analytics | ML model predictions |
| Value Delivery | FastAPI endpoint + Streamlit dashboard |
| Monitoring | Drift detection with SPC control charts |

## Innovation Pipeline

The Innovation Pipeline develops new analytics. In our project:

| Innovation Stage | Implementation |
|-----------------|---------------|
| Experimentation | Jupyter notebooks for EDA |
| Model Development | MLflow experiment tracking with 3 models |
| Testing | pytest test suite |
| Deployment | MLflow Model Registry promotion |

## Statistical Process Control (SPC)

| SPC Concept | Implementation |
|-------------|---------------|
| Control Limits | Data validation checks (min/max ranges, expected values) |
| Control Charts | SPC chart on Monitoring dashboard page |
| Out-of-Control Signals | Drift detection alerts when KS test p-value < threshold |
| Jidoka (auto-defect detection) | Pipeline stops when validation fails |
| Poka Yoke (error prevention) | Pydantic input validation on API |

## The 7 Steps of DataOps

| Step | Implementation |
|------|---------------|
| 1. Add Data and Logic Tests | pytest tests + data validation checks |
| 2. Use Version Control | Git for code, versioned Parquet for data |
| 3. Branch and Merge | Git branching workflow |
| 4. Use Multiple Environments | MLflow model stages (None → Production) |
| 5. Reuse and Containerize | Docker support, modular Python packages |
| 6. Parameterize Processing | `config/config.yaml` — no hardcoded values |
| 7. Work Without Fear | Automated testing + monitoring = safe deployments |

## 4-Stage Maturity Model

| Stage | Where in Project |
|-------|-----------------|
| Stage 1: Reactive | Baseline notebook approach (notebooks/) |
| Stage 2: Managed | Automated pipelines with Prefect, version control |
| Stage 3: Proactive | Monitoring, drift detection, SPC charts |
| Stage 4: Optimized | Full CI/CD, containerization, feedback loops |
