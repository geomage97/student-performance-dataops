# Runbook: How to Run the Project

## Prerequisites

- Python 3.10 or 3.11
- pip

## Quick Start

### 1. Setup Environment

```bash
cd student-performance-dataops
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
python pipelines/full_pipeline.py
```

This runs:
1. Data ingestion and validation
2. Feature engineering and storage
3. Model training (3 models) with MLflow tracking
4. Model promotion to Production
5. Drift monitoring

### 3. View Results

**MLflow Experiment Tracker:**
```bash
mlflow ui
# Open http://127.0.0.1:5000
```

**Streamlit Dashboard:**
```bash
streamlit run dashboard/app.py
# Open http://localhost:8501
```

**FastAPI Prediction Server:**
```bash
uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/docs for interactive API docs
```

### 4. Run Tests

```bash
pytest tests/ -v
```

## Individual Pipelines

```bash
# Data pipeline only
python pipelines/data_pipeline.py

# Training pipeline only
python pipelines/train_pipeline.py

# Monitoring pipeline only
python pipelines/monitor_pipeline.py
```

## Docker (Optional)

```bash
docker-compose up --build
```

Services:
- Dashboard: http://localhost:8501
- API: http://localhost:8000
- MLflow: http://localhost:5000
