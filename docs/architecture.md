# System Architecture

## Data Flow

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  UCI Dataset │───►│  Validation  │───►│  Feature     │───►│  Feature     │
│  (CSV)       │    │  (Quality    │    │  Engineering │    │  Store       │
│              │    │   Checks)    │    │              │    │  (Parquet)   │
└──────────────┘    └──────────────┘    └──────────────┘    └──────┬───────┘
                                                                   │
                    ┌──────────────┐    ┌──────────────┐           │
                    │  Model       │    │  ML Training │◄──────────┘
                    │  Registry    │◄───│  + MLflow    │
                    │  (MLflow)    │    │  Tracking    │
                    └──────┬───────┘    └──────────────┘
                           │
              ┌────────────┴────────────┐
              │                         │
       ┌──────▼──────┐          ┌──────▼───────┐
       │  FastAPI    │          │  Streamlit   │
       │  Serving    │          │  Dashboard   │
       │  (REST API) │          │  (4 pages)   │
       └──────┬──────┘          └──────────────┘
              │
       ┌──────▼──────┐
       │  Monitoring │──── drift? ──► Retrain
       │  (Evidently)│
       └─────────────┘
```

## Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Orchestration | Prefect | Schedules and runs pipeline tasks |
| Data Validation | Custom (pandas-based) | Quality gates on incoming data |
| Feature Store | Versioned Parquet | Reproducible, versioned feature sets |
| ML Training | scikit-learn, XGBoost | Model training and comparison |
| Experiment Tracking | MLflow | Logs params, metrics, models |
| Model Registry | MLflow | Version and promote models |
| API Serving | FastAPI | REST endpoint for predictions |
| Dashboard | Streamlit | Visualization of all components |
| Monitoring | scipy (KS test) | Drift detection |

## Pipelines

1. **Data Pipeline**: Ingest → Validate → Preprocess → Feature Store
2. **Training Pipeline**: Load Features → Train Models → Evaluate → Promote Best
3. **Monitoring Pipeline**: Load Reference → Simulate Current → Detect Drift → Alert
4. **Full Pipeline**: Runs all three in sequence
