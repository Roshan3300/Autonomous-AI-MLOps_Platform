# Architecture

```text
React + Vite Dashboard
        |
        v
FastAPI API
        |
        +-- Dataset and validation services
        +-- EDA metadata and summaries
        +-- Sklearn training pipelines
        +-- Experiment and model registry
        +-- Deployment and prediction service
        +-- Monitoring and drift reports
        +-- Retraining and approval workflow
        |
        v
SQLite / PostgreSQL
        |
        v
Local artifact storage
```

The backend stores structured metadata in SQLAlchemy and stores uploaded CSV and trained model artifacts on the filesystem. Replace the SQLite database and local volume with PostgreSQL and S3-backed storage for production.

All prediction models are loaded from the exact joblib pipeline trained by the platform, so preprocessing and inference remain aligned.
