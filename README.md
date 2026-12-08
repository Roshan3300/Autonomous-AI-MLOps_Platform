# Autonomous AI MLOps Platform

A local-first, end-to-end MLOps application built with FastAPI, SQLAlchemy, scikit-learn, and React.

## Features

- Real CSV upload, validation, preview, metadata, quality scoring, and deletion
- Dataset search, paging, upload metadata, data explorer, histograms, missing values, and correlations
- Classification and regression AutoML training
- Real model pipelines with train-only preprocessing, imputation, encoding, scaling, and held-out evaluation
- Asynchronous training jobs with MLflow parameters, metrics, and model artifact logging
- Model lifecycle stages, deployment, prediction, prediction logging, and rollback
- Prediction latency, error rate, request history, and actual 24-hour volume metrics
- Drift analysis compares supplied incoming rows to uploaded reference data
- Background retraining with an actual candidate model, metric comparison, approval, and promotion
- Groq API assistant grounded in retrieved platform context, with a non-LLM fallback

## Quick start

### Backend

```powershell
cd D:\pro_py\MLOPS
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
Set-Location backend
py -3.11 -m uvicorn app.main:app --reload --port 8000
```

Open API documentation at `http://localhost:8000/docs`.

### Frontend

```powershell
cd D:\pro_py\MLOPS\frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### Docker

```powershell
docker compose up --build
```

Frontend: `http://localhost:5173`  
Backend: `http://localhost:8000/docs`

## Configuration

Copy `backend\.env.example` to `.env` in the repository root, then set any optional credentials there. The application loads this file and uses SQLite by default.

```powershell
Copy-Item backend\.env.example .env
```

- `DATABASE_URL`: SQLite or PostgreSQL SQLAlchemy URL
- `CORS_ORIGINS`: comma-separated frontend origins
- `GROQ_API_KEY`: optional Groq credential
- `GROQ_MODEL`: optional Groq model name
- `MLFLOW_TRACKING_URI`: optional MLflow server URL; blank uses a local MLflow file store

Model artifacts, datasets, and the default MLflow file store are kept under `backend/artifacts/`. They are never exposed as raw paths in dataset API responses.

## Core workflow

1. Upload a CSV.
2. Open **Data Explorer** or **AutoML Studio**.
3. Select a target and optionally override classification/regression.
4. Start training; watch job status in Experiments and inspect held-out model metrics.
5. Register a completed experiment.
6. Promote the model to Staging or Production, then deploy.
7. Generate real predictions.
8. Submit incoming JSON rows for drift comparison.
9. Select a retraining dataset; compare the retrained candidate's primary metric before approval.

## Current scope and limitations

- The local MLflow tracking store is functional. An MLflow server and MLflow Model Registry service are not included; model lifecycle records are maintained by this app's SQL database.
- Groq uses its OpenAI-compatible chat-completions API when a key is configured. LangGraph orchestration is not implemented.
- Training and retraining use FastAPI in-process background tasks. Jobs are not durable across a process restart and this is not a distributed job queue.
- Model selection compares held-out F1 for classification or R² for regression. Cross-validation and hyperparameter search are not currently implemented.
- Drift reports use the platform's numeric mean-shift and categorical distribution comparison; Evidently AI is not integrated. Performance degradation is not inferred without labels.
- Prometheus exposition is available at `/metrics`, but Prometheus and Grafana services/dashboards are not included in Compose.
- Artifacts are local filesystem files; S3, EC2, and ECR deployment are not implemented or verified.
- Authentication and multi-user authorization are not implemented. Run only in a trusted local environment; do not expose this service publicly.
- Docker configuration was validated, but Docker runtime execution requires Docker Desktop to be running.

See [deployment notes](docs/DEPLOYMENT.md) and [database notes](docs/DATABASE.md) for operational details.




Set-Location D:\pro_py\MLOPS\frontend
npm run dev

Set-Location D:\pro_py\MLOPS\backend
py -3.11 -m uvicorn app.main:app --reload --port 8000