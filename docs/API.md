# API overview

- `GET /health`
- `GET /api/datasets`
- `POST /api/datasets/upload`
- `GET /api/datasets/{dataset_id}/eda`
- `GET /api/datasets/{dataset_id}`
- `DELETE /api/datasets/{dataset_id}`
- `POST /api/train` (returns `202`; poll `GET /api/experiments`)
- `GET /api/experiments`
- `POST /api/models/{experiment_id}/register`
- `GET /api/models`
- `POST /api/models/{model_id}/stage?stage=Staging`
- `POST /api/models/{model_id}/deploy`
- `POST /api/models/{model_id}/rollback`
- `GET /api/deployments`
- `POST /api/predict`
- `GET /api/predictions`
- `GET /api/monitoring/metrics`
- `POST /api/drift/report` (requires explicit `incoming_rows`)
- `GET /api/drift/report`
- `POST /api/retraining/trigger`
- `GET /api/retraining`
- `POST /api/retraining/{job_id}/approval`
- `POST /api/assistant/chat`
- `GET /api/overview`
- `GET /metrics` (Prometheus exposition)

FastAPI provides interactive request and response documentation at `/docs`.

The local MLflow file store records each completed training run, including parameters, metrics, comparison metadata, and the serialized pipeline artifact. Set `MLFLOW_TRACKING_URI` only when an external tracking server is available.
