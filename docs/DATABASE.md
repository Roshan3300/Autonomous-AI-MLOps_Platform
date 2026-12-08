# Database and artifact storage

SQLAlchemy models are created on startup using `Base.metadata.create_all`.

| Entity | Purpose |
| --- | --- |
| `datasets` | Uploaded CSV metadata, quality summary, and private artifact location |
| `experiments` | Training status, target/task, held-out metrics, MLflow run ID, and artifact link |
| `registered_models` | Model version, stage, metrics, and trusted local pipeline artifact |
| `deployments` | Active/rolled-back model endpoint records |
| `predictions` | Input/output record, model ID, latency, and failed inference result |
| `drift_reports` | Drift status and feature-level comparison results |
| `retraining_jobs` | Candidate retraining progress, comparison metrics, and approval state |
| `audit_logs` | Recorded lifecycle and operational actions |

SQLite is the default for local development. Set `DATABASE_URL` to a SQLAlchemy-compatible PostgreSQL URL when an external PostgreSQL instance is available. The project currently creates tables directly and does not include Alembic migrations; schema changes require a planned migration before production deployment.

CSV files, trained joblib pipelines, and the default MLflow file store live under `backend/artifacts/` in local development. Docker uses named persistent volumes for database and artifact storage. Artifact paths are not returned by the dataset listing API, and model artifact loading is restricted to the platform model-artifact directory.
