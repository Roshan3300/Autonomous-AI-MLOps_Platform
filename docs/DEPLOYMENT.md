# Deployment and configuration

## Local development

Create a local `.env` using the safe template, install backend requirements, and run FastAPI from `backend/`:

```powershell
Copy-Item backend\.env.example .env
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
Set-Location backend
py -3.11 -m uvicorn app.main:app --reload --port 8000
```

In another terminal:

```powershell
Set-Location D:\pro_py\MLOPS\frontend
npm install
npm run dev
```

## Docker Compose

Start Docker Desktop, then from the repository root:

```powershell
docker compose up --build
```

Compose exposes the web app on port 5173 and API on port 8000. SQLite and local artifacts persist in named Docker volumes. Set `GROQ_API_KEY` in the shell or a root `.env` file to enable the optional assistant.

## External services and AWS

The local application does not require AWS credentials. S3 artifact storage, EC2 provisioning, ECR publishing, PostgreSQL service orchestration, external MLflow, Prometheus/Grafana, and AWS deployment automation have not been implemented or verified. Do not treat this configuration as production AWS infrastructure.

For production, add authentication and authorization, TLS, a managed database, controlled artifact storage, a durable job queue, secret management, network restrictions, and audit/backup policies before exposing the API publicly.

## Health and metrics

- `GET /health` checks the database connection and reports whether a Groq key is configured.
- `GET /metrics` exposes application request count and latency in Prometheus format.
- Inference-specific metrics are available at `GET /api/monitoring/metrics`.
