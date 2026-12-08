# Testing

Run backend tests from the repository root:

```powershell
cd backend
pytest -q
```

Build the frontend:

```powershell
cd frontend
npm install
npm run build
```

The API suite exercises upload validation and EDA, asynchronous classification and regression training, MLflow artifact/metric logging, registry, deployment, prediction (including unseen categories and invalid input), monitoring, drift against explicit incoming rows, retraining, metric approval/rejection, and rollback.

Docker Compose syntax can be checked with `docker compose config`. Run the services with `docker compose up --build` after starting Docker Desktop.
