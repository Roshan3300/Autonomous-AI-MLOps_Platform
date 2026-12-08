from io import BytesIO

import mlflow
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.api.routes as routes
from app.core.database import Base, get_db
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    test_session = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        db = test_session()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(routes, "SessionLocal", test_session)
    monkeypatch.setattr(routes, "UPLOAD_DIR", tmp_path / "datasets")
    monkeypatch.setattr(routes, "MODEL_DIR", tmp_path / "models")
    routes.UPLOAD_DIR.mkdir()
    routes.MODEL_DIR.mkdir()
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


def upload(client, contents, filename="sample.csv"):
    return client.post(
        "/api/datasets/upload",
        files={"file": (filename, BytesIO(contents.encode()), "text/csv")},
    )


def classification_csv():
    rows = ["feature,kind,target"]
    for i in range(100):
        feature = "" if i == 0 else str(i)
        category = "" if i == 1 else f"category_{i % 3}"
        rows.append(f"{feature},{category},{int(i >= 50)}")
    return "\n".join(rows)


def test_health_upload_validation_and_assistant_fallback(client, monkeypatch):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["database"] == "connected"
    assert upload(client, "feature,feature\n1,2\n").status_code == 400
    assert upload(client, "feature,target\n").status_code == 400
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assistant = client.post("/api/assistant/chat", json={"message": "Summarize platform state"})
    assert assistant.status_code == 200
    assert assistant.json()["mode"] == "local"

    upload(client, classification_csv(), "team-data.csv")
    details = client.post("/api/assistant/chat", json={"message": "Show dataset details"})
    assert details.status_code == 200
    assert details.json()["mode"] == "local"
    assert "team-data" in details.json()["reply"]
    assert "100 rows" in details.json()["reply"]


def test_classification_to_deployment_prediction_and_monitoring(client):
    uploaded = upload(client, classification_csv())
    assert uploaded.status_code == 200
    dataset = uploaded.json()
    detail = client.get(f"/api/datasets/{dataset['id']}")
    assert detail.status_code == 200
    assert detail.json()["metadata"]["preview"]
    assert detail.json()["metadata"]["missing"]["feature"] == 1
    assert detail.json()["metadata"]["missing"]["kind"] == 1
    eda = client.get(f"/api/datasets/{dataset['id']}/eda")
    assert eda.status_code == 200
    assert "feature" in eda.json()["histograms"]

    trained = client.post("/api/train", json={
        "dataset_id": dataset["id"], "target": "target", "task_type": "classification",
    })
    assert trained.status_code == 202, trained.text
    experiment_id = trained.json()["id"]
    experiment = next(run for run in client.get("/api/experiments").json() if run["id"] == experiment_id)
    assert experiment["status"] == "completed"
    assert experiment["mlflow_run_id"]
    comparison = experiment["metrics"]["comparison"]
    xgboost_result = next(model for model in comparison if model["name"] == "xgboost")
    assert "error" not in xgboost_result["metrics"]
    mlflow_run = mlflow.get_run(experiment["mlflow_run_id"])
    assert mlflow_run.data.params["best_model"] == experiment["best_model"]
    assert any("evaluation.json" in item.path for item in mlflow.tracking.MlflowClient().list_artifacts(experiment["mlflow_run_id"]))

    registered = client.post(f"/api/models/{experiment['id']}/register")
    assert registered.status_code == 200, registered.text
    model_id = registered.json()["id"]
    assert client.post(f"/api/models/{model_id}/deploy").status_code == 409
    assert client.post(f"/api/models/{model_id}/stage?stage=Staging").status_code == 200
    deployed = client.post(f"/api/models/{model_id}/deploy")
    assert deployed.status_code == 200, deployed.text
    assert client.post(f"/api/models/{model_id}/stage?stage=Production").status_code == 200
    rollback = client.post(f"/api/models/{model_id}/rollback")
    assert rollback.status_code == 200
    assert rollback.json()["status"] == "active"

    prediction = client.post("/api/predict", json={
        "model_id": model_id, "rows": [{"feature": 75, "kind": "unseen_category"}],
    })
    assert prediction.status_code == 200, prediction.text
    assert len(prediction.json()["predictions"]) == 1
    failed_prediction = client.post("/api/predict", json={
        "model_id": model_id, "rows": [{"kind": "missing numeric feature"}],
    })
    assert failed_prediction.status_code == 400
    monitoring = client.get("/api/monitoring/metrics").json()
    assert monitoring["prediction_count"] == 2
    assert monitoring["error_count"] == 1
    assert len(monitoring["hourly_prediction_volume"]) == 24
    overview = client.get("/api/overview").json()
    assert overview["total_experiments"] == 1
    assert overview["latest_pipeline_runs"][0]["stages"][3]["status"] == "completed"


def test_drift_requires_incoming_data(client):
    dataset = upload(client, classification_csv()).json()
    assert client.post("/api/drift/report", json={"dataset_id": dataset["id"]}).status_code == 422
    report = client.post("/api/drift/report", json={
        "dataset_id": dataset["id"],
        "incoming_rows": [{"feature": 1000, "kind": "new_category"}],
        "threshold": 0.2,
    })
    assert report.status_code == 200, report.text
    body = report.json()
    assert body["status"] == "drift_detected"
    assert body["performance_degradation_assessed"] is False


def test_retraining_executes_and_requires_metric_approval(client):
    dataset = upload(client, classification_csv()).json()
    experiment = client.post("/api/train", json={
        "dataset_id": dataset["id"], "target": "target", "task_type": "classification",
    }).json()
    model = client.post(f"/api/models/{experiment['id']}/register").json()
    response = client.post("/api/retraining/trigger", json={"model_id": model["id"]})
    assert response.status_code == 200, response.text
    jobs = client.get("/api/retraining").json()
    job = jobs[0]
    assert job["status"] == "awaiting_approval"
    assert job["candidate_model_id"]
    decision = client.post(f"/api/retraining/{job['id']}/approval", json={"approved": True})
    assert decision.status_code == 200, decision.text
    assert decision.json()["status"] in {"approved", "rejected"}
    if decision.json()["status"] == "approved":
        deployments = client.get("/api/deployments").json()
        assert deployments[0]["model_id"] == job["candidate_model_id"]


def test_regression_training(client):
    rows = ["feature,target"] + [f"{i},{3 * i + 2}" for i in range(100)]
    dataset = upload(client, "\n".join(rows)).json()
    missing_target = client.post("/api/train", json={
        "dataset_id": dataset["id"], "target": "missing", "task_type": "regression",
    })
    assert missing_target.status_code == 400
    trained = client.post("/api/train", json={
        "dataset_id": dataset["id"], "target": "target", "task_type": "regression",
    })
    assert trained.status_code == 202, trained.text
    result = next(run for run in client.get("/api/experiments").json() if run["id"] == trained.json()["id"])
    assert result["status"] == "completed"
    assert "rmse" in result["metrics"]["best"]
