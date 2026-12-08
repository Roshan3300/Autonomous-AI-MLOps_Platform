import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Bot,
  Boxes,
  ChartNoAxesCombined,
  Database,
  FlaskConical,
  Gauge,
  Layers,
  LoaderCircle,
  Network,
  RefreshCw,
  Rocket,
  Settings,
  Sparkles,
  Send,
  UploadCloud,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./styles.css";

const API = "/api";
async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(API + path, options);
  if (!response.ok) {
    const body = await response.text();
    let message = body;
    try {
      const parsed = JSON.parse(body);
      message = parsed.detail || body;
    } catch {}
    throw new Error(message || `Request failed (${response.status})`);
  }
  return response.json();
}

type Dataset = any;
type Experiment = any;
type Model = any;

const nav = [
  ["Overview", Gauge],
  ["Datasets", Database],
  ["Data Explorer", ChartNoAxesCombined],
  ["AutoML Studio", FlaskConical],
  ["Experiments", Boxes],
  ["Model Registry", Layers],
  ["Deployments", Rocket],
  ["Predictions", Activity],
  ["Monitoring", Network],
  ["Drift Detection", RefreshCw],
  ["Retraining", RefreshCw],
  ["AI Assistant", Bot],
  ["Settings", Settings],
] as const;

function App() {
  const [page, setPage] = useState("Overview");
  const [toast, setToast] = useState("");
  const [systemHealth, setSystemHealth] = useState("checking");
  useEffect(() => {
    fetch("/health")
      .then((response) => {
        if (!response.ok) throw new Error("Backend health check failed");
        return response.json();
      })
      .then((health) => setSystemHealth(health.status))
      .catch(() => setSystemHealth("unavailable"));
  }, []);
  const notify = (text: string) => {
    setToast(text);
    setTimeout(() => setToast(""), 3500);
  };
  return (
    <div className="app">
      <aside>
        <div className="brand">
          <div className="brand-mark">A</div>
          <div>
            <strong>Autonomous</strong>
            <span>MLOPS PLATFORM</span>
          </div>
        </div>
        <nav>
          {nav.map(([label, Icon]) => (
            <button
              key={label}
              className={page === label ? "active" : ""}
              onClick={() => setPage(label)}
            >
              <Icon size={18} />
              {label}
            </button>
          ))}
        </nav>
      </aside>
      <main>
        <header>
          <div>
            <span className="eyebrow">WORKSPACE / {page.toUpperCase()}</span>
            <h1>{page}</h1>
          </div>
          <div className="status">
            <i className={`health-dot ${systemHealth}`} />
            {systemHealth === "healthy"
              ? "System operational"
              : `System ${systemHealth}`}
          </div>
        </header>
        <section className="content">
          {page === "Overview" && <Overview />}
          {page === "Datasets" && <Datasets notify={notify} />}
          {page === "Data Explorer" && <Explorer />}
          {page === "AutoML Studio" && <Training notify={notify} />}
          {page === "Experiments" && <Experiments notify={notify} />}
          {page === "Model Registry" && <Registry notify={notify} />}
          {page === "Deployments" && <Deployments />}
          {page === "Predictions" && <Predictions />}
          {page === "Monitoring" && <Monitoring />}
          {page === "Drift Detection" && <Drift notify={notify} />}
          {page === "Retraining" && <Retraining notify={notify} />}
          {page === "AI Assistant" && <Assistant />}
          {page === "Settings" && <SettingsPage />}
        </section>
      </main>
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}

function Overview() {
  const [data, setData] = useState<any>(null);
  useEffect(() => {
    api<any>("/overview").then(setData).catch(console.error);
  }, []);
  if (!data) return <Loading />;
  const cards = [
    ["Datasets", data.total_datasets, Database],
    ["Experiments", data.total_experiments, FlaskConical],
    ["Trained models", data.trained_models, Boxes],
    ["Registered models", data.registered_models, Layers],
    ["Active deployments", data.active_deployments, Rocket],
    ["Predictions", data.prediction_count, Activity],
    ["Avg latency", `${data.average_latency_ms} ms`, Gauge],
    ["Drift alerts", data.drift_alerts, RefreshCw],
  ] as const;
  const performance = data.latest_training_runs.flatMap((run: any) =>
    (run.metrics?.comparison || []).flatMap((model: any) => {
      const score = model.metrics?.[run.primary_metric];
      return typeof score === "number" && Number.isFinite(score)
        ? [{ name: `${run.id} · ${run.primary_metric} · ${model.name}`, score }]
        : [];
    }),
  );
  const pipeline = data.latest_pipeline_runs?.[0];
  return (
    <>
      <div className="grid six">
        {cards.map(([label, value, Icon]) => (
          <div className="metric" key={label}>
            <Icon />
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>
      <div className="grid two">
        <Panel title="Model comparison · held-out score">
          {performance.length ? (
            <div className="chart">
              <ResponsiveContainer>
                <BarChart data={performance}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="name" hide />
                  <YAxis />
                  <Tooltip />
                  <Bar dataKey="score" fill="#7785ff" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <Empty text="Train a model to see actual evaluation scores" />
          )}
        </Panel>
        <Panel title="Latest training runs">
          {data.latest_training_runs.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Algorithm</th>
                    <th>Started</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {data.latest_training_runs.map((r: any) => (
                    <tr key={r.id}>
                      <td>{r.name}</td>
                      <td>{r.best_model || "—"}</td>
                      <td>{new Date(r.created_at).toLocaleString()}</td>
                      <td>
                        <Badge text={r.status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty text="No training runs yet" />
          )}
        </Panel>
        <Panel title="Latest pipeline execution">
          {pipeline ? (
            <>
              <div className="pipeline-title">
                <strong>{pipeline.experiment_name}</strong>
                {pipeline.duration_seconds != null && (
                  <span>{pipeline.duration_seconds.toFixed(2)}s</span>
                )}
              </div>
              <div className="pipeline">
                {pipeline.stages.map((stage: any, index: number) => (
                  <div className="pipeline-step" key={stage.name}>
                    <div
                      className={`pipeline-node ${stage.status}`}
                      title={stage.status}
                    >
                      {index + 1}
                    </div>
                    <div className="pipeline-label">{stage.name}</div>
                    <Badge text={stage.status} />
                    {index < pipeline.stages.length - 1 && (
                      <div
                        className={`pipeline-edge ${stage.status === "completed" ? "done" : ""}`}
                      />
                    )}
                  </div>
                ))}
              </div>
              {pipeline.error && (
                <div className="inline-error">{pipeline.error}</div>
              )}
            </>
          ) : (
            <Empty text="Upload a dataset and train to see execution progress" />
          )}
        </Panel>
        <Panel title="Model status">
          <div className="health">
            <div className="health-ring">
              <strong>{data.model_health === "healthy" ? "100" : "0"}%</strong>
              <span>healthy</span>
            </div>
            <div>
              <h3>
                {data.model_health === "healthy"
                  ? "All systems nominal"
                  : "No active model"}
              </h3>
              <p>{data.active_deployments} deployment(s) currently active</p>
            </div>
          </div>
        </Panel>
      </div>
      <div className="grid two">
        <Panel title="Recent deployments">
          {data.recent_deployments?.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Model ID</th>
                    <th>Status</th>
                    <th>Created</th>
                  </tr>
                </thead>
                <tbody>
                  {data.recent_deployments.map((deployment: any) => (
                    <tr key={deployment.id}>
                      <td>{deployment.model_id}</td>
                      <td>
                        <Badge text={deployment.status} />
                      </td>
                      <td>
                        {new Date(deployment.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty text="No deployment history yet" />
          )}
        </Panel>
        <Panel title="Recent system activity">
          {data.recent_activity?.length ? (
            <div className="activity-list">
              {data.recent_activity.map((activity: any, index: number) => (
                <div key={`${activity.entity}-${activity.entity_id}-${index}`}>
                  <span className="activity-dot" />
                  <strong>{activity.action.replace(/_/g, " ")}</strong>
                  <span>
                    {activity.entity} #{activity.entity_id}
                  </span>
                  <time>{new Date(activity.created_at).toLocaleString()}</time>
                </div>
              ))}
            </div>
          ) : (
            <Empty text="Activity appears as you use the platform" />
          )}
        </Panel>
      </div>
    </>
  );
}

function Datasets({ notify }: { notify: (v: string) => void }) {
  const [rows, setRows] = useState<Dataset[]>([]);
  const [busy, setBusy] = useState(false);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const pageSize = 10;
  const load = () =>
    api<Dataset[]>("/datasets").then(setRows).catch(console.error);
  useEffect(() => {
    void load();
  }, []);
  const filtered = rows.filter((dataset) =>
    dataset.name.toLowerCase().includes(search.trim().toLowerCase()),
  );
  const visible = filtered.slice(page * pageSize, (page + 1) * pageSize);
  const upload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    const body = new FormData();
    body.append("file", file);
    try {
      await api("/datasets/upload", { method: "POST", body });
      notify("Dataset uploaded");
      load();
    } catch (e) {
      notify("Upload failed: " + (e as Error).message);
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  };
  return (
    <>
      <Panel
        title="Dataset inventory"
        action={
          <label className="button">
            <UploadCloud size={16} />
            {busy ? "Uploading..." : "Upload CSV"}
            <input type="file" accept=".csv,text/csv" onChange={upload} />
          </label>
        }
      >
        <div className="dataset-toolbar">
          <input
            aria-label="Search datasets"
            placeholder="Search uploaded datasets..."
            value={search}
            onChange={(event) => {
              setSearch(event.target.value);
              setPage(0);
            }}
          />
          <span>{filtered.length} dataset(s)</span>
        </div>
        <div className="table-wrap">
          {visible.length ? (
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Rows</th>
                  <th>Columns</th>
                  <th>File size</th>
                  <th>Quality</th>
                  <th>Version</th>
                  <th>Uploaded</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {visible.map((d) => (
                  <tr key={d.id}>
                    <td>{d.name}</td>
                    <td>{d.rows}</td>
                    <td>{d.columns}</td>
                    <td>{(d.file_size_bytes / 1024).toFixed(1)} KB</td>
                    <td>
                      <div className="quality">
                        <span style={{ width: `${d.quality_score}%` }} />{" "}
                        {d.quality_score}%
                      </div>
                    </td>
                    <td>v{d.version}</td>
                    <td>{new Date(d.created_at).toLocaleDateString()}</td>
                    <td>
                      <button
                        className="small danger"
                        onClick={async () => {
                          if (!confirm(`Delete dataset "${d.name}"?`)) return;
                          try {
                            await api(`/datasets/${d.id}`, {
                              method: "DELETE",
                            });
                            notify("Dataset deleted");
                            setPage(0);
                            load();
                          } catch (error) {
                            notify(
                              `Delete failed: ${(error as Error).message}`,
                            );
                          }
                        }}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <Empty
              text={
                search
                  ? "No datasets match this search"
                  : "Upload a CSV to begin"
              }
            />
          )}
        </div>
        {filtered.length > pageSize && (
          <div className="pagination">
            <span>
              Showing {page * pageSize + 1}–
              {Math.min((page + 1) * pageSize, filtered.length)} of{" "}
              {filtered.length}
            </span>
            <button disabled={page === 0} onClick={() => setPage(page - 1)}>
              Previous
            </button>
            <button
              disabled={(page + 1) * pageSize >= filtered.length}
              onClick={() => setPage(page + 1)}
            >
              Next
            </button>
          </div>
        )}
      </Panel>
    </>
  );
}

function Explorer() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selected, setSelected] = useState<number | string>("");
  const [detail, setDetail] = useState<any>(null);
  const [eda, setEda] = useState<any>(null);
  const [histogramColumn, setHistogramColumn] = useState("");
  useEffect(() => {
    void api<Dataset[]>("/datasets").then(setDatasets);
  }, []);
  useEffect(() => {
    if (selected) {
      setDetail(null);
      Promise.all([
        api<any>(`/datasets/${selected}`),
        api<any>(`/datasets/${selected}/eda`),
      ])
        .then(([datasetDetail, edaDetail]) => {
          setDetail(datasetDetail);
          setEda(edaDetail);
          setHistogramColumn(Object.keys(edaDetail.histograms)[0] || "");
        })
        .catch(console.error);
    } else {
      setDetail(null);
      setEda(null);
    }
  }, [selected]);
  return (
    <>
      <Panel title="Data explorer">
        <select value={selected} onChange={(e) => setSelected(e.target.value)}>
          <option value="">Select dataset</option>
          {datasets.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name}
            </option>
          ))}
        </select>
      </Panel>
      {detail && (
        <>
          <div className="grid four">
            <Panel title="Dataset quality">
              <div className="large-stat">
                {detail.quality_score}
                <small>/100</small>
              </div>
            </Panel>
            <Stat label="Rows" value={detail.rows} />
            <Stat label="Columns" value={detail.columns} />
            <Stat label="Duplicate rows" value={detail.metadata.duplicates} />
          </div>
          <div className="grid two">
            <Panel title="Feature distribution">
              {eda && Object.keys(eda.histograms).length ? (
                <>
                  <label className="explorer-select">
                    Numeric column
                    <select
                      value={histogramColumn}
                      onChange={(event) =>
                        setHistogramColumn(event.target.value)
                      }
                    >
                      {Object.keys(eda.histograms).map((column: string) => (
                        <option key={column}>{column}</option>
                      ))}
                    </select>
                  </label>
                  <div className="chart">
                    <ResponsiveContainer>
                      <BarChart data={eda.histograms[histogramColumn]}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="bin" />
                        <YAxis />
                        <Tooltip />
                        <Bar dataKey="count" fill="#7785ff" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </>
              ) : (
                <Empty text="No numeric columns available for histograms" />
              )}
            </Panel>
            <Panel title="Preview">
              {detail.metadata.preview.length ? (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        {Object.keys(detail.metadata.preview[0]).map((k) => (
                          <th key={k}>{k}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {detail.metadata.preview
                        .slice(0, 8)
                        .map((r: any, i: number) => (
                          <tr key={i}>
                            {Object.values(r).map((v: any, j) => (
                              <td key={j}>{String(v ?? "")}</td>
                            ))}
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <Empty />
              )}
            </Panel>
          </div>
          <div className="grid two">
            <Panel title="Missing values">
              <div className="quality-list">
                {Object.entries(eda?.missing_values || {}).map(
                  ([column, count]) => (
                    <div key={column}>
                      <span>{column}</span>
                      <strong>{String(count)}</strong>
                    </div>
                  ),
                )}
              </div>
            </Panel>
            <Panel title="Numerical correlations">
              {eda && Object.keys(eda.correlation).length ? (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Feature</th>
                        <th>Correlation values</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(eda.correlation).map(
                        ([column, values]) => (
                          <tr key={column}>
                            <td>{column}</td>
                            <td>{JSON.stringify(values)}</td>
                          </tr>
                        ),
                      )}
                    </tbody>
                  </table>
                </div>
              ) : (
                <Empty text="At least two numeric columns are needed for correlations" />
              )}
            </Panel>
          </div>
        </>
      )}
    </>
  );
}

function Training({ notify }: { notify: (v: string) => void }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [detail, setDetail] = useState<any>(null);
  const [dataset, setDataset] = useState("");
  const [target, setTarget] = useState("");
  const [task, setTask] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    void api<Dataset[]>("/datasets").then(setDatasets);
  }, []);
  useEffect(() => {
    if (dataset) {
      api<any>(`/datasets/${dataset}`).then((d) => {
        setDetail(d);
        setTarget(
          d.metadata.numeric_columns[0] ||
            d.metadata.categorical_columns[0] ||
            "",
        );
      });
    }
  }, [dataset]);
  const train = async () => {
    if (!dataset || !target) {
      notify("Select a dataset and target");
      return;
    }
    setBusy(true);
    try {
      const run = await api<{ id: number }>("/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: Number(dataset),
          target,
          task_type: task || null,
        }),
      });
      notify("Training queued");
      for (let attempt = 0; attempt < 120; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        const history = await api<Experiment[]>("/experiments");
        const result = history.find((item) => item.id === run.id);
        if (result?.status === "completed") {
          notify(`Training completed: ${result.best_model}`);
          return;
        }
        if (result?.status === "failed") {
          throw new Error(result.metrics?.error || "Training failed");
        }
      }
      throw new Error(
        "Training is still running; check the Experiments page for progress",
      );
    } catch (e) {
      notify("Training failed: " + (e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <Panel title="Configure training">
        <div className="form-grid">
          <label>
            Dataset
            <select
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
            >
              <option value="">Select dataset</option>
              {datasets.map((d) => (
                <option value={d.id} key={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Target column
            <select value={target} onChange={(e) => setTarget(e.target.value)}>
              {detail?.metadata &&
                Object.keys(detail.metadata.dtypes).map((c) => (
                  <option key={c}>{c}</option>
                ))}
            </select>
          </label>
          <label>
            Task
            <select value={task} onChange={(e) => setTask(e.target.value)}>
              <option value="">Auto-detect</option>
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
            </select>
          </label>
          <button className="primary" onClick={train} disabled={busy}>
            {busy ? "Training models..." : "Start AutoML training"}
          </button>
        </div>
      </Panel>
      <Panel title="Training capabilities">
        <div className="chips">
          <span>Train/test split</span>
          <span>Missing-value imputation</span>
          <span>One-hot encoding</span>
          <span>Scaling</span>
          <span>Model comparison</span>
          <span>Reproducible seed</span>
        </div>
      </Panel>
    </>
  );
}

function Experiments({ notify }: { notify: (v: string) => void }) {
  const [rows, setRows] = useState<Experiment[]>([]);
  const load = () => api<Experiment[]>("/experiments").then(setRows);
  useEffect(() => {
    void load();
  }, []);
  const register = async (id: number) => {
    try {
      await api(`/models/${id}/register`, { method: "POST" });
      notify("Model registered");
    } catch (e) {
      notify((e as Error).message);
    }
  };
  return (
    <Panel title="Experiment history">
      <div className="table-wrap">
        {rows.length ? (
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Task</th>
                <th>Best model</th>
                <th>Metric</th>
                <th>Status</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td>{r.name}</td>
                  <td>{r.task_type}</td>
                  <td>{r.best_model || "—"}</td>
                  <td>
                    {r.status === "completed"
                      ? JSON.stringify(r.metrics?.best || {})
                      : "—"}
                  </td>
                  <td>
                    <Badge text={r.status} />
                  </td>
                  <td>
                    {r.status === "completed" && (
                      <button className="small" onClick={() => register(r.id)}>
                        Register
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <Empty text="No experiments yet" />
        )}
      </div>
    </Panel>
  );
}

function Registry({ notify }: { notify: (v: string) => void }) {
  const [rows, setRows] = useState<Model[]>([]);
  const load = () => api<Model[]>("/models").then(setRows);
  useEffect(() => {
    void load();
  }, []);
  const stage = async (id: number, value: string) => {
    try {
      await api(`/models/${id}/stage?stage=${value}`, { method: "POST" });
      notify(`Moved to ${value}`);
      load();
    } catch (e) {
      notify((e as Error).message);
    }
  };
  const deploy = async (id: number) => {
    if (!confirm("Deploy this model to the live prediction endpoint?")) return;
    try {
      await api(`/models/${id}/deploy`, { method: "POST" });
      notify("Model deployed");
      load();
    } catch (e) {
      notify((e as Error).message);
    }
  };
  const rollback = async (id: number) => {
    if (!confirm("Restore this model as the active production deployment?"))
      return;
    try {
      await api(`/models/${id}/rollback`, { method: "POST" });
      notify("Previous model restored");
      load();
    } catch (e) {
      notify((e as Error).message);
    }
  };
  return (
    <Panel title="Registered models">
      <div className="model-grid">
        {rows.map((m) => (
          <article className="model-card" key={m.id}>
            <div>
              <Badge text={m.stage} />
              <span>v{m.version}</span>
            </div>
            <h3>{m.name}</h3>
            <p>{m.model_type}</p>
            <div className="card-actions">
              <button onClick={() => stage(m.id, "Staging")}>
                Promote staging
              </button>
              <button onClick={() => stage(m.id, "Production")}>
                Approve production
              </button>
              <button className="primary" onClick={() => deploy(m.id)}>
                Deploy
              </button>
              {m.stage === "Production" && (
                <button onClick={() => rollback(m.id)}>
                  Rollback to this version
                </button>
              )}
            </div>
          </article>
        ))}
      </div>
      {!rows.length && <Empty text="Register an experiment model to begin" />}
    </Panel>
  );
}

function Deployments() {
  const [rows, setRows] = useState<any[]>([]);
  useEffect(() => {
    api<any[]>("/deployments").then(setRows);
  }, []);
  return (
    <Panel title="Active deployments">
      <div className="table-wrap">
        {rows.length ? (
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Status</th>
                <th>Endpoint</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td>{r.model_name}</td>
                  <td>
                    <Badge text={r.status} />
                  </td>
                  <td>
                    <code>{r.endpoint}</code>
                  </td>
                  <td>{new Date(r.created_at).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <Empty text="No deployments yet" />
        )}
      </div>
    </Panel>
  );
}

function Predictions() {
  const [models, setModels] = useState<Model[]>([]);
  const [model, setModel] = useState("");
  const [json, setJson] = useState('[{"feature": 1}]');
  const [result, setResult] = useState<any>(null);
  useEffect(() => {
    void api<Model[]>("/models").then(setModels);
  }, []);
  const run = async () => {
    try {
      const body = JSON.parse(json);
      setResult(
        await api("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_id: model ? Number(model) : null,
            rows: body,
          }),
        }),
      );
    } catch (e) {
      setResult({ error: (e as Error).message });
    }
  };
  return (
    <div className="grid two">
      <Panel title="Prediction request">
        <label>
          Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="">Active deployment</option>
            {models.map((m) => (
              <option value={m.id} key={m.id}>
                {m.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Input rows (JSON)
          <textarea
            value={json}
            onChange={(e) => setJson(e.target.value)}
            rows={10}
          />
        </label>
        <button className="primary" onClick={run}>
          Generate prediction
        </button>
      </Panel>
      <Panel title="Response">
        <pre>
          {result ? JSON.stringify(result, null, 2) : "No prediction generated"}
        </pre>
      </Panel>
    </div>
  );
}

function Monitoring() {
  const [data, setData] = useState<any>(null);
  useEffect(() => {
    void api<any>("/monitoring/metrics").then(setData);
  }, []);
  if (!data) return <Loading />;
  return (
    <>
      <div className="grid four">
        <Stat label="Prediction count" value={data.prediction_count} />
        <Stat label="Avg latency" value={`${data.average_latency_ms} ms`} />
        <Stat label="Errors" value={data.error_count} />
        <Stat
          label="Error rate"
          value={`${(data.error_rate * 100).toFixed(2)}%`}
        />
        <Stat label="Requests · last hour" value={data.throughput_per_hour} />
      </div>
      <Panel title="Inference requests · last 24 hours">
        <div className="chart">
          <ResponsiveContainer>
            <LineChart data={data.hourly_prediction_volume}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                dataKey="hour"
                tickFormatter={(hour: string) =>
                  new Date(hour).toLocaleTimeString([], { hour: "2-digit" })
                }
              />
              <YAxis />
              <Tooltip />
              <Line
                type="monotone"
                dataKey="requests"
                stroke="#7785ff"
                strokeWidth={2}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Panel>
      <Panel title="Prediction history">
        <div className="table-wrap">
          {data.latest_predictions.length ? (
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Model ID</th>
                  <th>Result</th>
                  <th>Latency</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {data.latest_predictions.map((prediction: any) => (
                  <tr key={prediction.id}>
                    <td>{new Date(prediction.created_at).toLocaleString()}</td>
                    <td>{prediction.model_id ?? "—"}</td>
                    <td>
                      {JSON.stringify(
                        prediction.result?.predictions ??
                          prediction.result?.error,
                      )}
                    </td>
                    <td>{prediction.latency_ms.toFixed(2)} ms</td>
                    <td>
                      <Badge
                        text={prediction.result?.error ? "failed" : "completed"}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <Empty text="No inference requests logged yet" />
          )}
        </div>
      </Panel>
    </>
  );
}

function Drift({ notify }: { notify: (v: string) => void }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState("");
  const [report, setReport] = useState<any>(null);
  const [incomingRows, setIncomingRows] = useState("[]");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    void api<Dataset[]>("/datasets").then(setDatasets);
  }, []);
  const run = async () => {
    if (!dataset) return;
    setBusy(true);
    try {
      const rows = JSON.parse(incomingRows);
      if (!Array.isArray(rows) || !rows.length)
        throw new Error("Provide a non-empty JSON array of incoming rows");
      setReport(
        await api("/drift/report", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: Number(dataset),
            incoming_rows: rows,
            threshold: 0.2,
          }),
        }),
      );
    } catch (error) {
      notify(`Drift report failed: ${(error as Error).message}`);
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <Panel title="Drift detection">
        <div className="form-grid">
          <label>
            Reference dataset
            <select
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
            >
              <option value="">Select dataset</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Incoming rows (JSON)
            <textarea
              rows={5}
              value={incomingRows}
              onChange={(event) => setIncomingRows(event.target.value)}
              placeholder='[{"feature": 12.5, "category": "example"}]'
            />
          </label>
          <button className="primary" disabled={busy || !dataset} onClick={run}>
            {busy ? "Analyzing..." : "Run drift report"}
          </button>
        </div>
      </Panel>
      {report && (
        <Panel title="Latest report">
          <div className="drift-summary">
            <Badge text={report.status} />
            <p>{report.recommended_action}</p>
            <p>{report.affected_features.length} affected feature(s)</p>
            <p>
              Reference {report.reference_size} rows · incoming{" "}
              {report.current_size} rows
            </p>
          </div>
          <p className="muted">{report.performance_note}</p>
          <div className="score-grid">
            {Object.entries(report.drift_scores).map(([k, v]) => (
              <div key={k}>
                <span>{k}</span>
                <strong>{String(v)}</strong>
              </div>
            ))}
          </div>
        </Panel>
      )}
    </>
  );
}

function Retraining({ notify }: { notify: (v: string) => void }) {
  const [models, setModels] = useState<Model[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState("");
  const [jobs, setJobs] = useState<any[]>([]);
  const [busyModel, setBusyModel] = useState<number | null>(null);
  const load = () => api<any[]>("/retraining").then(setJobs);
  useEffect(() => {
    api<Model[]>("/models").then(setModels);
    api<Dataset[]>("/datasets").then((available) => {
      setDatasets(available);
      if (available.length) setDataset(String(available[0].id));
    });
    load();
  }, []);
  const trigger = async (id: number) => {
    if (!confirm("Trigger retraining for this model?")) return;
    setBusyModel(id);
    try {
      const created = await api<{ id: number }>("/retraining/trigger", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: id, dataset_id: Number(dataset) }),
      });
      notify("Retraining started; candidate evaluation is running");
      for (let attempt = 0; attempt < 120; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        const latest = await api<any[]>("/retraining");
        setJobs(latest);
        const status = latest.find((job) => job.id === created.id)?.status;
        if (!status || !["queued", "running"].includes(status)) break;
      }
    } catch (e) {
      notify((e as Error).message);
    } finally {
      setBusyModel(null);
    }
  };
  const decide = async (id: number, approved: boolean) => {
    try {
      await api(`/retraining/${id}/approval`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved }),
      });
      notify(
        approved
          ? "Retraining candidate approved"
          : "Retraining candidate rejected",
      );
      await load();
    } catch (error) {
      notify(`Approval failed: ${(error as Error).message}`);
    }
  };
  return (
    <>
      <Panel title="Available models">
        <div className="form-grid">
          <label>
            Retraining dataset
            <select
              value={dataset}
              onChange={(event) => setDataset(event.target.value)}
            >
              <option value="">Select validated dataset</option>
              {datasets.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="model-grid">
          {models.map((m) => (
            <article className="model-card" key={m.id}>
              <h3>{m.name}</h3>
              <p>{m.stage}</p>
              <button
                className="primary"
                disabled={!dataset || busyModel !== null}
                onClick={() => trigger(m.id)}
              >
                {busyModel === m.id
                  ? "Training candidate..."
                  : "Trigger retraining"}
              </button>
            </article>
          ))}
        </div>
        {!models.length && <Empty />}
      </Panel>
      <Panel title="Retraining history">
        <div className="table-wrap">
          {jobs.length ? (
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Status</th>
                  <th>Reason</th>
                  <th>Metric comparison</th>
                  <th>Candidate</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((j) => (
                  <tr key={j.id}>
                    <td>{j.id}</td>
                    <td>
                      <Badge text={j.status} />
                    </td>
                    <td>{j.reason}</td>
                    <td>
                      {j.primary_metric
                        ? `${j.primary_metric}: ${j.old_metrics?.best?.[j.primary_metric] ?? "—"} → ${j.new_metrics?.best?.[j.primary_metric] ?? "—"}`
                        : j.new_metrics?.error || "Waiting for candidate"}
                    </td>
                    <td>
                      {j.candidate_version ? `v${j.candidate_version}` : "—"}
                    </td>
                    <td>
                      {j.status === "awaiting_approval" && (
                        <>
                          <button
                            className="small"
                            onClick={() => decide(j.id, true)}
                          >
                            Approve
                          </button>{" "}
                          <button
                            className="small danger"
                            onClick={() => decide(j.id, false)}
                          >
                            Reject
                          </button>
                        </>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <Empty />
          )}
        </div>
      </Panel>
    </>
  );
}

function Assistant() {
  const [messages, setMessages] = useState<
    { role: string; text: string; warning?: boolean; error?: boolean }[]
  >([
    {
      role: "assistant",
      text: "I can inspect your platform data and help explain what is happening.",
    },
  ]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [provider, setProvider] = useState("checking");
  const chatEnd = useRef<HTMLDivElement>(null);
  useEffect(() => {
    fetch("/health")
      .then((response) => {
        if (!response.ok) throw new Error("Health check failed");
        return response.json();
      })
      .then((health) => setProvider(health.groq_configured ? "groq" : "local"))
      .catch(() => setProvider("unavailable"));
  }, []);
  useEffect(() => {
    chatEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);
  const prompts = [
    "Summarize platform state",
    "Show recent training metrics",
    "Are there active deployments?",
    "Check for drift reports",
  ];
  const send = async (prompt = input) => {
    if (!prompt.trim() || sending) return;
    const text = prompt.trim();
    setInput("");
    setMessages((m) => [...m, { role: "user", text }]);
    setSending(true);
    try {
      const r = await api<any>("/assistant/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });
      setProvider(r.mode === "groq" ? "groq" : "local");
      setMessages((m) => [
        ...m,
        { role: "assistant", text: r.reply, warning: Boolean(r.warning) },
      ]);
    } catch (e) {
      setMessages((m) => [
        ...m,
        { role: "assistant", text: (e as Error).message, error: true },
      ]);
    } finally {
      setSending(false);
    }
  };
  return (
    <Panel
      title="AI MLOps assistant"
      action={
        <span className={`assistant-provider ${provider}`}>
          <i />
          {provider === "groq"
            ? "Groq connected"
            : provider === "local"
              ? "Local insights"
              : provider === "checking"
                ? "Connecting"
                : "Backend unavailable"}
        </span>
      }
    >
      <div className="assistant-toolbar">
        <div>
          <Sparkles size={16} />
          <span>Answers grounded in your current platform data</span>
        </div>
        <span>{provider === "local" ? "No API key needed for local insights" : "MLOps copilot"}</span>
      </div>
      {messages.length === 1 && (
        <div className="assistant-welcome">
          <div className="assistant-orb"><Bot size={23} /></div>
          <div>
            <strong>What would you like to know?</strong>
            <p>Ask a question or choose a starting point below.</p>
          </div>
          <div className="prompt-list">
            {prompts.map((prompt) => (
              <button key={prompt} onClick={() => send(prompt)} disabled={sending}>
                {prompt}
              </button>
            ))}
          </div>
        </div>
      )}
      <div className="chat">
        {messages.map((m, i) => (
          <div
            className={`message ${m.role}${m.warning ? " warning" : ""}${m.error ? " error" : ""}`}
            key={i}
          >
            {m.text}
          </div>
        ))}
        {sending && (
          <div className="assistant-thinking">
            <LoaderCircle size={15} />
            Reading platform data...
          </div>
        )}
        <div ref={chatEnd} />
      </div>
      <div className="chat-input">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && send()}
          placeholder="Ask about the platform..."
          aria-label="Ask the MLOps assistant"
        />
        <button className="primary" onClick={() => send()} disabled={sending || !input.trim()}>
          {sending ? <LoaderCircle size={15} className="spin" /> : <Send size={15} />}
          {sending ? "Thinking" : "Send"}
        </button>
      </div>
    </Panel>
  );
}

function SettingsPage() {
  return (
    <Panel title="Configuration">
      <div className="settings">
        <div>
          <strong>Groq API</strong>
          <p>Set GROQ_API_KEY in the backend environment.</p>
        </div>
        <div>
          <strong>Database</strong>
          <p>SQLite local fallback; set DATABASE_URL for PostgreSQL.</p>
        </div>
        <div>
          <strong>MLflow</strong>
          <p>Configure MLFLOW_TRACKING_URI for an external server.</p>
        </div>
      </div>
    </Panel>
  );
}

function Panel({
  title,
  action,
  children,
}: {
  title: string;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>{title}</h2>
        {action}
      </div>
      {children}
    </div>
  );
}
function Badge({ text }: { text: string }) {
  return (
    <span
      className={`badge ${text === "completed" || text === "active" || text === "healthy" ? "good" : text === "failed" || text === "rejected" ? "bad" : "neutral"}`}
    >
      {text}
    </span>
  );
}
function Empty({ text = "No data available" }: { text?: string }) {
  return <div className="empty">{text}</div>;
}
function Loading() {
  return <div className="loading">Loading platform data...</div>;
}
function Stat({ label, value }: { label: string; value: any }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
