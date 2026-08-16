<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:4f8cff,100:3ecf8e&height=220&section=header&text=AI%20Data%20Scientist%20Agent&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Upload%20a%20CSV.%20Get%20a%20trained%2C%20explained%20ML%20model.&descAlignY=58&descSize=16" width="100%"/>

<a href="#"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&duration=2800&pause=900&color=4F8CFF&center=true&vCenter=true&width=700&lines=Upload+CSV+%E2%86%92+Pick+Target+%E2%86%92+Bring+Your+Own+Groq+Key;Deterministic+ML.+AI-Explained+Results.;Flask+%2B+Streamlit+%2B+Agno+%2B+Groq+%2B+scikit-learn" alt="Typing SVG" /></a>

<br/>

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-4f8cff?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-REST%20API-000000?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-ML%20Engine-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
</p>
<p>
  <img src="https://img.shields.io/badge/Agno-AI%20Agent-3ecf8e?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Groq-LLM%20Inference-f0576b?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/pytest-27%20passing-3ecf8e?style=for-the-badge&logo=pytest&logoColor=white" />
</p>
<p>
  <img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/status-active-brightgreen?style=flat-square" />
  <img src="https://img.shields.io/badge/PRs-welcome-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/made%20in-Lahore%2C%20Pakistan-critical?style=flat-square" />
</p>

<sub>Built by <a href="https://github.com/saifullah857">@saifullah857</a> · AI/ML Engineer & Instructor</sub>

</div>

<br/>

<div align="center">

### 🔴 Live Demo

| App | Link |
|---|---|
| 🖥️ **Main App (Upload / Analyze)** | **https://ai-data-scientist-agent-production.up.railway.app** |
| 📊 **ML Dashboard (Streamlit)** | **https://ai-data-scientist-agent-production-17de.up.railway.app** |

<sub>Start at the Main App link — upload a CSV, paste your own Groq API key, and the dashboard link opens automatically once analysis completes.</sub>

</div>

<br/>

> **The core idea:** the LLM never touches a single number. All profiling, cleaning, encoding, scaling, training, and scoring is done by deterministic Python (pandas / scikit-learn). The Agno + Groq agent is only ever handed *finished results* and asked to explain them in plain language — with a template-based fallback if no key is provided or the AI call fails.

<br/>

## 📚 Table of Contents

- [🔴 Live Demo](#-live-demo)
- [✨ Overview](#-overview)
- [🖼️ Live Demo Walkthrough](#️-live-demo-walkthrough)
- [🏗️ Architecture](#️-architecture)
- [🚀 Features](#-features)
- [🧰 Tech Stack](#-tech-stack)
- [📁 Folder Structure](#-folder-structure)
- [⚡ Quick Start (uv)](#-quick-start-uv)
- [🔑 Environment Variables](#-environment-variables)
- [🐳 Docker Deployment](#-docker-deployment)
- [🧪 Testing](#-testing)
- [🔒 Security](#-security)
- [🧭 How It Works](#-how-it-works)
- [⚠️ Limitations](#️-limitations)
- [🗺️ Roadmap](#️-roadmap)

<br/>

## ✨ Overview

```
Upload a CSV  →  pick a target column  →  paste your own Groq API key
      ↓
The agent automatically profiles → cleans → explores → preprocesses
→ trains several models → evaluates → explains the results → hands you
a live prediction form.
```

No dataset-specific code. No hardcoded columns. No LLM doing math.

<br/>

## 🖼️ Live Demo Walkthrough

<sub>Screenshots below are from a real run analyzing a housing-price dataset (`price` as target — automatically detected as a **regression** problem).</sub>

### 1 · Landing Page — Upload & Configure

<div align="center">
<img src="docs/screenshots/01-landing-page.jpg" width="85%" alt="Landing page with CSV upload, Groq key input, and target column selector"/>
</div>

Drag-and-drop a CSV, paste a Groq key (password-masked, never stored), and pick the column to predict from a dropdown populated live from the uploaded file.

<br/>

### 2 · Real-Time Pipeline Progress

<table>
<tr>
<td width="50%"><img src="docs/screenshots/02-upload-and-progress.jpg" alt="Upload confirmed, target selected, analysis in progress"/></td>
<td width="50%"><img src="docs/screenshots/03-pipeline-steps.jpg" alt="Pipeline steps list and progress percentage"/></td>
</tr>
</table>

The frontend polls `GET /api/status/<session_id>` and shows live stage-by-stage progress — *Profiling → Cleaning → EDA → Preprocessing → Training → Evaluating → Explaining → Completed* — while the backend crunches the actual pipeline on a background thread.

<br/>

### 3 · ML Dashboard — Dataset Overview

<div align="center">
<img src="docs/screenshots/04-dashboard-overview.jpg" width="85%" alt="Streamlit dashboard overview tab showing rows, columns, dtypes, missing %"/>
</div>

The Streamlit dashboard opens automatically once analysis completes, pre-loaded with the right session via `?session_id=`. Sidebar shows target, detected problem type, and the winning model at a glance.

<div align="center">
<img src="docs/screenshots/05-descriptive-statistics.jpg" width="85%" alt="Descriptive statistics table for numeric columns"/>
</div>

<br/>

### 4 · Data Quality Report

<div align="center">
<img src="docs/screenshots/06-data-quality-report.jpg" width="85%" alt="Data quality report listing outliers, duplicates, and severity"/>
</div>

Every issue — missing values, duplicates, constant columns, high cardinality, IQR outliers — is **reported, never silently dropped**. Outliers stay in the data unless you explicitly say otherwise.

<br/>

### 5 · Automated EDA

<table>
<tr>
<td width="50%"><img src="docs/screenshots/07-eda-charts.jpg" alt="Histograms and box plots for numeric columns"/></td>
<td width="50%"><img src="docs/screenshots/08-eda-correlation.jpg" alt="Frequency plots and correlation matrix heatmap"/></td>
</tr>
</table>

Histograms, box plots, categorical frequency plots, and a correlation heatmap — generated automatically and bounded so a 50-column dataset doesn't produce 200 useless charts.

<br/>

### 6 · Preprocessing Summary

<div align="center">
<img src="docs/screenshots/09-preprocessing-summary.jpg" width="85%" alt="Preprocessing summary showing numeric/categorical feature split and train/test row counts"/>
</div>

Problem type detection reasoning, numeric vs. categorical feature split, dropped columns (and why), and the exact train/test row counts — all computed by rule-based Python, not guessed by the LLM.

<br/>

### 7 · Model Training & Evaluation

<table>
<tr>
<td width="50%"><img src="docs/screenshots/10-model-training.jpg" alt="Model training tab showing per-model training time"/></td>
<td width="50%"><img src="docs/screenshots/11-model-evaluation.jpg" alt="Model comparison table ranked by R2, with bar chart"/></td>
</tr>
</table>

Every candidate model is trained, timed, and ranked — regression by **R²**, classification by **F1** (never raw accuracy alone, so imbalanced datasets don't crown a lazy model). A failed model is isolated and reported without crashing the run.

<br/>

### 8 · Feature Importance

<div align="center">
<img src="docs/screenshots/12-feature-importance.jpg" width="85%" alt="Feature importance table for the winning model"/>
</div>

<br/>

### 9 · Live Prediction Interface

<div align="center">
<img src="docs/screenshots/13-prediction-form.jpg" width="85%" alt="Auto-generated prediction form built from the dataset schema"/>
</div>

The prediction form is **generated from the dataset's own schema** — numeric fields get steppers, categorical fields get dropdowns of real observed values — and runs through the *exact* fitted preprocessing pipeline used during training. No re-implemented logic, no train/predict skew.

<br/>

## 🏗️ Architecture

Two independent services, connected only through a shared `outputs/<session_id>/` directory and a session id — never merged into one process.

```mermaid
flowchart TD
    U[👤 User] -->|CSV + Groq key + target| UI[HTML / CSS / JS + Flask UI]
    UI --> API[Flask REST API]
    API --> PIPE[Deterministic ML Pipeline<br/>profiling → EDA → preprocessing →<br/>training → evaluation → best model]
    PIPE --> OUT[(outputs/session_id/*.json<br/>+ *.joblib artifacts)]
    PIPE --> AGENT[🤖 Agno + Groq Agent<br/>explains results only]
    OUT --> DASH[📊 Streamlit ML Dashboard]
    AGENT --> OUT
    UI -.dashboard link.-> DASH
```

| Service | Port | Role |
|---|---|---|
| **Flask** | `:5000` | Upload, orchestration, REST API, background pipeline execution |
| **Streamlit** | `:8501` | Read-only ML dashboard rendered from `outputs/<session_id>/` |

<br/>

## 🚀 Features

<table>
<tr>
<td>

- 🗂️ Drag-and-drop CSV upload with real validation
- 🔍 Automatic dataset profiling & quality checks
- 📊 Bounded, automatic EDA (never hundreds of useless plots)
- 🧪 Leakage-safe `sklearn` `ColumnTransformer` pipelines
- 🎯 Rule-based classification / regression detection

</td>
<td>

- 🤖 Multiple candidate models, chosen by dataset-size heuristics
- 🛡️ Per-model failure isolation — one bad model never kills the run
- 🏆 Ranked comparison (F1 / R², not raw accuracy)
- 💬 AI-generated explanation via Groq, with deterministic fallback
- 🔮 Live prediction form generated from the dataset's own schema

</td>
</tr>
</table>

<br/>

## 🧰 Tech Stack

<div align="center">
<img src="https://skillicons.dev/icons?i=python,flask,docker,sklearn,vscode,git" />
</div>

| Layer | Technology |
|---|---|
| Backend | Python, Flask, REST API |
| Frontend | HTML, CSS, vanilla JS, Jinja2 |
| AI Agent | Agno + Groq API (user-supplied key) |
| Data Science | pandas, NumPy, scikit-learn |
| Visualization | matplotlib, seaborn, Streamlit charts |
| Dashboard | Streamlit |
| Persistence | joblib (models/preprocessors), JSON (profiles/metrics/reports) |
| Testing | pytest, pytest-flask |
| Deployment | Docker, docker-compose |

<br/>

## 📁 Folder Structure

```
ai-data-scientist/
├── backend/
│   ├── app.py                 # Flask application factory
│   ├── config.py              # Env-driven configuration
│   ├── routes/                # upload.py, analysis.py, prediction.py, main.py
│   ├── agents/                # data_scientist_agent.py, prompts.py
│   ├── tools/                 # profiling.py, eda.py, preprocessing.py, training.py, evaluation.py
│   ├── services/               # analysis_service.py, model_service.py, session_service.py
│   └── utils/                  # security.py
├── frontend/
│   ├── templates/               # index.html, base.html
│   └── static/{css,js}/
├── streamlit_app/
│   └── app.py                   # ML dashboard (10 tabs)
├── docs/screenshots/            # README screenshots (this file's images)
├── uploads/, outputs/           # per-session data (gitignored, kept via .gitkeep)
├── tests/                       # pytest suite + sample_data/
├── .env.example
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

<br/>

## ⚡ Quick Start (uv)

> Requires **Python 3.11+**. `uv` is the recommended, fastest environment manager.

```bash
git clone <your-repo-url> ai-data-scientist
cd ai-data-scientist

# 1. venv
uv venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. install
uv pip install -r requirements.txt

# 3. env file
cp .env.example .env
```

Run both services (two terminals, both from project root):

<table>
<tr><th>macOS / Linux</th><th>Windows (PowerShell)</th></tr>
<tr>
<td>

```bash
# terminal 1 — Flask
PYTHONPATH=. python -m backend.app

# terminal 2 — Streamlit
streamlit run streamlit_app/app.py \
  --server.port 8501
```

</td>
<td>

```powershell
# terminal 1 — Flask
$env:PYTHONPATH="."
python -m backend.app

# terminal 2 — Streamlit
streamlit run streamlit_app/app.py `
  --server.port 8501
```

</td>
</tr>
</table>

Open **http://localhost:5000** → upload a CSV → paste your Groq key → pick a target column → **Start AI Analysis**. The dashboard opens automatically at **http://localhost:8501** once complete.

<br/>

## 🔑 Environment Variables

See [`.env.example`](.env.example) for the full list.

| Variable | Purpose |
|---|---|
| `FLASK_ENV` | `development` / `production` / `testing` |
| `FLASK_HOST`, `FLASK_PORT` | Flask bind address/port |
| `STREAMLIT_PORT`, `STREAMLIT_URL` | Used to build the dashboard link |
| `MAX_UPLOAD_MB` | Upload size limit (default `50`) |
| `UPLOAD_DIR`, `OUTPUT_DIR` | Where session data is stored |
| `CORS_ENABLED`, `CORS_ORIGINS` | Optional CORS if frontend is hosted separately |
| `GROQ_MODEL` | Groq model id used by the agent |

> ⚠️ **Never** put a real Groq API key in `.env` or `.env.example`. The key is entered by the user in the browser per-session and is never persisted, logged, or hardcoded — see [Security](#-security).

<br/>

## 🐳 Docker Deployment

```bash
docker compose up --build -d
```

Starts two containers — `flask` (`:5000`) and `streamlit` (`:8501`) — sharing named volumes for `uploads/` and `outputs/`. A commented-out `redis` / `worker` block is included for the future Celery/RQ upgrade path.

<br/>

## 🌐 Sharing a Live Demo Link

There are two supported paths, depending on whether you want a quick shareable link or a real production deployment.

### Option A — One-click PaaS demo (Railway / Render), ~10 minutes

`docker-compose.yml`'s two-service split needs a filesystem shared *between* services, which most free PaaS tiers don't support cleanly. `run_single_service.py` solves this by running **both** Flask and Streamlit inside a single process/container — Streamlit as a background subprocess, Flask in the foreground on a production WSGI server (`waitress`). Same filesystem, zero shared-volume config needed. This has been tested end-to-end (upload → analyze → dashboard link) and works.

**Railway:**
1. Push the repo to GitHub.
2. [railway.app](https://railway.app) → New Project → Deploy from GitHub repo. `railway.json` in the repo root sets the start command automatically (`python run_single_service.py`).
3. In the service's **Settings → Networking**, generate a public domain for the default port (this is your Flask URL), *then* add a **second** public domain mapped to port `8501` (this is your Streamlit dashboard URL) — Railway supports multiple public domains per service, one per internal port.
4. Set `STREAMLIT_URL` to the second domain's URL so the "open dashboard" link in the Flask UI points somewhere reachable.
5. Done — share the first (Flask) URL.

**Render:**
1. Push to GitHub, then New → Blueprint, pointing at `render.yaml` in the repo root (auto-configures build/start commands and a persistent disk for `outputs/`).
2. Render's free tier exposes only one public port per service, so the in-app "Dashboard" link (port 8501) **won't** be separately reachable unless you upgrade to expose an extra port — fine for judging the Flask flow end-to-end, but mention this if you want the Streamlit tabs visible too. Railway is the better free option if you want both URLs public.

### Option B — VPS + Docker Compose, most reliable

Best if you want both services properly public, independently restartable, and closer to how you'd actually run this in production.

```bash
# on the VPS (DigitalOcean / Hetzner / Lightsail, etc.)
git clone <your-repo-url> ai-data-scientist
cd ai-data-scientist
cp .env.example .env
nano .env   # set SECRET_KEY, FLASK_ENV=production, STREAMLIT_URL, etc.

docker compose up --build -d
```

Put **nginx** or **Caddy** in front for HTTPS + routing (Compose shares the filesystem between the two containers natively, so no proxy tricks are needed for that part — just TLS termination and routing `/` → `:5000`, a subdomain or path → `:8501`).

<br/>

## 🧪 Testing

```bash
PYTHONPATH=. python -m pytest tests/ -v
```

<div align="center">
<img src="https://img.shields.io/badge/tests-27%20passed-3ecf8e?style=for-the-badge&logo=pytest&logoColor=white"/>
</div>

Covers: CSV upload validation, dataset profiling, preprocessing (leakage-safety, problem-type detection), the full classification pipeline, the full regression pipeline, model-failure isolation, evaluation/ranking, and a full API integration flow (upload → analyze → results → report → predict). Two sample CSVs live in `tests/sample_data/`.

<br/>

## 🔒 Security

- ✅ Uploads restricted by extension, size (`MAX_UPLOAD_MB` → HTTP 413), and content sniffing via pandas parse
- ✅ Filenames sanitized (`secure_filename`); every upload is saved as `data.csv` inside its own session folder
- ✅ `session_id`s validated against a strict regex on every request — no path traversal
- ✅ No user CSV content ever reaches a shell command
- ✅ Groq API key: never logged (redacting log filter), never persisted, used in-memory only, per-session
- ✅ Internal stack traces never leak to the client outside debug mode
- ✅ CORS opt-in, off by default

<br/>

## 🧭 How It Works

<details>
<summary><b>How CSV processing works</b></summary>
<br/>

1. `POST /api/upload` validates extension, non-empty content, and parses a sample with pandas to catch corrupted/mis-encoded files early.
2. A new `session_<timestamp>_<uuid>` id is created; the file is saved as `uploads/<session_id>/data.csv`.
3. `POST /api/analyze` runs the full deterministic pipeline on a background thread, writing progress to `outputs/<session_id>/status.json` after every stage.
4. All artifacts (profile, quality report, EDA charts, preprocessing summary, metrics, comparison table, trained model, preprocessor, prediction schema, report) are written under `outputs/<session_id>/`, isolated per session.

</details>

<details>
<summary><b>How ML models are selected</b></summary>
<br/>

Model **choice** is rule-based (`backend/tools/training.py`), not "train everything blindly":
- Classification always tries Logistic Regression, Decision Tree, Random Forest.
- KNN and SVM are added only when the training set is small (≤5000 rows).
- Gradient Boosting is added only when there's enough data (≥30 rows) to avoid overfitting.
- Regression mirrors this with its own model family.

Evaluation ranks classification by **F1** and regression by **R²** — never raw accuracy alone. A model that fails to train is recorded and excluded, without aborting the run.

</details>

<details>
<summary><b>How the Groq API key is handled</b></summary>
<br/>

Entered in a password-masked field, sent only in the `POST /api/analyze` body:
- Never hardcoded or committed
- Never written to disk or a database
- Never logged (redacting log filter for `gsk_`/`api_key`-like strings)
- Used only in-memory, only for that analysis run
- Optional — omitting it still runs the full pipeline with a template-based explanation

</details>

<br/>

## ⚠️ Limitations

- Background jobs run on a simple Python thread per analysis (not a real task queue yet) — fine for single-instance deployments, not for horizontal scaling. `run_analysis(session_id, ...)` is deliberately queue-agnostic so it can drop into Celery/RQ later.
- Storage is local disk; multi-instance deployments need shared/object storage.
- High-cardinality categorical columns (free-text, IDs) are dropped rather than one-hot encoded — reported, not silent.
- Outliers are detected and reported (IQR method) but never auto-removed.
- The AI explanation step depends on the user's Groq account quota; failures fall back to a template summary rather than blocking the pipeline.

<br/>

## 🗺️ Roadmap

- [ ] Swap threading for Celery/RQ + Redis (stubbed in `docker-compose.yml`)
- [ ] Auth + rate limiting for multi-tenant deployments
- [ ] Parquet / Excel input support
- [ ] SHAP-based explainability for non-tree models
- [ ] Model download (`.joblib`) + batch prediction upload from the dashboard
- [ ] Optional, time-boxed hyperparameter tuning (`RandomizedSearchCV`)

<br/>

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:3ecf8e,100:4f8cff&height=120&section=footer"/>

<sub>Deterministic ML. AI-explained. Built with ❤️ in Lahore, Pakistan.</sub>

</div>