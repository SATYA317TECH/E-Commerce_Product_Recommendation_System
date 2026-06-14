# Running the System — Step-by-Step Guide

Complete guide to set up, load data, train models, serve recommendations, and connect Power BI.

**Project root (Windows example):**

```
C:\Users\satya\Projects\Data Science Projects\E-Commerce_Product_Recommendation_System
```

---

## Table of contents

1. [Environment setup](#1-environment-setup)
2. [SQL Server setup and SSMS execution order](#2-sql-server-setup-and-ssms-execution-order)
3. [Python script execution order](#3-python-script-execution-order)
4. [API startup](#4-api-startup)
5. [Streamlit startup](#5-streamlit-startup)
6. [Docker deployment (optional)](#6-docker-deployment-optional)
7. [Power BI connection](#7-power-bi-connection)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Environment setup

### 1.1 Prerequisites

| Requirement | Version / notes |
|-------------|-----------------|
| Windows | 10/11 (project developed on Windows) |
| Python | 3.11 |
| SQL Server | Express or Developer; TCP enabled |
| SSMS | SQL Server Management Studio |
| ODBC Driver | **ODBC Driver 17 for SQL Server** |
| Git | Optional, for clone |
| Docker Desktop | Optional, for Section 6 |

### 1.2 Clone or open the project

```powershell
cd "C:\Users\satya\Projects\Data Science Projects\E-Commerce_Product_Recommendation_System"
```

### 1.3 Create and activate virtual environment

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 1.4 Configure environment variables

Create `.env` in the project root:

```env
DB_SERVER=localhost
DB_NAME=HybridRecSys
DB_USER=sa
DB_PASSWORD=YourStrongPasswordHere
OPENAI_API_KEY=sk-...
MLFLOW_TRACKING_URI=file:./mlruns
```

| Variable | Purpose |
|----------|---------|
| `DB_SERVER` | SQL Server host (`localhost` locally; `host.docker.internal` in Docker) |
| `DB_NAME` | Database name (`HybridRecSys`) |
| `DB_USER` / `DB_PASSWORD` | SQL authentication credentials |
| `OPENAI_API_KEY` | Optional LLM re-rank and explanations |
| `MLFLOW_TRACKING_URI` | Experiment tracking directory |

### 1.5 Download raw data

Place Amazon Review 2018 Electronics files in `data/raw/`:

| File | Path |
|------|------|
| 5-core reviews | `data/raw/Electronics_5.json.gz` |
| Metadata | `data/raw/meta_Electronics.json.gz` |

Download from the [Amazon Review Data](https://nijianmo.github.io/amazon/index.html) portal.

### 1.6 Verify ODBC driver

Open **ODBC Data Sources (64-bit)** → **Drivers** tab → confirm **ODBC Driver 17 for SQL Server** is listed.

### 1.7 Create folders (if missing)

```powershell
New-Item -ItemType Directory -Force -Path data\csv_temp, artifacts\models, artifacts\faiss_index, logs
```

---

## 2. SQL Server setup and SSMS execution order

SQL Server runs **on the host** — not inside Docker. All DDL runs in **SSMS only**.

### 2.1 Enable SQL Server authentication

1. Open SSMS → connect to `(local)` or `localhost`.
2. Server Properties → Security → **SQL Server and Windows Authentication mode**.
3. Restart SQL Server service if prompted.
4. Ensure TCP/IP is enabled (SQL Server Configuration Manager).

### 2.2 SSMS script execution order

Execute each file in SSMS (**File → Open → execute in order**). Use **Results to Text** or Messages pane to confirm success.

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `sql/schema.sql` | Create database `HybridRecSys` and tables |
| 2 | `sql/indexes.sql` | Performance indexes |
| 3 | — | Run `python scripts/01_prepare_csv.py` (see Section 3) **before** bulk ingest |
| 4 | `sql/ingest_via_bulk.sql` | `BULK INSERT` from `data/csv_temp/` |

**Before step 4:** Edit `sql/ingest_via_bulk.sql` if your CSV path differs from:

```
C:\Users\satya\Projects\Data Science Projects\E-Commerce_Product_Recommendation_System\data\csv_temp\
```

Also update `config/config.yaml` → `database.bulk_insert_dir` to match.

| Step | Script | Purpose |
|------|--------|---------|
| 5 | `sql/views/vw_user_item.sql` | User–item implicit feedback view |
| 6 | `sql/views/vw_product_catalog.sql` | Product catalog for content models |
| 7 | `sql/views/vw_user_interactions.sql` | User behaviour summary view |
| 8 | `sql/procedures/sp_get_user_history.sql` | User history for API |
| 9 | `sql/procedures/sp_log_recommendation.sql` | Log served recommendations |
| 10 | `sql/procedures/sp_log_model_metric.sql` | Log evaluation metrics |
| 11 | `sql/queries/sample_queries.sql` | Validation queries (optional) |
| 12 | `sql/queries/powerbi_queries.sql` | Reference for Power BI (optional in SSMS) |

### 2.3 Verify data load

In SSMS:

```sql
USE HybridRecSys;
SELECT COUNT(*) AS items FROM dbo.Items;
SELECT COUNT(*) AS interactions FROM dbo.Interactions;
SELECT TOP 5 * FROM dbo.vw_product_catalog;
```

---

## 3. Python script execution order

Run all commands from the **project root** with `venv` activated.

### 3.1 Data preparation and EDA

| Order | Command | Output |
|-------|---------|--------|
| 1 | `python scripts/01_prepare_csv.py` | `data/csv_temp/interactions.csv`, `items.csv` |
| 2 | `python scripts/02_eda.py` | `artifacts/figures/` |

> **Important:** Run step 1 **before** `sql/ingest_via_bulk.sql` in SSMS.

### 3.2 Features and training

| Order | Command | Output |
|-------|---------|--------|
| 3 | `python scripts/03_clean_and_features.py` | `data/features/`, processed matrices |
| 4 | `python scripts/04_train_collaborative.py` | `artifacts/models/als_model.pkl`, `ncf_model.pt` |
| 5 | `python scripts/05_train_content.py` | `artifacts/faiss_index/` |
| 6 | `python scripts/06_train_hybrid.py` | `artifacts/models/hybrid_config.json` |

**Or run the full pipeline:**

```powershell
python scripts/run_training_pipeline.py
```

(chains scripts 03 → 06)

### 3.3 Evaluation and export

| Order | Command | Output |
|-------|---------|--------|
| 7 | `python scripts/07_evaluate.py` | `artifacts/metrics/metrics.json`, comparison CSV |
| 8 | `python scripts/08_generate_explanations.py` | LLM explanations (optional; needs `OPENAI_API_KEY`) |
| 9 | `python scripts/export_model_artifacts.py` | `artifacts/deployment/` bundle |

### 3.4 Tests (optional)

```powershell
pytest tests/ -v
```

---

## 4. API startup

### 4.1 Prerequisites

- SQL Server running with populated `HybridRecSys`
- Trained artifacts in `artifacts/models/` and `artifacts/faiss_index/`
- `.env` configured

### 4.2 Start the server

```powershell
python scripts/run_api.py
```

Default binding: `http://0.0.0.0:8000`

| URL | Purpose |
|-----|---------|
| http://127.0.0.1:8000/docs | Swagger UI |
| http://127.0.0.1:8000/redoc | ReDoc |
| http://127.0.0.1:8000/recommend?user_id=AAP7PPBU72QFM&top_k=10 | Sample recommendation |

### 4.3 Alternative: uvicorn directly

```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### 4.4 Verify health

- Open `/docs` — should load without 503 errors.
- Call `GET /recommend` with a valid `user_id` from your dataset.
- Check `dbo.RecommendationLog` for new rows after requests.

---

## 5. Streamlit startup

### 5.1 Prerequisites

- API running (Section 4) **or** models loaded only via SQL/CSV fallback
- Same `.env` and database access

### 5.2 Start the UI

```powershell
streamlit run ui/streamlit_app.py
```

Browser opens at **http://localhost:8501**

### 5.3 Pages

| Page | File | Function |
|------|------|----------|
| Home | `ui/streamlit_app.py` | Overview and navigation |
| Recommendations | `ui/pages/01_recommendations.py` | Live `GET /recommend` + purchase history |
| Product search | `ui/pages/02_product_search.py` | Catalog search |
| Model metrics | `ui/pages/03_model_metrics.py` | Metrics from SQL / artifacts |

### 5.4 API URL note

Streamlit resolves the API from `config/config.yaml` → `api.host` and `api.port`. When `host` is `0.0.0.0`, the UI uses `http://127.0.0.1:8000`. Ensure the API is reachable at that address.

---

## 6. Docker deployment (optional)

Docker runs **API** and **Streamlit** only. **SQL Server stays on the host.**

### 6.1 Prerequisites

- Docker Desktop installed and running
- SQL Server on host listening on port **1433**
- Trained `artifacts/` directory
- `.env` at project root

### 6.2 Build and start

From project root:

```powershell
docker compose -f docker/docker-compose.yml up --build
```

| Service | URL |
|---------|-----|
| API | http://localhost:8000/docs |
| UI | http://localhost:8501 |

### 6.3 Configuration notes

| Setting | Value in Docker |
|---------|-----------------|
| `DB_SERVER` | `host.docker.internal` (set in compose) |
| `artifacts/` | Mounted volume — models persist across restarts |
| UI → API | Compose patches `api.host` to `api` at UI startup |

### 6.4 Stop services

```powershell
docker compose -f docker/docker-compose.yml down
```

---

## 7. Power BI connection

### 7.1 Connect to SQL Server

1. Open **Power BI Desktop**.
2. **Get data** → **SQL Server**.
3. Server: `localhost` (or your instance name, e.g. `localhost\SQLEXPRESS`).
4. Database: `HybridRecSys`.
5. Data connectivity mode: **Import** (recommended for dashboards) or **DirectQuery**.
6. Authentication: **Database** — use the same `DB_USER` / `DB_PASSWORD` as `.env`.

### 7.2 Recommended tables and views

| Object | Use case |
|--------|----------|
| `dbo.RecommendationLog` | Served recommendations over time |
| `dbo.ModelMetrics` | Offline evaluation KPIs |
| `dbo.vw_product_catalog` | Product dimension |
| `dbo.vw_user_interactions` | User segments (RFM) |
| `dbo.Interactions` | Raw behaviour for custom measures |

### 7.3 Pre-built queries

Copy query blocks from `sql/queries/powerbi_queries.sql` into **Get Data → SQL Server → Advanced options → SQL statement**.

Example dashboards described in that file:

1. Daily recommendation volume by model  
2. Category-level CTR proxy  
3. Model metric trends (NDCG, precision, recall)  
4. Top recommended products  
5. User engagement after recommendations  
6. Catalog coverage by category  

### 7.4 Refresh schedule

- **Import mode:** Schedule refresh in Power BI Service after publishing; ensure gateway can reach SQL Server.
- **DirectQuery:** Reports always reflect live SQL data (higher load on SQL Server).

### 7.5 Populate monitoring tables

- `RecommendationLog` — filled when users hit the API (`sp_log_recommendation`).
- `ModelMetrics` — filled by `scripts/07_evaluate.py` and `performance_tracker.py`.

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `pyodbc` driver not found | ODBC 17 not installed | Install [Microsoft ODBC Driver 17](https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server) |
| BULK INSERT failed | Wrong file path or permissions | Match path in `ingest_via_bulk.sql` and SQL Server file access |
| API 503 database error | SQL down or wrong `.env` | Verify SSMS connection; check `DB_*` values |
| API model load error | Missing artifacts | Run training pipeline (Section 3) |
| Streamlit cannot reach API | API not running or wrong host | Start `run_api.py`; check port 8000 |
| Docker cannot reach SQL | Host firewall | Allow port 1433; use `host.docker.internal` |
| Empty recommendations | Unknown `user_id` | Use a `user_id` present in `Interactions` |
| OpenAI errors | Missing/invalid key | Set `OPENAI_API_KEY` or disable LLM in `config.yaml` |

---

## Quick reference — full local workflow

```powershell
# 1. Environment
.\venv\Scripts\activate
# Edit .env

# 2. CSV prep (then SSMS: schema → indexes → ingest → views → procedures)
python scripts/01_prepare_csv.py

# 3. Train
python scripts/run_training_pipeline.py
python scripts/07_evaluate.py

# 4. Serve
python scripts/run_api.py
# New terminal:
streamlit run ui/streamlit_app.py

# 5. Power BI — connect to HybridRecSys, use powerbi_queries.sql
```

---

## Related documentation

- [Architecture](architecture.md)
- [Data dictionary](data_dictionary.md)
- [Results](results.md)
- [CONTEXT.md](../CONTEXT.md) — schema mappings and development rules
