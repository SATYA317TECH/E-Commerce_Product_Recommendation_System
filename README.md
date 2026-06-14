# Hybrid E-Commerce Product Recommendation System

A production-style hybrid recommender built on real Amazon Electronics data (6.7 M reviews, 786 K products). Combines collaborative filtering (ALS + NCF), content-based retrieval (TF-IDF + Sentence Transformers + FAISS), and a learned fusion layer (LightGBM stacking + RRF). Data lives in **MS SQL Server**; serving uses **FastAPI**; experiments are tracked with **MLflow**; drift detection uses **Evidently**; business analytics use **Power BI**.

---

## Project Highlights

- Amazon Electronics Dataset (6.7M interactions, 786K products)
- ALS Collaborative Filtering
- Neural Collaborative Filtering (NCF)
- Content-Based Filtering using TF-IDF and Sentence Transformers
- FAISS Similarity Search
- Hybrid Recommendation Engine
- SQL Server Data Warehouse
- FastAPI Recommendation API
- Power BI Analytics Dashboard (2 Pages)
- Automated Testing Suite

---

## Dashboard Preview

### Executive Overview

![Executive Dashboard](dashboard/Executive_Overview.png)

### Recommendation Analytics

![Recommendation Dashboard](dashboard/Recommendation_Analytics.png)

---

## Tech stack

| Layer | Technology |
|---|---|
| Database | MS SQL Server — schema, views, procedures in SSMS |
| Language | Python 3.11 |
| Collaborative | ALS (`implicit`), NCF (PyTorch) |
| Content | TF-IDF (`scikit-learn`), Sentence Transformers, FAISS |
| Hybrid fusion | LightGBM stacking, weighted blend, RRF, cascade |
| API | FastAPI + uvicorn |
| Tracking | MLflow |
| Monitoring | Evidently (drift detection) |
| Tuning | Optuna |
| Analytics | Power BI (connected to SQL Server) |

---

## Dataset

Amazon Reviews 2018 — Electronics (5-core, pre-filtered):

| File | Path | Size | Rows |
|---|---|---|---|
| Reviews (interactions) | `data/raw/Electronics_5.json.gz` | ~1.16 GB | 6,739,590 |
| Metadata (products) | `data/raw/meta_Electronics.json.gz` | ~1.12 GB | 786,868 |

Both files join on `asin` → `item_id`. The 5-core filter is **already applied** in the reviews file — do not re-apply in Python.

Download from: [https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)

---

## Architecture

```
Raw .json.gz files
        │
        ▼
scripts/01_prepare_csv.py          # JSON.gz → pipe-delimited CSVs
        │
        ▼
SSMS: schema.sql → indexes.sql → ingest_via_bulk.sql → views/*.sql → procedures/*.sql
        │
        ▼
scripts/03_clean_and_features.py   # implicit matrix, TF-IDF, embeddings, RFM
        │
        ├──► scripts/04_train_collaborative.py   # ALS + NCF
        ├──► scripts/05_train_content.py         # FAISS index
        └──► scripts/06_train_hybrid.py          # LightGBM stacking
                │
                ▼
        scripts/07_evaluate.py    # temporal split evaluation → artifacts/metrics/
                │
                └──► scripts/run_api.py           # FastAPI → localhost:8000
```

**Architecture rules:**

1. **SQL Server** owns all DDL/DML — schema, views, and procedures run in SSMS only.
2. Python **never** embeds raw SQL strings — use `src/database/queries.py` to load `.sql` files.
3. `src/database/` is the **only** package that talks to SQL Server.
4. `src/` is the library; `scripts/` are entry points — scripts call `src/`, never the reverse.
5. Metrics are defined **only** in `src/models/utils/metrics.py`.
6. Paths are defined **only** in `src/utils/paths.py`.
7. Settings are loaded **only** via `src/config/settings.py`.
8. `interactions.csv` must **not** include `interaction_id` — SQL Server `IDENTITY` generates it.

---

## Project structure

```
hybrid-recsys/
│
├── .env                               # Secrets — never commit
├── .gitignore
├── requirements.txt
├── README.md
│
├── config/
│   ├── config.yaml                    # All hyperparameters and paths
│   └── logging.yaml                   # Console + file log handlers
│
├── data/
│   ├── raw/                           # Electronics_5.json.gz, meta_Electronics.json.gz
│   ├── csv_temp/                      # Pipe-delimited CSVs for BULK INSERT
│   ├── processed/                     # Parquet exports, training reference for Evidently
│   └── features/                      # Sparse matrix, embeddings, encoders, user profiles
│
├── sql/                               # All database work — run in SSMS
│   ├── schema.sql                     # CREATE TABLE: Items, Interactions, RecommendationLog, ModelMetrics
│   ├── indexes.sql                    # Performance indexes
│   ├── ingest_via_bulk.sql            # BULK INSERT from csv_temp/
│   ├── views/
│   │   ├── vw_user_item.sql           # Implicit scores, user-item aggregates
│   │   ├── vw_product_catalog.sql     # Content-ready catalog with popularity_score
│   │   └── vw_user_interactions.sql   # Per-user RFM summaries
│   ├── procedures/
│   │   ├── sp_get_user_history.sql    # Called by FastAPI at inference
│   │   └── sp_log_recommendation.sql  # Logs served recommendations
│   └── queries/
│       └── sample_queries.sql         # Manual SSMS debugging
│
├── src/                               # All reusable library code
│   ├── config/settings.py             # Loads config.yaml + .env
│   ├── database/
│   │   ├── connection.py              # SQLAlchemy engine (pyodbc)
│   │   └── queries.py                 # Loads .sql files, calls views and procedures
│   ├── data/
│   │   ├── prepare_bulk_csv.py        # JSON.gz → pipe CSVs (no DB contact)
│   │   ├── extraction.py              # SQL views → pandas DataFrames
│   │   └── validation.py             # Data quality checks
│   ├── features/
│   │   ├── implicit_feedback.py       # Weighted confidence matrix + encoders
│   │   ├── content/tfidf.py           # TF-IDF vectorizer
│   │   ├── content/embeddings.py      # Sentence-Transformer embeddings
│   │   └── user/behavior.py           # RFM + category affinity
│   ├── models/
│   │   ├── utils/metrics.py           # NDCG@K, Precision@K, Recall@K, MAP@K
│   │   ├── utils/save_load.py         # Artifact persistence
│   │   ├── collaborative/als.py       # ALS via implicit library
│   │   ├── collaborative/ncf.py       # Neural CF via PyTorch
│   │   ├── content/similarity.py      # FAISS index + nearest-neighbour
│   │   ├── hybrid/fusion.py           # Weighted, cascade, stacking, RRF
│   │   └── hybrid/llm_rerank.py       # OpenAI re-ranking + explanations
│   ├── evaluation/
│   │   ├── split.py                   # Time-based train/test split
│   │   ├── offline.py                 # Evaluation loop (imports from metrics.py only)
│   │   └── simulation.py              # Pseudo A/B test
│   ├── api/
│   │   ├── main.py                    # FastAPI app
│   │   ├── dependencies.py            # Model loader, DB session
│   │   └── routers/recommend.py       # GET /recommend, /health, /explain
│   ├── monitoring/
│   │   ├── logger.py                  # get_logger() — structured JSON logging
│   │   ├── drift.py                   # Evidently drift detection
│   │   ├── performance_tracker.py     # Reads RecommendationLog, writes ModelMetrics
│   │   └── retrain_trigger.py         # Auto-retraining on drift threshold
│   └── utils/
│       ├── paths.py                   # All project paths via pathlib
│       ├── helpers.py                 # set_seed, timer, date utilities
│       └── logging_config.py          # Applies logging.yaml at startup
│
├── scripts/                           # Numbered entry points — run directly
│   ├── 01_prepare_csv.py              # JSON.gz → data/csv_temp/
│   ├── 02_eda.py                      # EDA plots → artifacts/figures/
│   ├── 03_clean_and_features.py       # All feature engineering → data/features/
│   ├── 04_train_collaborative.py      # ALS + NCF → artifacts/models/
│   ├── 05_train_content.py            # FAISS index → artifacts/faiss_index/
│   ├── 06_train_hybrid.py             # Hybrid fusion → artifacts/models/
│   ├── 07_evaluate.py                 # Offline evaluation → artifacts/metrics/
│   ├── 08_generate_explanations.py    # LLM explanations
│   ├── run_training_pipeline.py       # Chains 03 → 04 → 05 → 06
│   ├── run_api.py                     # Starts FastAPI on localhost:8000
│   ├── export_model_artifacts.py      # Packages models for deployment
│   ├── generate_training_reference.py # Exports data/processed/training_interactions.parquet
│   └── export_recommendations_for_powerbi.py  # Exports Power BI datasets
│
├── artifacts/                         # All generated outputs — git-ignored
│   ├── models/                        # als_model.pkl, ncf_model.pt, hybrid_stacking_model.pkl
│   ├── faiss_index/                   # product_index.bin
│   ├── embeddings/                    # product_embeddings.npy
│   ├── metrics/                       # metrics.json, comparison_table.csv
│   └── figures/                       # EDA and evaluation plots
│
├── dashboards/
│   └── Recommendation_System_Dashboard.pbix           # Power BI dashboard (2 pages)
│
├── tests/
│   ├── test_data_validation.py
│   ├── test_features.py
│   ├── test_models/
│   │   ├── test_collaborative.py
│   │   ├── test_content.py
│   │   └── test_hybrid.py
│   ├── test_api.py
│   └── test_metrics.py
│
├── docs/
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── results.md
│   └── running.md
│
└── logs/
    └── app.log
```

---

## Quick start

### 1. Clone and set up environment

```powershell
cd "C:\Users\E-Commerce_Product_Recommendation_System"
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure credentials

Create `.env` in the project root:

```env
DB_SERVER=localhost
DB_NAME=HybridRecSys
DB_USER=sa
DB_PASSWORD=your_password_here
OPENAI_API_KEY=your_openai_key_here
MLFLOW_TRACKING_URI=file:./mlruns
```

### 3. Place raw data

Download both files and put them in `data/raw/`:

```
data/raw/
├── Electronics_5.json.gz
└── meta_Electronics.json.gz
```

### 4. Database setup (run in SSMS in this exact order)

```sql
-- 1. Create tables
sql/schema.sql

-- 2. Add indexes
sql/indexes.sql
```

Then in your terminal:

```powershell
# 3. Generate pipe-delimited CSVs
python scripts/01_prepare_csv.py
```

Back in SSMS:

```sql
-- 4. Load data (update file path inside the script first)
sql/ingest_via_bulk.sql

-- 5. Create views
sql/views/vw_user_item.sql
sql/views/vw_product_catalog.sql
sql/views/vw_user_interactions.sql

-- 6. Create stored procedures
sql/procedures/sp_get_user_history.sql
sql/procedures/sp_log_recommendation.sql
```

### 5. Feature engineering and training

```powershell
# Feature engineering (creates sparse matrix, embeddings, user profiles)
python scripts/03_clean_and_features.py

# Full training pipeline (ALS + NCF + FAISS + Hybrid stacking)
python scripts/run_training_pipeline.py

# Or step by step:
python scripts/04_train_collaborative.py
python scripts/05_train_content.py
python scripts/06_train_hybrid.py
```

### 6. Evaluation

```powershell
python scripts/07_evaluate.py
```

Results saved to `artifacts/metrics/metrics.json` and `artifacts/metrics/comparison_table.csv`.

### 7. Start the API

```powershell
python scripts/run_api.py
# API running at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

### 8. Power BI dashboard

```powershell
# Generate Power BI export datasets
python scripts/generate_training_reference.py
python scripts/export_recommendations_for_powerbi.py
```

Open `dashboards/Recommendation_System_Dashboard.pbix` in Power BI Desktop. Connect to your SQL Server instance when prompted.

---

## API endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/recommend` | GET | `?user_id=X&top_k=10` — returns ranked product list |
| `/health` | GET | API status and model load state |
| `/explain` | GET | `?user_id=X&item_id=Y` — LLM explanation for a recommendation |

Example request:

```bash
curl "http://localhost:8000/recommend?user_id=A07936821FOVJO6NP4Q8&top_k=10"
```

### Cold Start Handling

The recommendation API supports cold-start users.

If a user is not present in the collaborative filtering model or has no interaction history, the system automatically falls back to popularity-based recommendations derived from catalog statistics.

---

## Scripts reference

| Script | Purpose | Output |
|---|---|---|
| `01_prepare_csv.py` | JSON.gz → pipe-delimited CSVs | `data/csv_temp/` |
| `02_eda.py` | Exploratory analysis | `artifacts/figures/` |
| `03_clean_and_features.py` | All feature engineering | `data/features/` |
| `04_train_collaborative.py` | ALS + NCF training | `artifacts/models/` |
| `05_train_content.py` | FAISS index build | `artifacts/faiss_index/` |
| `06_train_hybrid.py` | Fusion meta-learner | `artifacts/models/` |
| `07_evaluate.py` | Offline metrics + A/B simulation | `artifacts/metrics/` |
| `08_generate_explanations.py` | LLM explanations sample | `artifacts/metrics/` |
| `run_training_pipeline.py` | Chains 03 → 04 → 05 → 06 | — |
| `run_api.py` | Starts FastAPI | `localhost:8000` |
| `export_model_artifacts.py` | Packages models for deployment | `artifacts/deployment/` |
| `generate_training_reference.py` | Evidently baseline data | `data/processed/` |
| `export_recommendations_for_powerbi.py` | Power BI datasets | `data/processed/` |

---

## Configuration

| File | Controls |
|---|---|
| `.env` | `DB_*`, `OPENAI_API_KEY`, `MLFLOW_TRACKING_URI` |
| `config/config.yaml` | Database, paths, model hyperparameters, API settings, monitoring thresholds, LLM config |
| `config/logging.yaml` | Log levels, console and file handlers |

Environment variable placeholders in `config.yaml` (`${DB_SERVER}` etc.) are resolved by `src/config/settings.py` at runtime.

---

## Testing

```powershell
pytest tests/ -v
```

---

## Key design decisions

**Why MS SQL Server instead of a flat file or SQLite?**
Real recommendation systems run against relational databases. SQL Server views (`vw_user_item`, `vw_product_catalog`) encapsulate all implicit score computation in SQL, keeping Python code clean and making the data pipeline auditable.

**Why temporal split instead of random split for evaluation?**
Random splitting leaks future interactions into training data. The temporal split (90-day test window) simulates real deployment: the model only knows what users did before a cutoff date and must predict what they do after.

**Why pipe delimiter for BULK INSERT CSVs?**
Product titles and descriptions contain commas. Pipe (`|`) eliminates quoting issues during SQL Server BULK INSERT without requiring FORMAT='CSV' which is not supported on all SQL Server versions.

---

## License

This project is for educational and portfolio use.
Amazon Review data is subject to the [Amazon Review Data license](https://nijianmo.github.io/amazon/index.html).
The codebase is released under the MIT License.