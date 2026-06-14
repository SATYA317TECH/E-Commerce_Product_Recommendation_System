# Architecture — Hybrid E-Commerce Product Recommendation System

This document describes how data and requests flow through the system, what each major component does, and why each technology was chosen.

## System overview

The system is a **hybrid recommender** for Amazon Electronics (2018) reviews. Raw reviews and product metadata are ingested into **MS SQL Server**, features and models are built in **Python**, recommendations are served by **FastAPI**, explored in **Streamlit**, and operational KPIs are visualized in **Power BI**.

Design principles (see `CONTEXT.md`):

- SQL Server owns all DDL (tables, views, stored procedures); scripts run in **SSMS only**.
- Python never embeds ad-hoc SQL strings — queries load from `sql/` via `src/database/queries.py`.
- `src/database/` is the only package that talks to the database.
- `scripts/` are entry points; they call `src/`, never the reverse.

---

## Data flow diagram

```mermaid
flowchart TB
    subgraph sources["Data sources"]
        R["Electronics_5.json.gz<br/>(reviews)"]
        M["meta_Electronics.json.gz<br/>(metadata)"]
    end

    subgraph prep["Python — data prep"]
        P1["scripts/01_prepare_csv.py"]
        CSV["data/csv_temp/<br/>interactions.csv | items.csv"]
    end

    subgraph db["MS SQL Server — HybridRecSys"]
        T["Tables:<br/>Items, Interactions,<br/>RecommendationLog, ModelMetrics"]
        V["Views:<br/>vw_user_item,<br/>vw_product_catalog,<br/>vw_user_interactions"]
        SP["Procedures:<br/>sp_get_user_history,<br/>sp_log_recommendation,<br/>sp_log_model_metric"]
    end

    subgraph ml["Python — ML pipeline"]
        F["03_clean_and_features.py<br/>TF-IDF, embeddings, behavior"]
        TR["04–06 train scripts<br/>ALS, NCF, FAISS, HybridFusion"]
        ART["artifacts/<br/>models, faiss_index, metrics"]
    end

    subgraph serve["Serving layer"]
        API["FastAPI<br/>GET /recommend"]
        UI["Streamlit UI"]
        PBI["Power BI"]
    end

    R --> P1
    M --> P1
    P1 --> CSV
    CSV -->|"BULK INSERT (SSMS)"| T
    T --> V
    V --> SP
    T --> F
    F --> TR
    TR --> ART
    ART --> API
    V --> API
    SP --> API
    API -->|"sp_log_recommendation"| T
    API --> UI
    T --> PBI
    V --> PBI
```

### Request path (live recommendation)

1. User enters `user_id` in Streamlit → UI calls **FastAPI** `GET /recommend?user_id=...&top_k=...`.
2. API loads **HybridFusion** from `artifacts/models/` (startup warmup).
3. API loads user history via **`sp_get_user_history`** (backed by `vw_user_item`).
4. Hybrid model blends **ALS/NCF** collaborative scores with **FAISS** content similarity.
5. Optional **LLM** re-rank and explanations (OpenAI) when enabled in config.
6. Each served item is logged with **`sp_log_recommendation`** → `RecommendationLog`.
7. Product metadata for cards comes from **`vw_product_catalog`** (or CSV fallback).

---

## Component descriptions

| Component | Location | Responsibility |
|-----------|----------|----------------|
| **Config** | `config/config.yaml`, `.env` | Hyperparameters, paths, secrets; loaded only via `src/config/settings.py`. |
| **Data prep** | `src/data/`, `scripts/01_prepare_csv.py` | Parse JSON.gz → pipe-delimited CSVs for SQL Server bulk load. |
| **Database layer** | `src/database/` | SQLAlchemy engine, procedure calls, query file loading. |
| **Features** | `src/features/` | Implicit feedback, TF-IDF, sentence embeddings, user behavior. |
| **Collaborative models** | `src/models/collaborative/` | ALS (`implicit`), NCF (PyTorch). |
| **Content models** | `src/models/content/` | FAISS index over product embeddings. |
| **Hybrid fusion** | `src/models/hybrid/` | Weighted blend, cascade, stacking; optional LLM re-rank. |
| **Evaluation** | `src/evaluation/`, `scripts/07_evaluate.py` | Time-based split, NDCG/Precision/Recall/MAP. |
| **API** | `src/api/` | FastAPI app, CORS, model warmup, recommendation router. |
| **UI** | `ui/` | Multi-page Streamlit app (recommendations, search, metrics). |
| **Monitoring** | `src/monitoring/` | Evidently drift, performance tracker, retrain triggers. |
| **SQL assets** | `sql/` | Schema, indexes, bulk ingest, views, procedures, Power BI queries. |
| **Artifacts** | `artifacts/` | Trained models, FAISS index, figures, metric exports. |
| **Docker** | `docker/` | API container (ODBC 17); compose stacks API + UI; DB on host. |

---

## Technology choices and rationale

| Technology | Role | Why this choice |
|------------|------|-----------------|
| **MS SQL Server** | System of record | Enterprise-grade relational store; SSMS for schema/views/procedures; `BULK INSERT` for fast CSV load; strong fit for Power BI and T-SQL analytics. |
| **Python 3.11** | ML & serving | Mature ecosystem for recommendation (implicit, PyTorch, FAISS, scikit-learn); single language for pipeline and API. |
| **ALS (`implicit`)** | Collaborative filtering | Scales well on sparse user–item matrices; fast training on CPU; industry-standard matrix factorization baseline. |
| **NCF (PyTorch)** | Deep collaborative | Captures non-linear user–item interactions; complements ALS in hybrid fusion. |
| **TF-IDF + Sentence Transformers** | Content features | TF-IDF for lexical similarity; `all-MiniLM-L6-v2` for dense semantic embeddings without GPU requirement at inference. |
| **FAISS** | Similarity search | Sub-millisecond approximate nearest-neighbor retrieval over large catalogs. |
| **Hybrid fusion** | Rank combination | Weighted blend / cascade / stacking balance recall (CF) and cold-start coverage (CBF). |
| **FastAPI + uvicorn** | REST API | Async-ready, automatic OpenAPI docs, Pydantic validation, low-latency serving. |
| **Streamlit** | Demo UI | Rapid multi-page apps for stakeholders without a separate front-end build. |
| **MLflow** | Experiment tracking | Reproducible runs, parameter/metric logging across training scripts. |
| **Evidently** | Drift monitoring | Statistical reports on feature/target drift for retrain triggers. |
| **Optuna** | Hyperparameter tuning | Efficient search for NCF and fusion weights. |
| **OpenAI API** | LLM layer | Optional re-ranking and natural-language explanations for recommendations. |
| **Power BI** | BI dashboards | Native SQL Server connector; queries in `sql/queries/powerbi_queries.sql`. |
| **Docker** | Deployment | Reproducible API runtime with ODBC 17; persistent `artifacts/` volume; SQL Server stays on host. |

---

## Deployment topology (Docker)

```
┌─────────────────────────────────────────────────────────────┐
│  Host machine (Windows)                                      │
│  ┌──────────────────┐     host.docker.internal:1433         │
│  │  SQL Server      │◄────────────────────────────────────┐ │
│  │  HybridRecSys    │                                      │ │
│  └──────────────────┘                                      │ │
│                                                             │ │
│  ┌─────────────────────────────────────────────────────┐   │ │
│  │  Docker network                                      │   │ │
│  │  ┌─────────────┐      ┌─────────────┐               │   │ │
│  │  │ api :8000   │◄─────│ ui  :8501   │               │   │ │
│  │  └──────┬──────┘      └─────────────┘               │   │ │
│  │         │ volume: ./artifacts                       │   │ │
│  └─────────┼───────────────────────────────────────────┘   │ │
│            └──────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

SQL Server is **not** containerised — it runs on the host so existing SSMS workflows, Windows authentication options, and `BULK INSERT` file paths remain unchanged.

---

## Related documentation

- [Running the system](running.md) — setup, SSMS order, scripts, API/UI/Docker/Power BI
- [Data dictionary](data_dictionary.md) — tables, views, columns
- [Results](results.md) — model comparison and evaluation outputs
