# Data Dictionary — HybridRecSys Database

**Database:** `HybridRecSys`  
**Server:** `localhost` (development) / `host.docker.internal` (Docker containers)  
**Schema:** `dbo`

All objects are created by scripts under `sql/`. Python accesses them exclusively through `src/database/queries.py`.

---

## Tables

### `dbo.Items`

Product catalog derived from Amazon metadata (`meta_Electronics.json.gz`) plus review-derived `avg_rating` and `rating_count`.

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `item_id` | `NVARCHAR(128)` | NO | Primary key. Amazon ASIN. |
| `title` | `NVARCHAR(500)` | NO | Product title. |
| `brand` | `NVARCHAR(256)` | NO | Brand name. Default empty string if missing in source. |
| `main_category` | `NVARCHAR(256)` | NO | Top-level category from `main_cat` (HTML entities stripped). |
| `avg_rating` | `FLOAT` | YES | Mean review rating (1.0–5.0), computed from reviews CSV. |
| `rating_count` | `INT` | YES | Number of reviews per item, computed from reviews CSV. |
| `price` | `DECIMAL(10,2)` | YES | Parsed price in USD. |
| `image_url` | `NVARCHAR(2048)` | YES | Primary product image URL (`imageURLHighRes` or `imageURL`). |
| `features` | `NVARCHAR(1000)` | YES | Space-joined feature list (max 1000 chars). |
| `description` | `NVARCHAR(1000)` | YES | Product description (max 1000 chars). |
| `created_at` | `DATETIME2(3)` | NO | Row insert timestamp (UTC). Default `SYSUTCDATETIME()`. |

**Constraints:** `PK_Items` on `item_id`; checks on `avg_rating`, `rating_count`, `price`.

**CSV source (`items.csv`):**  
`item_id | title | brand | main_category | avg_rating | rating_count | price | image_url | features | description`

---

### `dbo.Interactions`

User–product review events from `Electronics_5.json.gz`. `interaction_id` is **not** in the CSV — SQL Server generates it via `IDENTITY`.

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `interaction_id` | `BIGINT` | NO | Surrogate primary key (`IDENTITY(1,1)`). |
| `user_id` | `NVARCHAR(64)` | NO | Amazon `reviewerID`. |
| `item_id` | `NVARCHAR(128)` | NO | Amazon ASIN. FK → `Items.item_id`. |
| `rating` | `FLOAT` | YES | Star rating 1.0–5.0 (`overall` in source). |
| `helpful_vote` | `INT` | NO | Helpful vote count (parsed from string). Default 0. |
| `verified_purchase` | `BIT` | NO | `1` if verified purchase, else `0`. |
| `event_timestamp` | `BIGINT` | NO | Unix timestamp in **seconds** (`unixReviewTime`). |
| `created_at` | `DATETIME2(3)` | NO | Row insert timestamp (UTC). Default `SYSUTCDATETIME()`. |

**Constraints:** `PK_Interactions`, `FK_Interactions_Items`, checks on rating, votes, verified flag, timestamp.

**CSV source (`interactions.csv`):**  
`user_id | item_id | rating | helpful_vote | verified_purchase | event_timestamp`

---

### `dbo.RecommendationLog`

Audit trail of recommendations served by the API (monitoring and Power BI).

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `log_id` | `BIGINT` | NO | Surrogate primary key (`IDENTITY(1,1)`). |
| `user_id` | `NVARCHAR(64)` | NO | User who received the recommendation. |
| `item_id` | `NVARCHAR(128)` | NO | Recommended product ASIN. FK → `Items.item_id`. |
| `score` | `FLOAT` | NO | Fusion/ranking score (≥ 0). |
| `model_used` | `NVARCHAR(128)` | NO | Model identifier (e.g. `hybrid_weighted_blend`, `als`, `ncf`). |
| `served_at` | `DATETIME2(3)` | NO | UTC timestamp when the recommendation was logged. Default `SYSUTCDATETIME()`. |

**Constraints:** `PK_RecommendationLog`, `FK_RecommendationLog_Items`, `CK_RecommendationLog_Score`.

**Written by:** `sp_log_recommendation` (called from FastAPI after ranking).

---

### `dbo.ModelMetrics`

Offline evaluation and monitoring KPIs persisted for dashboards.

| Column | Type | Nullable | Description |
|--------|------|----------|-------------|
| `metric_id` | `BIGINT` | NO | Surrogate primary key (`IDENTITY(1,1)`). |
| `model_name` | `NVARCHAR(128)` | NO | Model identifier (e.g. `als`, `ncf`, `hybrid_weighted_blend`). |
| `metric_name` | `NVARCHAR(64)` | NO | Metric name (e.g. `ndcg`, `precision`, `recall`, `map`). |
| `metric_value` | `FLOAT` | NO | Metric value (≥ 0). |
| `k_value` | `INT` | YES | Rank cut-off *K* when applicable (e.g. NDCG@10). |
| `recorded_at` | `DATETIME2(3)` | NO | UTC timestamp when the metric was recorded. Default `SYSUTCDATETIME()`. |

**Constraints:** `PK_ModelMetrics`, checks on `metric_value` and `k_value`.

**Written by:** `sp_log_model_metric` (evaluation / `performance_tracker.py`).

---

## Views

### `dbo.vw_user_item`

Per `(user_id, item_id)` aggregated implicit feedback with item metadata. Used for collaborative filtering, `sp_get_user_history`, and `extraction.py`.

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | `NVARCHAR(64)` | Amazon reviewer ID. |
| `item_id` | `NVARCHAR(128)` | Product ASIN. |
| `implicit_score` | `FLOAT` | `MAX` per-row score: `1 + rating + 0.1×helpful_vote + 0.2×verified`. |
| `avg_rating` | `FLOAT` | Average star rating across interactions for this pair. |
| `interaction_count` | `INT` | Number of interaction rows aggregated. |
| `verified_count` | `INT` | Count of verified-purchase interactions. |
| `last_event_timestamp` | `BIGINT` | Latest Unix event time (seconds). |
| `first_event_timestamp` | `BIGINT` | Earliest Unix event time (seconds). |
| `title` | `NVARCHAR(500)` | From `Items`. |
| `brand` | `NVARCHAR(256)` | From `Items`. |
| `main_category` | `NVARCHAR(256)` | From `Items`. |
| `item_avg_rating` | `FLOAT` | Catalog-level average rating from `Items`. |
| `item_rating_count` | `INT` | Catalog-level review count from `Items`. |
| `price` | `DECIMAL(10,2)` | From `Items`. |
| `image_url` | `NVARCHAR(2048)` | From `Items`. |
| `features` | `NVARCHAR(1000)` | From `Items`. |
| `description` | `NVARCHAR(1000)` | From `Items`. |

**Filter:** Only items with non-null, non-empty `image_url`.

**Source script:** `sql/views/vw_user_item.sql`

---

### `dbo.vw_product_catalog`

Recommendable product catalog for content-based models (TF-IDF, FAISS) and API catalog cache.

| Column | Type | Description |
|--------|------|-------------|
| `item_id` | `NVARCHAR(128)` | Product ASIN. |
| `title` | `NVARCHAR(500)` | Product title. |
| `brand` | `NVARCHAR(256)` | Brand. |
| `main_category` | `NVARCHAR(256)` | Top category. |
| `avg_rating` | `FLOAT` | Mean review rating. |
| `rating_count` | `INT` | Review count. |
| `price` | `DECIMAL(10,2)` | Price. |
| `image_url` | `NVARCHAR(2048)` | Image URL. |
| `features` | `NVARCHAR(1000)` | Feature text. |
| `description` | `NVARCHAR(1000)` | Description text. |
| `content_text` | `NVARCHAR` (computed) | `title + brand + features + description` (space-separated). |
| `interaction_count` | `INT` | Total interactions for the item (0 if none). |
| `popularity_score` | `FLOAT` | `avg_rating + LOG(rating_count+1) + LOG(interaction_count+1)`. |

**Filter:** Non-empty `image_url` and `title`.

**Source script:** `sql/views/vw_product_catalog.sql`

---

### `dbo.vw_user_interactions`

Per-user behavioural summary (RFM-style) for feature engineering and EDA.

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | `NVARCHAR(64)` | Amazon reviewer ID. |
| `recency_days` | `INT` | Days since last interaction (from Unix `event_timestamp`). |
| `frequency` | `INT` | Total interaction count for the user. |
| `monetary_ratio` | `FLOAT` | `verified_count / frequency` (verified purchase ratio). |
| `favourite_category` | `NVARCHAR(256)` | `main_category` with the most interactions. |
| `favourite_category_count` | `INT` | Interactions in the favourite category. |
| `avg_rating` | `FLOAT` | User's average star rating. |
| `distinct_items` | `INT` | Count of distinct items interacted with. |
| `verified_count` | `INT` | Total verified-purchase interactions. |
| `last_event_timestamp` | `BIGINT` | Latest Unix event time (seconds). |
| `first_event_timestamp` | `BIGINT` | Earliest Unix event time (seconds). |

**Source script:** `sql/views/vw_user_interactions.sql`

---

## Stored procedures

### `dbo.sp_get_user_history`

Returns a user's interaction history ranked by implicit score.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `@user_id` | `NVARCHAR(128)` | — | Amazon reviewer ID (required). |
| `@top_n` | `INT` | `50` | Maximum rows to return. |

**Result set columns:** Same as `vw_user_item` (see view above).

**Source:** `sql/procedures/sp_get_user_history.sql`  
**Called by:** `src/database/queries.py` → FastAPI inference.

---

### `dbo.sp_log_recommendation`

Inserts one served recommendation into `RecommendationLog`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `@user_id` | `NVARCHAR(128)` | User who received the recommendation. |
| `@item_id` | `NVARCHAR(128)` | Recommended ASIN (must exist in `Items`). |
| `@score` | `FLOAT` | Non-negative ranking score. |
| `@model_used` | `NVARCHAR(128)` | Model/strategy identifier. |

**Returns:** `log_id`, `user_id`, `item_id`, `score`, `model_used`, `served_at`.

**Source:** `sql/procedures/sp_log_recommendation.sql`  
**Called by:** FastAPI after hybrid ranking.

---

### `dbo.sp_log_model_metric`

Persists an evaluation or monitoring metric into `ModelMetrics`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `@model_name` | `NVARCHAR(128)` | — | Model identifier. |
| `@metric_name` | `NVARCHAR(64)` | — | Metric name. |
| `@metric_value` | `FLOAT` | — | Non-negative metric value. |
| `@k_value` | `INT` | `NULL` | Optional *K* for @K metrics. |

**Returns:** `metric_id`, `model_name`, `metric_name`, `metric_value`, `k_value`, `recorded_at`.

**Source:** `sql/procedures/sp_log_model_metric.sql`  
**Called by:** `src/monitoring/performance_tracker.py`.

---

## Entity relationships

```
Items (item_id PK)
  ↑
  ├── Interactions (item_id FK)
  ├── RecommendationLog (item_id FK)
  │
  └── Referenced by views: vw_user_item, vw_product_catalog, vw_user_interactions

Interactions — no FK to users table (user_id is logical key only)
ModelMetrics — standalone audit table
```

---

## Bulk load files

| File | Delimiter | Encoding | Target table |
|------|-----------|----------|--------------|
| `data/csv_temp/items.csv` | Pipe `\|` | `utf-8-sig` | `Items` (load first) |
| `data/csv_temp/interactions.csv` | Pipe `\|` | `utf-8-sig` | `Interactions` |

**Note:** `interactions.csv` must **not** include `interaction_id`.

---

## Power BI query sources

Ad-hoc analytics queries live in `sql/queries/powerbi_queries.sql` and read from `RecommendationLog`, `ModelMetrics`, `Interactions`, and views. See [running.md](running.md#power-bi-connection).
