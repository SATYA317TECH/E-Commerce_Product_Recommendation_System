# Evaluation Results — Hybrid E-Commerce Product Recommendation System

This document captures offline evaluation outcomes after running `scripts/07_evaluate.py` and related training scripts. Replace placeholders with your actual run outputs.

**Artifacts location:** `artifacts/metrics/`  
**Figures:** `artifacts/figures/`

---

## Model comparison table

<!-- Replace this table with values from artifacts/metrics/comparison_table.csv after evaluation -->

| Model | Strategy | NDCG@5 | NDCG@10 | NDCG@20 | Precision@10 | Recall@10 | MAP@10 | Notes |
|-------|----------|--------|---------|---------|--------------|-----------|--------|-------|
| ALS | — | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Collaborative baseline |
| NCF | — | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Deep collaborative |
| Content (FAISS) | — | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | TF-IDF + embeddings |
| Hybrid | weighted_blend | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Default production strategy |
| Hybrid | cascade | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | CF candidates → CBF rerank |
| Hybrid | stacking | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Meta-learner fusion |

**How to populate:** After `python scripts/07_evaluate.py`, copy metrics from `artifacts/metrics/comparison_table.csv` or `artifacts/metrics/metrics.json`.

---

## Metric screenshots

<!-- Add PNG exports from artifacts/figures/ or MLflow UI -->

### Offline metrics by model

_Placeholder: insert bar/line chart comparing NDCG@K across models._

![NDCG comparison — placeholder](artifacts/figures/ndcg_comparison.png)

### Precision–Recall curves

_Placeholder: insert PR curve figure from evaluation run._

![Precision-Recall — placeholder](artifacts/figures/pr_curve.png)

### Training loss (NCF)

_Placeholder: insert NCF training loss curve from MLflow or `artifacts/figures/`._

![NCF training loss — placeholder](artifacts/figures/ncf_loss.png)

### MLflow experiment dashboard

_Placeholder: screenshot of MLflow runs showing hyperparameters and metrics._

![MLflow runs — placeholder](artifacts/figures/mlflow_runs.png)

---

## Conclusions

<!-- Write 3–5 bullet points after completing evaluation -->

### Summary

- _TBD — Which model achieved the best NDCG@10?_
- _TBD — Did hybrid fusion outperform individual CF and CBF models?_
- _TBD — Trade-off between coverage and precision for cold-start items._

### Production recommendation

- _TBD — Selected default strategy (`weighted_blend` / `cascade` / `stacking`) and rationale._
- _TBD — Latency and artifact size considerations for API deployment._

### Monitoring and next steps

- _TBD — Evidently drift thresholds and retrain triggers observed._
- _TBD — Planned A/B simulation results from `src/evaluation/simulation.py`._

---

## Related files

| File | Description |
|------|-------------|
| `artifacts/metrics/metrics.json` | Full metric payload |
| `artifacts/metrics/comparison_table.csv` | Tabular model comparison |
| `artifacts/metrics/drift_report.json` | Evidently drift report |
| `dbo.ModelMetrics` | Metrics persisted to SQL for Power BI |
