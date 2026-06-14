# scripts/export_recommendations_for_powerbi.py
# Run once: python scripts/export_recommendations_for_powerbi.py
# OUTPUT: data/processed/recommendations_export.csv
#         data/processed/similarity_scores_export.csv

import sys
from pathlib import Path
import pandas as pd
import joblib
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.models.hybrid.fusion import HybridFusion
from src.data.extraction import get_product_catalog_df
from src.utils.paths import ProjectPaths

paths = ProjectPaths()
catalog = get_product_catalog_df(limit=50_000)
item_lookup = catalog.set_index("item_id")[["title","brand","main_category","price","avg_rating"]].to_dict("index")

# ── Export 1: Sample recommendations for 500 users ───────────────
user_encoder = joblib.load(paths.data_features / "user_encoder.pkl")
sample_users = list(user_encoder.classes_[:500])

fusion = HybridFusion().load_models()
rows = []
for user_id in sample_users:
    recs = fusion.recommend(user_id, top_k=10)
    for rank, item_id in enumerate(recs, 1):
        meta = item_lookup.get(item_id, {})
        rows.append({
            "user_id": user_id,
            "item_id": item_id,
            "rank": rank,
            "title": meta.get("title", ""),
            "brand": meta.get("brand", ""),
            "category": meta.get("main_category", ""),
            "price": meta.get("price", None),
        })

rec_df = pd.DataFrame(rows)
rec_df.to_csv(paths.data_processed / "recommendations_export.csv", index=False)
print(f"Saved {len(rec_df)} recommendation rows")

# ── Export 2: Similarity scores for 200 seed items ───────────────
from src.models.content.similarity import ContentModel
content_model = ContentModel().load_artifacts()

sim_rows = []
seed_items = catalog["item_id"].head(200).tolist()
for seed_id in seed_items:
    try:
        similar = content_model.recommend_with_scores(seed_id, top_k=5)
        seed_meta = item_lookup.get(seed_id, {})
        for s in similar:
            sim_meta = item_lookup.get(s.item_id, {})
            sim_rows.append({
                "seed_item_id": seed_id,
                "seed_title": seed_meta.get("title",""),
                "seed_category": seed_meta.get("main_category",""),
                "similar_item_id": s.item_id,
                "similar_title": sim_meta.get("title",""),
                "similar_category": sim_meta.get("main_category",""),
                "similarity_score": round(s.score, 4),
            })
    except Exception:
        continue

sim_df = pd.DataFrame(sim_rows)
sim_df.to_csv(paths.data_processed / "similarity_scores_export.csv", index=False)
print(f"Saved {len(sim_df)} similarity rows")
print("Done. Import both CSVs into Power BI.")