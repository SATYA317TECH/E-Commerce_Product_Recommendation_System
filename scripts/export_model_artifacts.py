#!/usr/bin/env python
"""
Entry point: bundle trained models and feature metadata for deployment.

Copies ALS, NCF, FAISS index, hybrid model, encoders, and feature artifacts
into ``artifacts/deployment/``.

Run from project root (after training pipeline)::

    python scripts/export_model_artifacts.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.hybrid.fusion import HybridFusion
from src.monitoring.logger import get_logger
from src.utils.helpers import timer
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)


def _copy_if_exists(src: Path, dest: Path) -> bool:
    if not src.is_file():
        logger.warning("Skipping missing artifact: %s", src)
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    logger.info("Copied %s -> %s", src.name, dest)
    return True


def export_artifacts(paths: ProjectPaths) -> dict[str, str]:
    """
    Copy model and feature files into artifacts/deployment/.

    Returns a manifest mapping logical name → relative deployment path.
    """
    deploy_root = paths.artifacts_deployment
    models_dir = deploy_root / "models"
    features_dir = deploy_root / "features"
    hybrid_dir = deploy_root / "hybrid"

    models_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)
    hybrid_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, str] = {}

    copies: list[tuple[str, Path, Path]] = [
        ("als_model.pkl", paths.als_model, models_dir / "als_model.pkl"),
        ("ncf_weights.pt", paths.ncf_model, models_dir / "ncf_weights.pt"),
        ("product_index.bin", paths.faiss_index, models_dir / "product_index.bin"),
        (
            "hybrid_model.pkl",
            paths.artifacts_models / HybridFusion.META_MODEL_FILENAME,
            models_dir / "hybrid_model.pkl",
        ),
        (
            "user_encoder.pkl",
            paths.data_features / "user_encoder.pkl",
            features_dir / "user_encoder.pkl",
        ),
        (
            "item_encoder.pkl",
            paths.data_features / "item_encoder.pkl",
            features_dir / "item_encoder.pkl",
        ),
        (
            "embedding_item_ids.pkl",
            paths.embedding_item_ids,
            features_dir / "embedding_item_ids.pkl",
        ),
        (
            "faiss_id_map.pkl",
            paths.faiss_id_map,
            features_dir / "faiss_id_map.pkl",
        ),
        (
            "tfidf_vectorizer.pkl",
            paths.tfidf_vectorizer,
            features_dir / "tfidf_vectorizer.pkl",
        ),
        (
            "product_embeddings.npy",
            paths.product_embeddings,
            features_dir / "product_embeddings.npy",
        ),
        (
            "user_item_matrix.npz",
            paths.user_item_matrix,
            features_dir / "user_item_matrix.npz",
        ),
        (
            "hybrid_config.json",
            paths.hybrid_config,
            hybrid_dir / "hybrid_config.json",
        ),
        (
            "metrics.json",
            paths.metrics_json,
            deploy_root / "metrics.json",
        ),
        (
            "comparison_table.csv",
            paths.comparison_csv,
            deploy_root / "comparison_table.csv",
        ),
    ]

    for logical_name, src, dest in copies:
        if _copy_if_exists(src, dest):
            manifest[logical_name] = str(dest.relative_to(paths.root))

    explanations_src = paths.artifacts_metrics / "explanations.json"
    if explanations_src.is_file():
        dest = deploy_root / "explanations.json"
        _copy_if_exists(explanations_src, dest)
        manifest["explanations.json"] = str(dest.relative_to(paths.root))

    ab_src = paths.artifacts_metrics / "ab_simulation_results.csv"
    if ab_src.is_file():
        dest = deploy_root / "ab_simulation_results.csv"
        _copy_if_exists(ab_src, dest)
        manifest["ab_simulation_results.csv"] = str(dest.relative_to(paths.root))

    manifest_path = deploy_root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "deployment_root": str(deploy_root.relative_to(paths.root)),
                "artifacts": manifest,
            },
            handle,
            indent=2,
        )
    manifest["manifest.json"] = str(manifest_path.relative_to(paths.root))

    return manifest


def main() -> int:
    setup_logging()
    paths = ProjectPaths()
    paths.make_all()

    print("=" * 60)
    print("HybridRecSys — Export Model Artifacts")
    print("=" * 60)

    try:
        with timer("export deployment bundle"):
            manifest = export_artifacts(paths)

        print("-" * 60)
        print(f"Deployment root: {paths.artifacts_deployment}")
        print(f"Artifacts copied: {len(manifest)}")
        for name, rel_path in sorted(manifest.items()):
            print(f"  {name}: {rel_path}")

    except Exception as exc:
        logger.exception("Artifact export failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("Deployment bundle ready.")
    print("=" * 60)
    logger.info("Model artifact export completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
