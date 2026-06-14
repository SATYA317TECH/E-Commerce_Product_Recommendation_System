#!/usr/bin/env python
"""
Entry point: generate LLM explanations for hybrid recommendations (sample users).

Run from project root (after scripts/07_evaluate.py)::

    python scripts/08_generate_explanations.py

Explanation generation uses OpenAI when a valid OPENAI_API_KEY is present.
If the API is unavailable (quota exhausted, missing key, network error), the
module falls back automatically to fast deterministic template-based
explanations — no crash, no manual intervention needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from src.config.settings import get_settings
from src.evaluation.offline import OfflineEvaluator
from src.evaluation.split import load_interactions_aligned_to_training_matrix
from src.models.hybrid.llm_rerank import LLMReranker
from src.monitoring.logger import get_logger
from src.utils.helpers import timer
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

DEFAULT_SAMPLE_USERS = 10
CANDIDATE_POOL = 20


def main() -> int:
    setup_logging()
    paths = ProjectPaths()
    paths.make_all()
    settings = get_settings()
    llm_cfg = settings.llm
    rerank_cfg = llm_cfg.get("rerank", {})
    sample_size = int(rerank_cfg.get("explanation_sample_users", DEFAULT_SAMPLE_USERS))
    final_top_k = int(rerank_cfg.get("final_top_k", settings.api.get("default_top_k", 10)))
    candidate_pool = int(rerank_cfg.get("candidate_pool", CANDIDATE_POOL))

    explanations_path = paths.artifacts_metrics / "explanations.json"

    print("=" * 60)
    print("HybridRecSys — Generate LLM Explanations")
    print("=" * 60)

    try:
        with timer("load models and temporal split"):
            # ── FIX: use the ALIGNED catalog split (same as 07_evaluate.py) ──
            # Original code called load_interactions() on the full 6.7M-row CSV,
            # which produced 31,560 eligible users from the wrong universe.
            # load_interactions_aligned_to_training_matrix() restricts to the
            # 8,125 users and 2,595 items in the ALS/NCF training catalog,
            # matching exactly what the models can score.
            from src.evaluation.split import temporal_train_test_split
            interactions = load_interactions_aligned_to_training_matrix(paths)
            split = temporal_train_test_split(interactions)

            evaluator = OfflineEvaluator(paths=paths)
            evaluator.load_models()

            # Inject the temporal split so seen-item filtering is correct
            # (uses split.train_items_by_user, not the full matrix)
            evaluator.split = split

            # ── FIX: set_train_items_by_user on hybrid so it uses the
            # temporal training window for seen-item exclusion ──────────
            if evaluator.hybrid_model is not None:
                evaluator.hybrid_model.set_train_items_by_user(
                    split.train_items_by_user
                )

            # Keep only users known to the ALS model AND in the test split
            als_known_users: set[str] = set()
            if evaluator.als_model is not None and evaluator.als_model.user_encoder is not None:
                als_known_users = {
                    str(u) for u in evaluator.als_model.user_encoder.classes_
                }

            sample_users = [
                u for u in split.test_users
                if u in als_known_users
            ]

            if not sample_users:
                logger.warning(
                    "No test users overlap with ALS training catalog. "
                    "Check that 07_evaluate.py ran successfully first."
                )
                print("WARNING: No eligible users found. Is the pipeline complete?")
                return 1

            if len(sample_users) > sample_size:
                rng = np.random.default_rng(42)
                sample_users = list(
                    rng.choice(sample_users, size=sample_size, replace=False)
                )

            print(
                f"  Aligned split: {len(split.test_users)} test users, "
                f"sampled {len(sample_users)} for explanations"
            )

        # ── Explanation generation ────────────────────────────────────────
        reranker = LLMReranker()

        output: dict = {
            "metadata": {
                "model": llm_cfg.get("model", "local-fallback"),
                "n_users": len(sample_users),
                "candidate_pool": candidate_pool,
                "final_top_k": final_top_k,
                "cutoff_timestamp": split.cutoff_timestamp,
                "explanation_source": (
                    "openai" if reranker._llm_available else "local_template"
                ),
            },
            "users": {},
        }

        n_success = 0
        n_fallback = 0

        with timer("LLM rerank and explain"):
            for user_id in sample_users:
                print(f"  Generating explanations for user {user_id}...")
                try:
                    candidates = evaluator.recommend_hybrid(
                        user_id, top_k=candidate_pool
                    )
                except Exception as exc:
                    logger.warning(
                        "recommend_hybrid failed for user %s: %s — skipping.",
                        user_id,
                        exc,
                    )
                    continue

                if not candidates:
                    logger.warning(
                        "No hybrid candidates returned for user %s — skipping.",
                        user_id,
                    )
                    continue

                candidate_scores = [
                    (item_id, 1.0 - (rank / max(len(candidates), 1)))
                    for rank, item_id in enumerate(candidates)
                ]

                explained = reranker.rerank_and_explain(
                    user_id,
                    candidate_scores,
                    top_k=final_top_k,
                )

                if not explained:
                    logger.warning(
                        "rerank_and_explain returned empty list for user %s.", user_id
                    )
                    continue

                output["users"][user_id] = [
                    {
                        "item_id": item_id,
                        "score": round(float(score), 4),
                        "explanation": explanation,
                    }
                    for item_id, score, explanation in explained
                ]

                # Track whether LLM or fallback was used for this user.
                # After the first quota error, reranker._llm_available flips False.
                if reranker._llm_available:
                    n_success += 1
                else:
                    n_fallback += 1

        # Update metadata with actual source used
        total = n_success + n_fallback
        if total > 0:
            output["metadata"]["explanation_source"] = (
                "openai" if n_fallback == 0
                else "mixed" if n_success > 0
                else "local_template"
            )
            output["metadata"]["n_openai"] = n_success
            output["metadata"]["n_local"] = n_fallback

        paths.artifacts_metrics.mkdir(parents=True, exist_ok=True)
        with explanations_path.open("w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2, ensure_ascii=False)

        print("-" * 60)
        print(f"Explanations saved: {explanations_path}")
        print(f"Users processed:    {len(output['users'])}")
        if n_fallback > 0:
            print(
                f"  (OpenAI: {n_success} users | local template: {n_fallback} users)"
            )

    except FileNotFoundError as exc:
        logger.exception("Missing artifacts")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Explanation generation failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("Next step: python scripts/export_model_artifacts.py")
    print("=" * 60)
    logger.info("Explanation generation completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())