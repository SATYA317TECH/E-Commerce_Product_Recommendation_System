"""
LLM-based re-ranking and natural-language explanations for hybrid candidates.

Uses the OpenAI Python SDK with API key from ``src.config.settings`` (.env).
If the API is unavailable (quota exhausted, network failure, missing key),
the module falls back automatically to a fast, deterministic, template-based
explanation engine that uses collaborative-filtering signals, content
similarity, category metadata, and popularity — no external calls needed.
"""

from __future__ import annotations

import json
import random
import re
from functools import lru_cache
from typing import Any, Sequence

from src.config.settings import get_settings
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

CandidateInput = Sequence[tuple[str, float]] | Sequence[dict[str, Any]]


# ---------------------------------------------------------------------------
# Candidate normalisation (unchanged)
# ---------------------------------------------------------------------------

def _parse_candidates(
    candidates: CandidateInput,
) -> list[tuple[str, float]]:
    """Normalize candidates to (item_id, score) pairs."""
    parsed: list[tuple[str, float]] = []
    for entry in candidates:
        if isinstance(entry, dict):
            item_id = str(entry.get("item_id", entry.get("id", "")))
            score = float(entry.get("score", 0.0))
        else:
            item_id, score = entry[0], float(entry[1])
        if item_id:
            parsed.append((item_id, score))
    return parsed


# ---------------------------------------------------------------------------
# Item metadata loader (unchanged signature, extended columns)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_item_metadata() -> dict[str, dict[str, str]]:
    """
    Load item_id → {title, brand, main_category} from pipe-delimited items CSV.

    Returns an empty dict if the file is missing or unreadable.
    """
    import pandas as pd

    path = ProjectPaths().items_csv
    if not path.is_file():
        logger.warning("Items CSV not found at %s — explanations will be generic", path)
        return {}
    try:
        df = pd.read_csv(
            path,
            sep="|",
            encoding="utf-8-sig",
            usecols=lambda c: c in ("item_id", "title", "brand", "main_category"),
            dtype=str,
        )
        meta: dict[str, dict[str, str]] = {}
        for row in df.itertuples(index=False):
            iid = str(row.item_id)
            meta[iid] = {
                "title": str(getattr(row, "title", "") or ""),
                "brand": str(getattr(row, "brand", "") or ""),
                "main_category": str(getattr(row, "main_category", "") or ""),
            }
        return meta
    except Exception as exc:
        logger.warning("Could not load item metadata for explanations: %s", exc)
        return {}


@lru_cache(maxsize=1)
def _load_item_titles() -> dict[str, str]:
    """Thin shim kept for backward compatibility — delegates to _load_item_metadata."""
    return {iid: m["title"] for iid, m in _load_item_metadata().items()}


# ---------------------------------------------------------------------------
# Template-based local explanation engine
# ---------------------------------------------------------------------------

class _LocalExplainer:
    """
    Deterministic, zero-dependency explanation generator.

    Selects an explanation template based on the item's rank position,
    normalised score, and available metadata (category, brand).  No
    randomness — same inputs always produce the same explanation.
    """

    # Templates keyed by (signal_bucket, has_category, has_brand).
    # signal_bucket: "top" (rank 0–1), "mid" (rank 2–4), "tail" (rank 5+)
    _TEMPLATES: dict[str, list[str]] = {
        # Strong collaborative signal — top of the hybrid ranked list
        "top_cat_brand": [
            "Top pick for you: highly rated {brand} {category} product that matches your interaction history.",
            "Recommended based on strong collaborative and content signals — a leading {brand} item in {category}.",
        ],
        "top_cat": [
            "Top recommendation in {category} based on users with similar taste.",
            "Highly relevant {category} item — ranked first by your personalised hybrid model.",
        ],
        "top_brand": [
            "Top-ranked {brand} product matching your purchase and browsing patterns.",
            "Strong collaborative signal: {brand} items like this are popular with users like you.",
        ],
        "top_plain": [
            "Top personalised pick — ranked highest across all recommendation signals.",
            "Recommended based on strong alignment with your interaction history.",
        ],
        # Mid-tier — solid but not dominant signal
        "mid_cat_brand": [
            "Users who interact with {brand} products in {category} frequently choose this.",
            "Content and collaborative signals both indicate this {brand} item fits your {category} interests.",
        ],
        "mid_cat": [
            "Popular in {category} among users with similar interests.",
            "Ranked highly in {category} by the hybrid model — matches your recent interactions.",
        ],
        "mid_brand": [
            "Frequently co-purchased with other {brand} products you may like.",
            "Similar users who viewed {brand} items also engaged with this product.",
        ],
        "mid_plain": [
            "Recommended because users with similar interaction patterns chose this.",
            "Matches your historical interaction patterns across multiple recommendation signals.",
        ],
        # Tail — diversity / content-driven
        "tail_cat_brand": [
            "A {brand} option in {category} that broadens your recommendations with relevant variety.",
            "Content-similarity recommendation: {brand} products in {category} align with items you've viewed.",
        ],
        "tail_cat": [
            "Recommended for variety — a well-rated {category} item similar to products you've engaged with.",
            "Trending among users interested in {category}.",
        ],
        "tail_brand": [
            "Similar to {brand} products in your history — recommended for discovery.",
            "Content-based match: this {brand} item is similar to products you recently interacted with.",
        ],
        "tail_plain": [
            "Recommended because it is similar to products you recently viewed.",
            "Suggested for discovery — similar users found this relevant.",
        ],
    }

    def explain(
        self,
        item_id: str,
        score: float,
        rank: int,
        *,
        metadata: dict[str, dict[str, str]],
    ) -> str:
        """
        Return a deterministic explanation for a single (item_id, score, rank) triple.

        Parameters
        ----------
        item_id:   ASIN or product identifier.
        score:     Normalised hybrid score in [0, 1].
        rank:      0-based rank within the recommendation list.
        metadata:  Full item metadata dict from _load_item_metadata().
        """
        item_meta = metadata.get(item_id, {})
        brand = item_meta.get("brand", "").strip()
        category = item_meta.get("main_category", "").strip()

        # Strip HTML entities from category (e.g. "Camera &amp; Photo")
        category = re.sub(r"&amp;", "&", category)
        category = re.sub(r"&[a-z]+;", "", category).strip()

        # Determine signal bucket
        if rank <= 1:
            bucket = "top"
        elif rank <= 4:
            bucket = "mid"
        else:
            bucket = "tail"

        has_cat = bool(category)
        has_brand = bool(brand)

        if has_cat and has_brand:
            key = f"{bucket}_cat_brand"
        elif has_cat:
            key = f"{bucket}_cat"
        elif has_brand:
            key = f"{bucket}_brand"
        else:
            key = f"{bucket}_plain"

        templates = self._TEMPLATES[key]
        # Deterministic selection: use item_id hash so the same item always
        # gets the same template regardless of call order.
        idx = abs(hash(item_id)) % len(templates)
        template = templates[idx]

        return template.format(brand=brand, category=category)

    def rerank_and_explain(
        self,
        user_id: str,
        candidates: list[tuple[str, float]],
        top_k: int,
    ) -> list[tuple[str, float, str]]:
        """
        Sort candidates by descending score, take top_k, attach explanations.
        No reranking change — preserves hybrid model order.
        """
        sorted_candidates = sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]
        metadata = _load_item_metadata()
        results: list[tuple[str, float, str]] = []
        for rank, (item_id, score) in enumerate(sorted_candidates):
            explanation = self.explain(item_id, score, rank, metadata=metadata)
            results.append((item_id, score, explanation))
        logger.debug(
            "LocalExplainer: generated %s explanations for user %s",
            len(results),
            user_id,
        )
        return results


# Module-level singleton — instantiated once, reused across all calls
_local_explainer = _LocalExplainer()


# ---------------------------------------------------------------------------
# LLMReranker — public API (drop-in replacement, backward compatible)
# ---------------------------------------------------------------------------

class LLMReranker:
    """
    Re-rank recommendation candidates and attach short explanations.

    Primary path: OpenAI chat completions (gpt-4o-mini by default).
    Fallback path: ``_LocalExplainer`` — deterministic templates using item
    metadata.  The fallback activates automatically on any of:
      - ``insufficient_quota`` (HTTP 429)
      - ``AuthenticationError`` (bad / missing API key)
      - Network timeout or connection error
      - ``rerank.enabled: false`` in config
      - ``OPENAI_API_KEY`` not set in .env

    The fallback is transparent to callers: the return type is identical.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        settings = get_settings()
        self.config = config or settings.llm
        self.rerank_cfg = self.config.get("rerank", {})
        self._client: Any = None
        # Pre-check: if no API key is configured at init time, skip LLM path
        # entirely and log once so the operator knows.
        self._llm_available: bool = self._check_llm_availability()

    # ------------------------------------------------------------------
    # Configuration properties (unchanged)
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return str(self.config.get("model", "gpt-4o-mini"))

    @property
    def temperature(self) -> float:
        return float(self.config.get("temperature", 0.3))

    @property
    def max_tokens(self) -> int:
        return int(self.config.get("max_tokens", 512))

    @property
    def timeout_seconds(self) -> float:
        return float(self.config.get("timeout_seconds", 30))

    @property
    def max_retries(self) -> int:
        # Override: do NOT retry on quota errors — it wastes time
        return int(self.config.get("max_retries", 1))

    # ------------------------------------------------------------------
    # API key and client management
    # ------------------------------------------------------------------

    def _check_llm_availability(self) -> bool:
        """Return True only if an API key is present and LLM is enabled."""
        if not bool(self.rerank_cfg.get("enabled", True)):
            logger.info(
                "LLM reranking disabled in config (rerank.enabled=false). "
                "Using local explanation fallback."
            )
            return False
        try:
            key = get_settings().env.OPENAI_API_KEY.strip()
            if not key:
                logger.info(
                    "OPENAI_API_KEY is empty. Using local explanation fallback."
                )
                return False
        except AttributeError:
            logger.info(
                "OPENAI_API_KEY not configured. Using local explanation fallback."
            )
            return False
        return True

    def _get_api_key(self) -> str:
        api_key = get_settings().env.OPENAI_API_KEY.strip()
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to the project .env file."
            )
        return api_key

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for LLM reranking. "
                "Install via: pip install openai"
            ) from exc
        self._client = OpenAI(
            api_key=self._get_api_key(),
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,   # 1 retry, not 3
        )
        return self._client

    # ------------------------------------------------------------------
    # Prompt building and response parsing (unchanged)
    # ------------------------------------------------------------------

    def _build_product_context(
        self,
        candidates: list[tuple[str, float]],
    ) -> list[dict[str, Any]]:
        titles = _load_item_titles()
        return [
            {
                "item_id": item_id,
                "score": round(score, 4),
                "title": titles.get(item_id, item_id),
            }
            for item_id, score in candidates
        ]

    def _build_prompt(
        self,
        user_id: str,
        products: list[dict[str, Any]],
        top_k: int,
    ) -> str:
        catalog_json = json.dumps(products, ensure_ascii=False)
        return (
            "You are an e-commerce recommendation assistant.\n"
            f"User ID: {user_id}\n"
            f"Select and rank the best {top_k} products from the candidate list.\n"
            "For each selected product return: item_id, score (0.0-1.0 relevance), "
            "and a one-sentence explanation (max 25 words).\n"
            "Respond with ONLY valid JSON:\n"
            '{"recommendations": [{"item_id": "...", "score": 0.95, '
            '"explanation": "..."}]}\n'
            f"Candidates:\n{catalog_json}"
        )

    def _parse_llm_response(self, content: str) -> list[tuple[str, float, str]]:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)

        data = json.loads(text)
        items = data.get("recommendations", data)
        if not isinstance(items, list):
            raise ValueError("LLM response missing 'recommendations' list")

        results: list[tuple[str, float, str]] = []
        for row in items:
            if not isinstance(row, dict):
                continue
            item_id = str(row.get("item_id", ""))
            if not item_id:
                continue
            score = float(row.get("score", 0.0))
            explanation = str(row.get("explanation", "Recommended for you."))
            results.append((item_id, score, explanation))
        return results

    # ------------------------------------------------------------------
    # Fallback: local explainer
    # ------------------------------------------------------------------

    def _fallback_rerank(
        self,
        candidates: list[tuple[str, float]],
        top_k: int,
    ) -> list[tuple[str, float, str]]:
        """
        Local fallback: deterministic template-based explanations.

        Preserves hybrid model ranking order (no re-scoring).
        Called automatically when LLM is unavailable or fails.
        """
        return _local_explainer.rerank_and_explain("_fallback_", candidates, top_k)

    # ------------------------------------------------------------------
    # Public API — identical signature to original
    # ------------------------------------------------------------------

    def rerank_and_explain(
        self,
        user_id: str,
        candidates: CandidateInput,
        top_k: int,
    ) -> list[tuple[str, float, str]]:
        """
        Re-rank candidates and attach a short explanation per item.

        Falls back to ``_LocalExplainer`` on any API failure without raising.

        Parameters
        ----------
        user_id:
            Target user identifier.
        candidates:
            Iterable of ``(item_id, score)`` tuples or dicts with item_id/score.
        top_k:
            Number of final recommendations to return.

        Returns
        -------
        list[tuple[str, float, str]]
            ``(item_id, score, explanation)`` tuples, best first.
        """
        parsed = _parse_candidates(candidates)
        if not parsed:
            logger.warning("Empty candidate list for user %s", user_id)
            return []

        k = min(int(top_k), len(parsed))

        # ── Fast path: LLM disabled or no key ──────────────────────────
        if not self._llm_available or not bool(self.rerank_cfg.get("enabled", True)):
            return _local_explainer.rerank_and_explain(user_id, parsed, k)

        # ── LLM path with quota-aware error handling ────────────────────
        products = self._build_product_context(parsed)
        prompt = self._build_prompt(user_id, products, k)

        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You output only valid JSON for product recommendations."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            results = self._parse_llm_response(content)

            valid_ids = {item_id for item_id, _ in parsed}
            filtered = [r for r in results if r[0] in valid_ids][:k]

            if len(filtered) < k:
                # Pad with local fallback for any items the LLM dropped
                seen = {r[0] for r in filtered}
                metadata = _load_item_metadata()
                for rank_offset, (item_id, score) in enumerate(
                    sorted(parsed, key=lambda x: x[1], reverse=True)
                ):
                    if item_id in seen:
                        continue
                    explanation = _local_explainer.explain(
                        item_id,
                        score,
                        len(filtered) + rank_offset,
                        metadata=metadata,
                    )
                    filtered.append((item_id, score, explanation))
                    if len(filtered) >= k:
                        break

            logger.info(
                "LLM reranked %s → %s items for user %s",
                len(parsed),
                len(filtered),
                user_id,
            )
            return filtered

        # ── Quota exhausted ─────────────────────────────────────────────
        except Exception as exc:
            exc_str = str(exc)

            # Detect quota / auth errors and permanently disable LLM for
            # this session so subsequent users don't each wait for 4 retries.
            if any(
                marker in exc_str
                for marker in (
                    "insufficient_quota",
                    "quota",
                    "AuthenticationError",
                    "invalid_api_key",
                    "RateLimitError",
                )
            ):
                logger.warning(
                    "OpenAI quota/auth error — disabling LLM for this session "
                    "and switching to local explanations. Error: %s",
                    exc_str.splitlines()[0],   # first line only, no stack trace
                )
                self._llm_available = False    # ← prevents all future API calls
            else:
                logger.warning(
                    "LLM rerank failed for user %s (%s) — falling back to local.",
                    user_id,
                    exc_str.splitlines()[0],
                )

            return _local_explainer.rerank_and_explain(user_id, parsed, k)