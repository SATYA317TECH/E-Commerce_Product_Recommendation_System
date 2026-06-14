"""
Convert Amazon Reviews 2018 raw .json.gz files to pipe-delimited CSVs for BULK INSERT.

No database contact — writes to data/csv_temp/ only.
Electronics_5.json.gz is already 5-core filtered; do not re-apply filtering here.
"""

from __future__ import annotations

import csv
import gzip
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
import warnings

from src.config.settings import get_settings
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

warnings.filterwarnings(
    "ignore",
    category=MarkupResemblesLocatorWarning
)

REVIEWS_PROGRESS_INTERVAL = 500_000
METADATA_PROGRESS_INTERVAL = 100_000

# Pre-compiled regex patterns for clean_text()
_WHITESPACE_RE = re.compile(r"[ \t\r\n]+")          # collapse all whitespace incl. tabs/newlines
_MULTI_SPACE_RE = re.compile(r" {2,}")               # collapse multiple spaces to one
_PRICE_NUMERIC_RE = re.compile(r"\d+(?:\.\d+)?")    # extract numeric price


# ─────────────────────────────────────────────────────────────────────────────
# CORE TEXT CLEANING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(value: Any, max_length: int = 1000) -> str:
    """
    Clean a text field so it occupies exactly ONE physical line in the CSV.

    Why this fixes multiline rows
    ─────────────────────────────
    Amazon metadata fields (description, features) contain raw HTML tags,
    escaped HTML entities, newline characters, tabs, and promotional UI
    fragments.  When written to a pipe-delimited CSV, embedded \\n / \\r
    characters cause a single logical record to span multiple physical lines,
    breaking SQL Server BULK INSERT which reads line-by-line.

    Pipeline (applied in order)
    ───────────────────────────
    1. Flatten list → join elements with " | " separator.
    2. Unescape HTML entities (&amp; → &, &#39; → ', etc.).
    3. Strip all HTML tags with BeautifulSoup (handles malformed HTML safely).
    4. Remove \\n, \\r, \\t and collapse all whitespace to single spaces.
    5. Replace double quotes with single quotes (prevents CSV quote confusion).
    6. Strip leading/trailing whitespace.
    7. Truncate to max_length characters.

    Args:
        value:      Raw field value — string, list, or None.
        max_length: Maximum character length after cleaning. Default 1000.

    Returns:
        A clean single-line string safe for pipe-delimited CSV and BULK INSERT.
    """
    if value is None:
        return ""

    # ── Step 1: flatten lists ─────────────────────────────────────────────
    if isinstance(value, list):
        # Join non-empty string representations with " | "
        parts = [str(item).strip() for item in value if item is not None]
        parts = [p for p in parts if p]
        text = " | ".join(parts)
    else:
        text = str(value)

    if not text.strip():
        return ""

    # ── Step 2: unescape HTML entities ───────────────────────────────────
    text = html.unescape(text)

    # ── Step 3: strip HTML tags with BeautifulSoup ────────────────────────
    # lxml is fastest but html.parser is always available (stdlib)
    try:
        soup = BeautifulSoup(text, "html.parser")
        text = soup.get_text(separator=" ")
    except Exception:
        # Fallback: crude tag removal if BS4 fails unexpectedly
        text = re.sub(r"<[^>]+>", " ", text)

    # ── Step 4: remove control characters and collapse whitespace ─────────
    # Replace \n, \r, \t and any run of whitespace with a single space
    text = _WHITESPACE_RE.sub(" ", text)

    # ── Step 5: replace double quotes with single quotes ─────────────────
    # Prevents CSV quoting confusion even with QUOTE_MINIMAL
    text = text.replace('"', "'")

    # ── Step 6: strip and deduplicate spaces ─────────────────────────────
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    # ── Step 7: truncate ─────────────────────────────────────────────────
    if len(text) > max_length:
        text = text[:max_length].rstrip()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# HELPER PARSERS  (unchanged from original except strip_html_entities removed —
# use clean_text() everywhere instead)
# ─────────────────────────────────────────────────────────────────────────────

def parse_helpful_vote(value: Any) -> int:
    """
    Parse helpful vote from string like ``67`` or ``1,234``.

    Returns 0 if missing or non-numeric.
    """
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return max(int(value), 0)
    cleaned = str(value).replace(",", "").strip()
    if not cleaned:
        return 0
    try:
        return max(int(float(cleaned)), 0)
    except (ValueError, TypeError):
        return 0


def parse_verified_purchase(value: Any) -> int:
    """Convert verified field to 0 or 1."""
    if value is True or value == 1 or value == "1":
        return 1
    if isinstance(value, str) and value.lower() in ("true", "yes", "1"):
        return 1
    return 0


def parse_price(value: Any) -> str:
    """
    Parse price to a numeric string for CSV.

    Returns empty string if missing or unparseable (SQL NULL via KEEPNULLS).
    """
    if value is None or value == "":
        return ""
    if isinstance(value, (int, float)):
        return "" if value < 0 else str(float(value))
    text = str(value).replace("$", "").replace(",", "").strip()
    if not text:
        return ""
    match = _PRICE_NUMERIC_RE.search(text)
    return match.group(0) if match else ""


def first_non_empty_from_list(value: Any) -> str:
    """Return the first non-empty element from a list (used for image URLs)."""
    if not isinstance(value, list):
        return "" if value is None else str(value).strip()
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            return text
    return ""


def resolve_image_url(record: dict[str, Any]) -> str:
    """Prefer imageURLHighRes, fall back to imageURL."""
    url = first_non_empty_from_list(record.get("imageURLHighRes"))
    if url:
        return url
    return first_non_empty_from_list(record.get("imageURL"))


# ─────────────────────────────────────────────────────────────────────────────
# CSV WRITER HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _open_csv_writer(
    path: Path, columns: list[str], delimiter: str
) -> tuple[Any, Any]:
    """Open a CSV writer with utf-8-sig encoding and QUOTE_MINIMAL."""
    handle = path.open("w", encoding="utf-8-sig", newline="")
    writer = csv.writer(
        handle,
        delimiter=delimiter,
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    writer.writerow(columns)
    return handle, writer


# ─────────────────────────────────────────────────────────────────────────────
# REVIEWS → interactions.csv
# ─────────────────────────────────────────────────────────────────────────────

def stream_reviews_to_csv(
    reviews_path: Path,
    output_path: Path,
    *,
    columns: list[str],
    delimiter: str,
) -> dict[str, dict[str, float | int]]:
    """
    Stream reviews JSON lines to interactions.csv.

    Returns per-asin rating aggregates used to compute avg_rating / rating_count
    for items.csv.
    """
    rating_stats: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"rating_sum": 0.0, "rating_count": 0}
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle, writer = _open_csv_writer(output_path, columns, delimiter)

    rows_written = 0
    rows_skipped = 0

    try:
        with gzip.open(reviews_path, "rt", encoding="utf-8") as gz_file:
            for line_no, line in enumerate(gz_file, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    rows_skipped += 1
                    logger.warning(
                        "Skipping invalid JSON at reviews line %s", line_no
                    )
                    continue

                user_id = str(record.get("reviewerID", "")).strip()
                item_id = str(record.get("asin", "")).strip()
                if not user_id or not item_id:
                    rows_skipped += 1
                    continue

                rating_raw = record.get("overall")
                try:
                    rating = float(rating_raw) if rating_raw is not None else None
                except (TypeError, ValueError):
                    rows_skipped += 1
                    continue

                event_ts = record.get("unixReviewTime")
                try:
                    event_timestamp = int(event_ts)
                except (TypeError, ValueError):
                    rows_skipped += 1
                    continue

                helpful_vote = parse_helpful_vote(record.get("vote"))
                verified_purchase = parse_verified_purchase(record.get("verified"))

                writer.writerow([
                    user_id,
                    item_id,
                    rating if rating is not None else "",
                    helpful_vote,
                    verified_purchase,
                    event_timestamp,
                ])
                rows_written += 1

                if rating is not None:
                    stats = rating_stats[item_id]
                    stats["rating_sum"] = float(stats["rating_sum"]) + rating
                    stats["rating_count"] = int(stats["rating_count"]) + 1

                if rows_written % REVIEWS_PROGRESS_INTERVAL == 0:
                    print(
                        f"Reviews processed: {rows_written:,} rows written "
                        f"({rows_skipped:,} skipped)"
                    )
    finally:
        handle.close()

    print(
        f"Reviews complete: {rows_written:,} interactions written to "
        f"{output_path} ({rows_skipped:,} skipped)"
    )
    logger.info(
        "Wrote %s interactions (%s skipped) to %s",
        rows_written,
        rows_skipped,
        output_path,
    )
    return dict(rating_stats)


# ─────────────────────────────────────────────────────────────────────────────
# METADATA → items.csv
# ─────────────────────────────────────────────────────────────────────────────

def stream_metadata_to_csv(
    metadata_path: Path,
    output_path: Path,
    rating_stats: dict[str, dict[str, float | int]],
    *,
    columns: list[str],
    delimiter: str,
    max_text_length: int,
) -> None:
    """
    Stream metadata JSON lines to items.csv with merged rating aggregates.

    All text fields are passed through clean_text() to guarantee each record
    occupies exactly one physical line in the output CSV.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle, writer = _open_csv_writer(output_path, columns, delimiter)

    rows_written = 0
    rows_skipped = 0

    try:
        with gzip.open(metadata_path, "rt", encoding="utf-8") as gz_file:
            for line_no, line in enumerate(gz_file, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    rows_skipped += 1
                    logger.warning(
                        "Skipping invalid JSON at metadata line %s", line_no
                    )
                    continue

                # ── Required fields ───────────────────────────────────────
                item_id = str(record.get("asin", "")).strip()
                if not item_id:
                    rows_skipped += 1
                    continue

                # clean_text() strips HTML, newlines, tabs for every text field
                title = clean_text(record.get("title"), max_length=500)
                if not title or not re.search(r"[A-Za-z0-9]",title):
                    rows_skipped += 1
                    continue

                # ── Optional text fields ──────────────────────────────────
                brand         = clean_text(record.get("brand"),       max_length=255)
                main_category = clean_text(
                    record.get("main_cat") or record.get("category"),
                    max_length=255,
                )
                features      = clean_text(record.get("feature"),     max_length=max_text_length)
                description   = clean_text(record.get("description"), max_length=max_text_length)

                # ── Price ─────────────────────────────────────────────────
                price = parse_price(record.get("price"))

                # ── Image URL — strip whitespace and encode spaces only ───
                raw_url   = resolve_image_url(record)
                image_url = raw_url.strip().replace(" ", "%20") if raw_url else ""

                # ── Rating aggregates from reviews ────────────────────────
                stats = rating_stats.get(item_id)
                if stats and int(stats["rating_count"]) > 0:
                    avg_rating_val = (
                        float(stats["rating_sum"]) / int(stats["rating_count"])
                    )
                    rating_count   = int(stats["rating_count"])
                    avg_rating_str = f"{avg_rating_val:.6f}".rstrip("0").rstrip(".")
                else:
                    avg_rating_str = ""
                    rating_count   = 0

                writer.writerow([
                    item_id,
                    title,
                    brand,
                    main_category,
                    avg_rating_str,
                    rating_count,
                    price,
                    image_url,
                    features,
                    description,
                ])
                rows_written += 1

                if rows_written % METADATA_PROGRESS_INTERVAL == 0:
                    print(
                        f"Metadata processed: {rows_written:,} items written "
                        f"({rows_skipped:,} skipped)"
                    )
    finally:
        handle.close()

    print(
        f"Metadata complete: {rows_written:,} items written to "
        f"{output_path} ({rows_skipped:,} skipped)"
    )
    logger.info(
        "Wrote %s items (%s skipped) to %s",
        rows_written,
        rows_skipped,
        output_path,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def run_prepare_bulk_csv(
    paths: ProjectPaths | None = None,
    *,
    reviews_gz: Path | None = None,
    metadata_gz: Path | None = None,
    interactions_csv: Path | None = None,
    items_csv: Path | None = None,
) -> dict[str, Path]:
    """
    Full pipeline: raw .json.gz → interactions.csv + items.csv.

    Returns a dict with the paths to the written CSV files.
    """
    project_paths = paths or ProjectPaths()
    settings      = get_settings()
    ingestion     = settings.ingestion

    reviews_path     = reviews_gz       or project_paths.reviews_gz
    metadata_path    = metadata_gz      or project_paths.metadata_gz
    interactions_out = interactions_csv or project_paths.interactions_csv
    items_out        = items_csv        or project_paths.items_csv

    delimiter             : str       = ingestion["csv_delimiter"]
    columns_interactions  : list[str] = ingestion["interactions_columns"]
    columns_items         : list[str] = ingestion["items_columns"]
    max_text_length       : int       = int(ingestion["max_text_length"])

    if not reviews_path.is_file():
        raise FileNotFoundError(f"Reviews file not found: {reviews_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    project_paths.make_all()

    print(f"Reading reviews from : {reviews_path}")
    rating_stats = stream_reviews_to_csv(
        reviews_path,
        interactions_out,
        columns=columns_interactions,
        delimiter=delimiter,
    )

    print(f"Reading metadata from: {metadata_path}")
    stream_metadata_to_csv(
        metadata_path,
        items_out,
        rating_stats,
        columns=columns_items,
        delimiter=delimiter,
        max_text_length=max_text_length,
    )

    return {
        "interactions_csv": interactions_out,
        "items_csv":        items_out,
    }