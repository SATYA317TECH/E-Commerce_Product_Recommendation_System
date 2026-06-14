#!/usr/bin/env python
"""
Exploratory data analysis — pull from SQL views, validate, plot, save figures.

Run from project root (after BULK INSERT and views are deployed)::

    python scripts/02_eda.py

All data access goes through src/data/extraction.py — never direct SQL.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Ensure project root is on sys.path when run as a script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config.settings import get_settings
from src.data.extraction import (
    get_product_catalog_df,
    get_user_interactions_df,
    get_user_item_df,
)
from src.data.validation import (
    validate_interactions_df,
    validate_items_df,
    validate_sparsity,
)
from src.monitoring.logger import get_logger
from src.utils.helpers import safe_divide, timer
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

# Plot style
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120

# Row cap for vw_user_item — full matrix (~millions of pairs) OOMs local pandas/IDE.
EDA_USER_ITEM_ROW_LIMIT = 50_000

FIGURE_NAMES = (
    "01_user_activity_distribution.png",
    "02_item_rating_distribution.png",
    "03_interaction_sparsity.png",
    "04_temporal_patterns.png",
    "05_category_distribution.png",
    "06_price_distribution.png",
    "07_top_users_bar.png",
    "08_top_items_bar.png",
    "09_implicit_score_distribution.png",
    "10_ratings_heatmap.png",
)


def _unix_to_datetime(series: pd.Series) -> pd.Series:
    """Convert Unix-second timestamps to timezone-aware UTC datetimes."""
    return pd.to_datetime(series, unit="s", utc=True, errors="coerce")


def _pairs_for_validation(user_item: pd.DataFrame) -> pd.DataFrame:
    """One row per user-item pair for validation helpers."""
    return user_item.rename(
        columns={
            "avg_rating": "rating",
            "last_event_timestamp": "event_timestamp",
        }
    )[["user_id", "item_id", "rating", "event_timestamp"]].copy()


def _validate_eda_inputs(
    user_item: pd.DataFrame,
    catalog: pd.DataFrame,
    user_interactions: pd.DataFrame,
) -> float:
    """Run validation checks before plotting; return sparsity ratio."""
    if user_item.empty:
        raise ValueError("EDA aborted: vw_user_item returned no rows.")
    if catalog.empty:
        raise ValueError("EDA aborted: vw_product_catalog returned no rows.")
    if user_interactions.empty:
        raise ValueError("EDA aborted: vw_user_interactions returned no rows.")

    pairs = _pairs_for_validation(user_item)
    validate_interactions_df(pairs)
    validate_items_df(catalog)

    # Sparsity uses total interaction count, not pair count
    total_interactions = int(user_item["interaction_count"].sum())
    if total_interactions > 5_000_000:
        logger.warning(
            "Large dataset (%s interactions) — sparsity computed from aggregates",
            total_interactions,
        )
        settings = get_settings()
        n_users = user_item["user_id"].nunique()
        n_items = user_item["item_id"].nunique()
        possible = n_users * n_items
        density = safe_divide(total_interactions, possible, default=0.0)
        sparsity_ratio = 1.0 - density
        max_sparsity = float(settings.ingestion["validation"]["max_sparsity_ratio"])
        if sparsity_ratio > max_sparsity:
            raise ValueError(
                f"Sparsity validation failed: sparsity_ratio={sparsity_ratio:.6f} "
                f"exceeds max {max_sparsity}."
            )
    else:
        counts = user_item["interaction_count"].astype(int).clip(lower=1)
        expanded = user_item.loc[user_item.index.repeat(counts)].reset_index(drop=True)
        interaction_level = expanded.rename(
            columns={
                "avg_rating": "rating",
                "last_event_timestamp": "event_timestamp",
            }
        )[["user_id", "item_id", "rating", "event_timestamp"]]
        sparsity_ratio = validate_sparsity(interaction_level)

    logger.info("Pre-EDA validation passed")
    return float(sparsity_ratio)


def _build_summary_table(
    user_item: pd.DataFrame,
    catalog: pd.DataFrame,
    user_interactions: pd.DataFrame,
    sparsity_ratio: float,
) -> pd.DataFrame:
    """Build summary statistics for terminal output."""
    n_users = user_item["user_id"].nunique()
    n_items = user_item["item_id"].nunique()
    n_pairs = len(user_item)
    n_interactions = int(user_item["interaction_count"].sum())

    rows = [
        ("distinct_users", n_users),
        ("distinct_items (in interactions)", n_items),
        ("user_item_pairs", n_pairs),
        ("total_interactions", n_interactions),
        ("catalog_items (with image)", len(catalog)),
        ("sparsity_ratio", round(sparsity_ratio, 6)),
        ("avg_interactions_per_user", round(user_interactions["frequency"].mean(), 2)),
        ("median_interactions_per_user", round(user_interactions["frequency"].median(), 2)),
        ("avg_implicit_score", round(user_item["implicit_score"].mean(), 4)),
        ("avg_catalog_rating", round(pd.to_numeric(catalog["avg_rating"], errors="coerce").mean(), 4)),
        ("avg_catalog_price", round(pd.to_numeric(catalog["price"], errors="coerce").mean(), 2)),
        ("distinct_categories", catalog["main_category"].nunique()),
        ("avg_recency_days", round(user_interactions["recency_days"].mean(), 2)),
        ("avg_verified_ratio", round(user_interactions["monetary_ratio"].mean(), 4)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def _save_figure(fig: plt.Figure, output_dir: Path, filename: str) -> None:
    """Save figure to artifacts/figures/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def plot_user_activity_distribution(
    user_interactions: pd.DataFrame, output_dir: Path
) -> None:
    with timer("plot 01_user_activity_distribution"):
        fig, ax = plt.subplots(figsize=(10, 6))
        freq = user_interactions["frequency"]
        sns.histplot(freq, bins=50, kde=True, ax=ax, color="steelblue")
        ax.set_xlabel("Interactions per user")
        ax.set_ylabel("Count")
        ax.set_title("User Activity Distribution")
        _save_figure(fig, output_dir, "01_user_activity_distribution.png")


def plot_item_rating_distribution(catalog: pd.DataFrame, output_dir: Path) -> None:
    with timer("plot 02_item_rating_distribution"):
        fig, ax = plt.subplots(figsize=(10, 6))
        ratings = pd.to_numeric(catalog["avg_rating"], errors="coerce").dropna()
        sns.histplot(ratings, bins=30, kde=True, ax=ax, color="coral")
        ax.set_xlabel("Average item rating")
        ax.set_ylabel("Count")
        ax.set_title("Item Rating Distribution (Catalog)")
        ax.set_xlim(1.0, 5.0)
        _save_figure(fig, output_dir, "02_item_rating_distribution.png")


def plot_interaction_sparsity(
    user_item: pd.DataFrame, sparsity_ratio: float, output_dir: Path
) -> None:
    with timer("plot 03_interaction_sparsity"):
        n_users = user_item["user_id"].nunique()
        n_items = user_item["item_id"].nunique()
        n_interactions = int(user_item["interaction_count"].sum())
        possible = n_users * n_items
        density = 1.0 - sparsity_ratio

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        labels = ["Filled cells", "Empty cells"]
        sizes = [n_interactions, max(possible - n_interactions, 0)]
        colors = ["#2ecc71", "#ecf0f1"]
        axes[0].pie(
            sizes,
            labels=labels,
            autopct="%1.2f%%",
            colors=colors,
            startangle=90,
        )
        axes[0].set_title(f"User-Item Matrix Density\n({n_users:,} users × {n_items:,} items)")

        metrics = ["Users", "Items", "Interactions", "Possible pairs"]
        values = [n_users, n_items, n_interactions, possible]
        sns.barplot(x=metrics, y=values, ax=axes[1], palette="viridis")
        axes[1].set_title(f"Sparsity ratio: {sparsity_ratio:.4f} (density: {density:.6f})")
        axes[1].set_ylabel("Count")
        axes[1].ticklabel_format(style="plain", axis="y")
        for idx, val in enumerate(values):
            axes[1].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

        fig.suptitle("Interaction Sparsity Overview", fontsize=13, y=1.02)
        fig.tight_layout()
        _save_figure(fig, output_dir, "03_interaction_sparsity.png")


def plot_temporal_patterns(user_item: pd.DataFrame, output_dir: Path) -> None:
    with timer("plot 04_temporal_patterns"):
        df = user_item.copy()
        df["event_dt"] = _unix_to_datetime(df["last_event_timestamp"])
        df = df.dropna(subset=["event_dt"])
        df["year_month"] = df["event_dt"].dt.to_period("M").astype(str)

        monthly = (
            df.groupby("year_month")["interaction_count"]
            .sum()
            .reset_index()
            .sort_values("year_month")
        )

        fig, ax = plt.subplots(figsize=(12, 6))
        sns.lineplot(
            data=monthly,
            x="year_month",
            y="interaction_count",
            marker="o",
            ax=ax,
            color="darkslateblue",
        )
        ax.set_xlabel("Year-Month (last interaction timestamp)")
        ax.set_ylabel("Interaction count")
        ax.set_title("Temporal Patterns — Monthly Interaction Volume")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        _save_figure(fig, output_dir, "04_temporal_patterns.png")


def plot_category_distribution(catalog: pd.DataFrame, output_dir: Path) -> None:
    with timer("plot 05_category_distribution"):
        top_n = 15
        counts = (
            catalog["main_category"]
            .value_counts()
            .head(top_n)
            .reset_index()
        )
        counts.columns = ["main_category", "count"]

        fig, ax = plt.subplots(figsize=(12, 7))
        sns.barplot(
            data=counts,
            y="main_category",
            x="count",
            ax=ax,
            palette="muted",
        )
        ax.set_xlabel("Item count")
        ax.set_ylabel("Category")
        ax.set_title(f"Category Distribution (Top {top_n})")
        fig.tight_layout()
        _save_figure(fig, output_dir, "05_category_distribution.png")


def plot_price_distribution(catalog: pd.DataFrame, output_dir: Path) -> None:
    with timer("plot 06_price_distribution"):
        prices = pd.to_numeric(catalog["price"], errors="coerce").dropna()
        prices = prices[prices > 0]
        if prices.empty:
            logger.warning("No numeric prices for distribution plot")
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(prices, bins=50, kde=True, ax=ax, color="seagreen")
        ax.set_xlabel("Price (USD)")
        ax.set_ylabel("Count")
        ax.set_title("Price Distribution (Catalog)")
        ax.set_xlim(0, prices.quantile(0.99))
        _save_figure(fig, output_dir, "06_price_distribution.png")


def plot_top_users_bar(user_item: pd.DataFrame, output_dir: Path) -> None:
    with timer("plot 07_top_users_bar"):
        top_users = (
            user_item.groupby("user_id")["interaction_count"]
            .sum()
            .nlargest(10)
            .reset_index()
        )
        top_users.columns = ["user_id", "interaction_count"]
        top_users["user_label"] = top_users["user_id"].str.slice(0, 12) + "..."

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=top_users,
            x="interaction_count",
            y="user_label",
            ax=ax,
            palette="Blues_r",
        )
        ax.set_xlabel("Total interactions")
        ax.set_ylabel("User (truncated ID)")
        ax.set_title("Top 10 Most Active Users")
        fig.tight_layout()
        _save_figure(fig, output_dir, "07_top_users_bar.png")


def plot_top_items_bar(user_item: pd.DataFrame, output_dir: Path) -> None:
    with timer("plot 08_top_items_bar"):
        top_items = (
            user_item.groupby("item_id")["interaction_count"]
            .sum()
            .nlargest(10)
            .reset_index()
        )
        top_items.columns = ["item_id", "interaction_count"]

        merged = top_items.merge(
            user_item[["item_id", "title"]].drop_duplicates("item_id"),
            on="item_id",
            how="left",
        )
        merged["item_label"] = merged["title"].fillna(merged["item_id"]).str.slice(0, 40)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=merged,
            x="interaction_count",
            y="item_label",
            ax=ax,
            palette="Oranges_r",
        )
        ax.set_xlabel("Total interactions")
        ax.set_ylabel("Item")
        ax.set_title("Top 10 Items by Interaction Count")
        fig.tight_layout()
        _save_figure(fig, output_dir, "08_top_items_bar.png")


def plot_implicit_score_distribution(user_item: pd.DataFrame, output_dir: Path) -> None:
    with timer("plot 09_implicit_score_distribution"):
        fig, ax = plt.subplots(figsize=(10, 6))
        scores = pd.to_numeric(user_item["implicit_score"], errors="coerce").dropna()
        sns.histplot(scores, bins=50, kde=True, ax=ax, color="mediumpurple")
        ax.set_xlabel("Implicit score (max per user-item pair)")
        ax.set_ylabel("Count")
        ax.set_title("Implicit Score Distribution")
        _save_figure(fig, output_dir, "09_implicit_score_distribution.png")


def plot_ratings_heatmap(user_item: pd.DataFrame, output_dir: Path) -> None:
    with timer("plot 10_ratings_heatmap"):
        df = user_item.copy()
        df["rating_bucket"] = (
            pd.to_numeric(df["avg_rating"], errors="coerce")
            .round()
            .clip(1, 5)
            .astype("Int64")
        )
        df = df.dropna(subset=["rating_bucket"])

        # Sample users for readable heatmap
        top_users = (
            df.groupby("user_id")["interaction_count"]
            .sum()
            .nlargest(20)
            .index
        )
        sample = df[df["user_id"].isin(top_users)]

        pivot = pd.crosstab(
            sample["user_id"],
            sample["rating_bucket"],
            values=sample["interaction_count"],
            aggfunc="sum",
        ).fillna(0)

        pivot.index = [uid[:10] + "..." for uid in pivot.index]

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".0f",
            cmap="YlOrRd",
            ax=ax,
            linewidths=0.5,
            cbar_kws={"label": "Interaction count"},
        )
        ax.set_xlabel("Rating bucket")
        ax.set_ylabel("User (truncated ID)")
        ax.set_title("Ratings Heatmap — Top 20 Users × Rating Bucket")
        fig.tight_layout()
        _save_figure(fig, output_dir, "10_ratings_heatmap.png")


def run_eda_plots(
    user_item: pd.DataFrame,
    catalog: pd.DataFrame,
    user_interactions: pd.DataFrame,
    sparsity_ratio: float,
    output_dir: Path,
) -> None:
    """Generate and save all EDA figures."""
    plot_user_activity_distribution(user_interactions, output_dir)
    plot_item_rating_distribution(catalog, output_dir)
    plot_interaction_sparsity(user_item, sparsity_ratio, output_dir)
    plot_temporal_patterns(user_item, output_dir)
    plot_category_distribution(catalog, output_dir)
    plot_price_distribution(catalog, output_dir)
    plot_top_users_bar(user_item, output_dir)
    plot_top_items_bar(user_item, output_dir)
    plot_implicit_score_distribution(user_item, output_dir)
    plot_ratings_heatmap(user_item, output_dir)


def main() -> int:
    setup_logging()
    paths = ProjectPaths()
    paths.make_all()
    figures_dir = paths.artifacts_figures

    logger.info("Starting EDA pipeline")
    print("=" * 60)
    print("HybridRecSys — Exploratory Data Analysis")
    print("=" * 60)
    print(
        f"Sampling vw_user_item: TOP {EDA_USER_ITEM_ROW_LIMIT:,} rows "
        "(full extract used by training scripts)"
    )

    try:
        with timer("load data from SQL views"):
            user_item = get_user_item_df(limit=EDA_USER_ITEM_ROW_LIMIT)
            catalog = get_product_catalog_df()
            user_interactions = get_user_interactions_df()
    except Exception as exc:
        logger.exception("Failed to extract data from SQL Server")
        print(f"ERROR: Data extraction failed: {exc}", file=sys.stderr)
        print("Ensure views are deployed and BULK INSERT has completed.", file=sys.stderr)
        return 1

    try:
        with timer("validate datasets"):
            sparsity_ratio = _validate_eda_inputs(user_item, catalog, user_interactions)
    except ValueError as exc:
        logger.exception("Pre-EDA validation failed")
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    summary = _build_summary_table(
        user_item, catalog, user_interactions, sparsity_ratio
    )
    print("\n--- Summary Statistics ---")
    print(summary.to_string(index=False))
    print("-" * 60)

    try:
        with timer("generate EDA plots"):
            run_eda_plots(
                user_item,
                catalog,
                user_interactions,
                sparsity_ratio,
                figures_dir,
            )
    except Exception as exc:
        logger.exception("EDA plotting failed")
        print(f"ERROR: Plot generation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Figures saved to: {figures_dir}")
    for name in FIGURE_NAMES:
        path = figures_dir / name
        status = "OK" if path.is_file() else "MISSING"
        print(f"  [{status}] {name}")
    print("=" * 60)
    logger.info("EDA pipeline completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
