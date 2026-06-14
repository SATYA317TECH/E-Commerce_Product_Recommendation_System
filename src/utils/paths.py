"""Filesystem paths — single source of truth; pathlib only."""

from __future__ import annotations

from pathlib import Path

from src.config.settings import Settings, get_settings


def _resolve(root: Path, relative: str | Path) -> Path:
    path = Path(relative)
    if path.is_absolute():
        return path
    return (root / path).resolve()


class ProjectPaths:
    """
    All project paths as pathlib.Path objects.

    Initialized from config.yaml via get_settings(). Never hardcode paths elsewhere.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        root = settings.project_root
        cfg = settings.paths

        self.root: Path = root.resolve()
        self.config_main: Path = _resolve(root, cfg["config"]["main"])
        self.config_logging: Path = _resolve(root, cfg["config"]["logging"])

        # data/
        data = cfg["data"]
        self.data_raw: Path = _resolve(root, data["raw"])
        self.data_csv_temp: Path = _resolve(root, data["csv_temp"])
        self.data_processed: Path = _resolve(root, data["processed"])
        self.data_features: Path = _resolve(root, data["features"])
        self.reviews_gz: Path = _resolve(root, data["reviews_gz"])
        self.metadata_gz: Path = _resolve(root, data["metadata_gz"])
        self.interactions_csv: Path = _resolve(root, data["interactions_csv"])
        self.items_csv: Path = _resolve(root, data["items_csv"])

        # sql/
        sql = cfg["sql"]
        self.sql_root: Path = _resolve(root, sql["root"])
        self.sql_schema: Path = _resolve(root, sql["schema"])
        self.sql_indexes: Path = _resolve(root, sql["indexes"])
        self.sql_ingest_bulk: Path = _resolve(root, sql["ingest_bulk"])
        self.sql_view_user_item: Path = _resolve(root, sql["views"]["user_item"])
        self.sql_view_product_catalog: Path = _resolve(
            root, sql["views"]["product_catalog"]
        )
        self.sql_view_user_interactions: Path = _resolve(
            root, sql["views"]["user_interactions"]
        )
        self.sql_proc_get_user_history: Path = _resolve(
            root, sql["procedures"]["get_user_history"]
        )
        self.sql_proc_log_recommendation: Path = _resolve(
            root, sql["procedures"]["log_recommendation"]
        )
        self.sql_proc_log_model_metric: Path = _resolve(
            root, sql["procedures"]["log_model_metric"]
        )
        self.sql_query_sample: Path = _resolve(root, sql["queries"]["sample"])
        self.sql_query_powerbi: Path = _resolve(root, sql["queries"]["powerbi"])
        self.sql_query_monitoring_recommendation_log: Path = _resolve(
            root, sql["queries"]["monitoring_recommendation_log"]
        )
        self.sql_query_monitoring_daily_ctr: Path = _resolve(
            root, sql["queries"]["monitoring_daily_ctr"]
        )
        self.sql_query_monitoring_weekly_ndcg: Path = _resolve(
            root, sql["queries"]["monitoring_weekly_ndcg"]
        )
        self.sql_query_monitoring_coverage: Path = _resolve(
            root, sql["queries"]["monitoring_coverage"]
        )
        self.sql_query_monitoring_interactions_window: Path = _resolve(
            root, sql["queries"]["monitoring_interactions_window"]
        )

        # artifacts/
        artifacts = cfg["artifacts"]
        self.artifacts_root: Path = _resolve(root, artifacts["root"])
        self.artifacts_models: Path = _resolve(root, artifacts["models"])
        self.artifacts_faiss_index: Path = _resolve(root, artifacts["faiss_index"])
        self.artifacts_embeddings: Path = _resolve(root, artifacts["embeddings"])
        self.artifacts_figures: Path = _resolve(root, artifacts["figures"])
        self.artifacts_metrics: Path = _resolve(root, artifacts["metrics"])
        self.artifacts_tmp: Path = _resolve(root, artifacts["tmp"])
        self.artifacts_deployment: Path = _resolve(root, artifacts["deployment"])

        # feature outputs (from features section)
        feat = settings.features
        self.tfidf_matrix: Path = _resolve(root, feat["tfidf"]["output_file"])
        self.tfidf_vectorizer: Path = _resolve(root, feat["tfidf"]["vectorizer_file"])
        self.product_embeddings: Path = _resolve(root, feat["embeddings"]["output_file"])
        self.embedding_item_ids: Path = _resolve(
            root, feat["embeddings"]["item_id_map_file"]
        )
        self.user_behavior: Path = _resolve(root, feat["behavior"]["user_behavior_file"])
        self.category_affinity: Path = _resolve(
            root, feat["behavior"]["category_affinity_file"]
        )
        self.user_item_matrix: Path = _resolve(root, feat["user_item_matrix_file"])

        # model artifacts
        collab = settings.collaborative
        self.als_model: Path = _resolve(root, collab["als"]["artifact_file"])
        self.ncf_model: Path = _resolve(root, collab["ncf"]["artifact_file"])

        content = settings.content
        self.faiss_index: Path = _resolve(root, content["faiss"]["artifact_file"])
        self.faiss_id_map: Path = _resolve(root, content["faiss"]["id_map_file"])

        self.hybrid_config: Path = _resolve(
            root, settings.hybrid["artifact_file"]
        )

        # evaluation / monitoring outputs
        eval_out = settings.evaluation["output"]
        self.metrics_json: Path = _resolve(root, eval_out["metrics_json"])
        self.comparison_csv: Path = _resolve(root, eval_out["comparison_csv"])
        self.drift_report: Path = _resolve(root, eval_out["drift_report"])
        self.drift_report_html: Path = self.artifacts_metrics / "drift_report.html"

        monitor = settings.monitoring
        self.drift_reference_dataset: Path = _resolve(
            root, monitor["drift"]["reference_dataset"]
        )
        self.retrain_pipeline_script: Path = _resolve(
            root, monitor["retrain"]["pipeline_script"]
        )

        # top-level dirs
        self.logs: Path = _resolve(root, cfg["logs"])
        self.mlruns: Path = _resolve(root, cfg["mlruns"])
        self.src: Path = _resolve(root, cfg["src"])
        self.scripts: Path = _resolve(root, cfg["scripts"])
        self.ui: Path = _resolve(root, cfg["ui"])
        self.tests: Path = _resolve(root, cfg["tests"])
        self.docker: Path = _resolve(root, cfg["docker"])
        self.docs: Path = _resolve(root, cfg["docs"])

        # SSMS bulk insert directory (may be absolute on Windows)
        bulk = settings.database.get("bulk_insert_dir", "")
        self.bulk_insert_dir: Path = Path(bulk) if bulk else self.data_csv_temp

        # log files
        log_cfg = monitor["logging"]
        self.app_log: Path = _resolve(root, log_cfg["app_log"])
        self.error_log: Path = _resolve(root, log_cfg["error_log"])

    @classmethod
    def make_all(cls, settings: Settings | None = None) -> list[Path]:
        """
        Create every directory required by the pipeline.

        Returns the list of directories that were created (or already existed).
        """
        paths = cls(settings)
        directories = [
            paths.data_raw,
            paths.data_csv_temp,
            paths.data_processed,
            paths.data_features,
            paths.artifacts_root,
            paths.artifacts_models,
            paths.artifacts_faiss_index,
            paths.artifacts_embeddings,
            paths.artifacts_figures,
            paths.artifacts_metrics,
            paths.artifacts_tmp,
            paths.artifacts_deployment,
            paths.logs,
            paths.mlruns,
            paths.bulk_insert_dir,
        ]
        created: list[Path] = []
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            created.append(directory)
        return created

    def all_directories(self) -> list[Path]:
        """All managed directories (for introspection and tests)."""
        return [
            self.data_raw,
            self.data_csv_temp,
            self.data_processed,
            self.data_features,
            self.artifacts_root,
            self.artifacts_models,
            self.artifacts_faiss_index,
            self.artifacts_embeddings,
            self.artifacts_figures,
            self.artifacts_metrics,
            self.artifacts_tmp,
            self.artifacts_deployment,
            self.logs,
            self.mlruns,
            self.bulk_insert_dir,
        ]
