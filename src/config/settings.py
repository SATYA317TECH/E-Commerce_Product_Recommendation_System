"""Load .env secrets and config.yaml — single entry point for all project settings."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")

# Project root: directory containing config/config.yaml
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_ENV_PATH = _PROJECT_ROOT / ".env"


class EnvSettings(BaseSettings):
    """Secrets and environment overrides loaded from .env."""

    model_config = SettingsConfigDict(
        env_file=_ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    DB_SERVER: str = "localhost"
    DB_NAME: str = "HybridRecSys"
    DB_USER: str = ""
    DB_PASSWORD: str = ""
    OPENAI_API_KEY: str = ""
    MLFLOW_TRACKING_URI: str = "file:./mlruns"


def _find_project_root() -> Path:
    return _PROJECT_ROOT


def _substitute_env_vars(obj: Any, env: dict[str, str]) -> Any:
    """Replace ${VAR} placeholders in YAML values with environment values."""
    if isinstance(obj, str):
        match = _ENV_PATTERN.fullmatch(obj.strip())
        if match:
            key = match.group(1)
            return env.get(key, obj)
        return _ENV_PATTERN.sub(
            lambda m: env.get(m.group(1), m.group(0)),
            obj,
        )
    if isinstance(obj, dict):
        return {k: _substitute_env_vars(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute_env_vars(item, env) for item in obj]
    return obj


def _load_yaml_config(config_path: Path, env: EnvSettings) -> dict[str, Any]:
    """Load config.yaml and resolve ${DB_*} placeholders from .env."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    env_map = {
        "DB_SERVER": env.DB_SERVER,
        "DB_NAME": env.DB_NAME,
        "DB_USER": env.DB_USER,
        "DB_PASSWORD": env.DB_PASSWORD,
        "OPENAI_API_KEY": env.OPENAI_API_KEY,
        "MLFLOW_TRACKING_URI": env.MLFLOW_TRACKING_URI,
    }
    return _substitute_env_vars(raw, env_map)


class Settings:
    """
    Typed facade over .env secrets and config.yaml sections.

    Access YAML sections via properties (database, paths, ingestion, …).
    Never read config.yaml directly outside this module.
    """

    def __init__(
        self,
        env: EnvSettings | None = None,
        config: dict[str, Any] | None = None,
        project_root: Path | None = None,
    ) -> None:
        self._project_root = project_root or _find_project_root()
        self._env = env or EnvSettings()
        self._config = config or _load_yaml_config(
            self._project_root / "config" / "config.yaml",
            self._env,
        )

    @property
    def project_root(self) -> Path:
        return self._project_root

    @property
    def env(self) -> EnvSettings:
        return self._env

    @property
    def database(self) -> dict[str, Any]:
        return self._config["database"]

    @property
    def paths(self) -> dict[str, Any]:
        return self._config["paths"]

    @property
    def ingestion(self) -> dict[str, Any]:
        return self._config["ingestion"]

    @property
    def features(self) -> dict[str, Any]:
        return self._config["features"]

    @property
    def collaborative(self) -> dict[str, Any]:
        return self._config["collaborative"]

    @property
    def content(self) -> dict[str, Any]:
        return self._config["content"]

    @property
    def hybrid(self) -> dict[str, Any]:
        return self._config["hybrid"]

    @property
    def evaluation(self) -> dict[str, Any]:
        return self._config["evaluation"]

    @property
    def api(self) -> dict[str, Any]:
        return self._config["api"]

    @property
    def monitoring(self) -> dict[str, Any]:
        return self._config["monitoring"]

    @property
    def llm(self) -> dict[str, Any]:
        return self._config["llm"]

    @property
    def raw_config(self) -> dict[str, Any]:
        """Full resolved YAML tree (read-only)."""
        return self._config

    @property
    def db_connection_string(self) -> str:
        """
        SQLAlchemy connection URL for pyodbc + MS SQL Server.

        Used by src/database/connection.py (Section 6).
        """
        db = self.database
        driver = quote_plus(db["driver"])
        user = quote_plus(db["user"])
        password = quote_plus(db["password"])
        server = db["server"]
        name = db["name"]
        trust = "yes" if db.get("trust_server_certificate", True) else "no"
        return (
            f"mssql+pyodbc://{user}:{password}@{server}/{name}"
            f"?driver={driver}&TrustServerCertificate={trust}"
        )

    @property
    def odbc_connection_string(self) -> str:
        """Native pyodbc connection string (for direct pyodbc use)."""
        db = self.database
        trust = "yes" if db.get("trust_server_certificate", True) else "no"
        return (
            f"DRIVER={{{db['driver']}}};"
            f"SERVER={db['server']};"
            f"DATABASE={db['name']};"
            f"UID={db['user']};"
            f"PWD={db['password']};"
            f"TrustServerCertificate={trust};"
        )

    def get(self, *keys: str, default: Any = None) -> Any:
        """Nested dict lookup: settings.get('collaborative', 'als', 'factors')."""
        node: Any = self._config
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def mlflow_tracking_uri(self) -> str:
        """Resolved MLflow URI (absolute when using file:./mlruns)."""
        uri = self._env.MLFLOW_TRACKING_URI
        if uri.startswith("file:"):
            path_part = uri.removeprefix("file:").lstrip("./")
            if path_part in (".", ""):
                return f"file:{(self._project_root / 'mlruns').as_posix()}"
            resolved = self._project_root / path_part
            return f"file:{resolved.resolve().as_posix()}"
        return uri


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton Settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings (useful in tests)."""
    get_settings.cache_clear()
