"""
Model artifact persistence — pkl, PyTorch, numpy, and FAISS formats.

All default paths come from ProjectPaths (config.yaml).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np

from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pkl", ".pt", ".pth", ".npy", ".bin"}


def _format_size(num_bytes: int) -> str:
    """Human-readable file size."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.2f} KB"
    if num_bytes < 1024**3:
        return f"{num_bytes / 1024**2:.2f} MB"
    return f"{num_bytes / 1024**3:.2f} GB"


def _log_file_op(operation: str, path: Path) -> None:
    """Log save/load with resolved path and file size."""
    path = path.resolve()
    size_str = "N/A"
    if path.is_file():
        size_str = _format_size(path.stat().st_size)
    logger.info("%s %s (%s)", operation, path, size_str)


def _resolve_path(
    path: Path | str | None,
    default: Path,
) -> Path:
    """Resolve explicit path or fall back to ProjectPaths default."""
    if path is None:
        return default.resolve()
    return Path(path).resolve()


def _infer_extension(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported artifact extension '{suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return suffix


def save_model(
    model: Any,
    path: Path | str | None = None,
    *,
    paths: ProjectPaths | None = None,
) -> Path:
    """
    Save a model artifact (.pkl, .pt/.pth, .npy, or .bin).

    Format is inferred from the file extension. Parent directories are created.
    """
    project_paths = paths or ProjectPaths()
    target = _resolve_path(path, project_paths.artifacts_models / "model.pkl")
    target.parent.mkdir(parents=True, exist_ok=True)
    ext = _infer_extension(target)

    if ext == ".pkl":
        joblib.dump(model, target)
    elif ext in (".pt", ".pth"):
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorch is required to save .pt models") from exc
        torch.save(model, target)
    elif ext == ".npy":
        np.save(target, model)
    elif ext == ".bin":
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss-cpu is required to save .bin indices") from exc
        faiss.write_index(model, str(target))
    else:
        raise ValueError(f"Cannot save model with extension {ext}")

    _log_file_op("Saved model", target)
    return target


def load_model(
    path: Path | str,
    *,
    map_location: str | None = "cpu",
) -> Any:
    """
    Load a model artifact (.pkl, .pt/.pth, .npy, or .bin).

    Parameters
    ----------
    path:
        Path to the artifact file.
    map_location:
        Passed to ``torch.load`` for PyTorch checkpoints (default ``cpu``).
    """
    target = Path(path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Model artifact not found: {target}")

    ext = _infer_extension(target)

    if ext == ".pkl":
        obj = joblib.load(target)
    elif ext in (".pt", ".pth"):
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorch is required to load .pt models") from exc
        obj = torch.load(target, map_location=map_location, weights_only=False)
    elif ext == ".npy":
        obj = np.load(target, allow_pickle=False)
    elif ext == ".bin":
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss-cpu is required to load .bin indices") from exc
        obj = faiss.read_index(str(target))
    else:
        raise ValueError(f"Cannot load model with extension {ext}")

    _log_file_op("Loaded model", target)
    return obj


def save_embeddings(
    embeddings: np.ndarray,
    path: Path | str | None = None,
    *,
    paths: ProjectPaths | None = None,
) -> Path:
    """Save embedding matrix to .npy (default: data/features/product_embeddings.npy)."""
    project_paths = paths or ProjectPaths()
    target = _resolve_path(path, project_paths.product_embeddings)
    target.parent.mkdir(parents=True, exist_ok=True)

    array = np.asarray(embeddings)
    np.save(target, array)
    _log_file_op("Saved embeddings", target)
    return target


def load_embeddings(
    path: Path | str | None = None,
    *,
    paths: ProjectPaths | None = None,
) -> np.ndarray:
    """Load embedding matrix from .npy."""
    project_paths = paths or ProjectPaths()
    target = _resolve_path(path, project_paths.product_embeddings)

    if not target.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {target}")

    embeddings = np.load(target, allow_pickle=False)
    _log_file_op("Loaded embeddings", target)
    return embeddings


def save_faiss_index(
    index: Any,
    path: Path | str | None = None,
    *,
    paths: ProjectPaths | None = None,
) -> Path:
    """Save FAISS index to .bin (default: artifacts/faiss_index/product_index.bin)."""
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu is required to save FAISS indices") from exc

    project_paths = paths or ProjectPaths()
    target = _resolve_path(path, project_paths.faiss_index)
    target.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(target))
    _log_file_op("Saved FAISS index", target)
    return target


def load_faiss_index(
    path: Path | str | None = None,
    *,
    paths: ProjectPaths | None = None,
) -> Any:
    """Load FAISS index from .bin."""
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu is required to load FAISS indices") from exc

    project_paths = paths or ProjectPaths()
    target = _resolve_path(path, project_paths.faiss_index)

    if not target.is_file():
        raise FileNotFoundError(f"FAISS index not found: {target}")

    index = faiss.read_index(str(target))
    _log_file_op("Loaded FAISS index", target)
    return index


def get_artifact_kind(path: Path | str) -> Literal["pkl", "torch", "numpy", "faiss"]:
    """Return artifact kind from file extension."""
    ext = Path(path).suffix.lower()
    mapping = {
        ".pkl": "pkl",
        ".pt": "torch",
        ".pth": "torch",
        ".npy": "numpy",
        ".bin": "faiss",
    }
    if ext not in mapping:
        raise ValueError(f"Unknown artifact extension: {ext}")
    return mapping[ext]  # type: ignore[return-value]
