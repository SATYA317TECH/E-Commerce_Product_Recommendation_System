"""
Neural Collaborative Filtering — two-tower embeddings fused via MLP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

from src.config.settings import get_settings
from src.monitoring.logger import get_logger
from src.utils.helpers import set_seed

logger = get_logger(__name__)

DEFAULT_EVAL_PAIR_BATCH_SIZE = 65_536
DEFAULT_EVAL_USER_CHUNK_SIZE = 256
DEFAULT_EVAL_ITEM_CHUNK_SIZE = 512


def _fast_top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the k highest scores (descending) without full-array sort."""
    n = scores.shape[0]
    k = min(max(k, 0), n)
    if k == 0:
        return np.array([], dtype=np.int64)
    if k >= n:
        return np.argsort(scores)[::-1]
    top = np.argpartition(scores, -k)[-k:]
    return top[np.argsort(scores[top])[::-1]]


class InteractionDataset(Dataset):
    """Positive user-item pairs for NCF training."""

    def __init__(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray,
        ratings: np.ndarray,
    ) -> None:
        self.user_indices = user_indices.astype(np.int64)
        self.item_indices = item_indices.astype(np.int64)
        self.ratings = ratings.astype(np.float32)

    def __len__(self) -> int:
        return len(self.user_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.user_indices[idx]),
            torch.tensor(self.item_indices[idx]),
            torch.tensor(self.ratings[idx]),
        )


class NCFNetwork(nn.Module):
    """
    Two-tower architecture: user embedding + item embedding → concat → MLP → score.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int,
        hidden_dims: list[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        layers: list[nn.Module] = []
        input_dim = embedding_dim * 2
        for hidden in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = hidden
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.01)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
    ) -> torch.Tensor:
        user_vec = self.user_embedding(user_idx)
        item_vec = self.item_embedding(item_idx)
        combined = torch.cat([user_vec, item_vec], dim=-1)
        return self.mlp(combined).squeeze(-1)


@dataclass
class NCFPrediction:
    """Score for a single user-item pair."""

    item_id: str
    score: float


class NCFModel:
    """
    Trainable NCF wrapper with sklearn encoders and PyTorch backbone.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        settings = get_settings()
        self.config = config or settings.collaborative["ncf"]
        self.network: NCFNetwork | None = None
        self.user_encoder: LabelEncoder | None = None
        self.item_encoder: LabelEncoder | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._n_users = 0
        self._n_items = 0
        self._user_id_to_idx: dict[str, int] = {}
        self._item_id_to_idx: dict[str, int] = {}
        self._item_ids_ordered: np.ndarray | None = None

    def _build_id_lookup_tables(self) -> None:
        """O(1) string id → index maps for batch inference."""
        if self.user_encoder is None or self.item_encoder is None:
            return
        self._user_id_to_idx = {
            str(c): int(i) for i, c in enumerate(self.user_encoder.classes_)
        }
        self._item_id_to_idx = {
            str(c): int(i) for i, c in enumerate(self.item_encoder.classes_)
        }
        self._item_ids_ordered = np.asarray(self.item_encoder.classes_, dtype=object)

    def _encode_interactions(
        self, interactions_df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.user_encoder is None or self.item_encoder is None:
            raise RuntimeError("Encoders are not initialized.")

        required = {"user_id", "item_id"}
        missing = required - set(interactions_df.columns)
        if missing:
            raise ValueError(f"interactions_df missing columns: {missing}")

        users = interactions_df["user_id"].astype(str)
        items = interactions_df["item_id"].astype(str)

        user_idx = self.user_encoder.transform(users)
        item_idx = self.item_encoder.transform(items)

        if "score" in interactions_df.columns:
            ratings = pd.to_numeric(interactions_df["score"], errors="coerce").fillna(1.0)
        elif "implicit_score" in interactions_df.columns:
            ratings = pd.to_numeric(
                interactions_df["implicit_score"], errors="coerce"
            ).fillna(1.0)
        elif "rating" in interactions_df.columns:
            ratings = pd.to_numeric(interactions_df["rating"], errors="coerce").fillna(1.0)
        else:
            ratings = pd.Series(np.ones(len(interactions_df)), dtype=float)

        ratings = pd.Series(np.ones(len(interactions_df), dtype=np.float32))
        return user_idx, item_idx, ratings.values.astype(np.float32)

    def _sample_negatives(
        self,
        user_idx: int,
        n_items: int,
        positive_item: int,
        n_neg: int,
        rng: np.random.Generator,
    ) -> list[int]:
        """Uniform negative item sampling excluding the positive."""
        negatives: list[int] = []
        attempts = 0
        max_attempts = n_neg * 10
        while len(negatives) < n_neg and attempts < max_attempts:
            candidate = int(rng.integers(0, n_items))
            if candidate != positive_item:
                negatives.append(candidate)
            attempts += 1
        return negatives

    def fit(self, interactions_df: pd.DataFrame) -> NCFModel:
        """
        Train NCF on user-item interaction pairs.

        Parameters
        ----------
        interactions_df:
            DataFrame with ``user_id``, ``item_id``, and optional ``score``/``rating``.
        """
        set_seed(int(self.config.get("random_state", 42)))

        users = interactions_df["user_id"].astype(str).unique()
        items = interactions_df["item_id"].astype(str).unique()

        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.user_encoder.fit(users)
        self.item_encoder.fit(items)

        self._n_users = len(self.user_encoder.classes_)
        self._n_items = len(self.item_encoder.classes_)
        self._build_id_lookup_tables()

        embedding_dim = int(self.config.get("embedding_dim", 64))
        hidden_dims = [int(h) for h in self.config.get("hidden_dims", [128, 64, 32])]
        dropout = float(self.config.get("dropout", 0.2))
        learning_rate = float(self.config.get("learning_rate", 0.001))
        batch_size = int(self.config.get("batch_size", 1024))
        epochs = int(self.config.get("epochs", 10))
        negative_samples = int(self.config.get("negative_samples", 4))

        self.network = NCFNetwork(
            n_users=self._n_users,
            n_items=self._n_items,
            embedding_dim=embedding_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        ).to(self.device)

        user_idx, item_idx, ratings = self._encode_interactions(interactions_df)
        dataset = InteractionDataset(user_idx, item_idx, ratings)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        rng = np.random.default_rng(int(self.config.get("random_state", 42)))

        logger.info(
            "Training NCF (users=%s, items=%s, epochs=%s, device=%s)",
            self._n_users,
            self._n_items,
            epochs,
            self.device,
        )

        self.network.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            for batch_users, batch_items, batch_ratings in loader:
                batch_users = batch_users.to(self.device)
                batch_items = batch_items.to(self.device)
                batch_ratings = batch_ratings.to(self.device)

                pos_scores = self.network(batch_users, batch_items)

                neg_users_list: list[int] = []
                neg_items_list: list[int] = []
                for u_idx, i_idx in zip(
                    batch_users.cpu().numpy(), batch_items.cpu().numpy()
                ):
                    negs = self._sample_negatives(
                        int(u_idx), self._n_items, int(i_idx), negative_samples, rng
                    )
                    neg_users_list.extend([int(u_idx)] * len(negs))
                    neg_items_list.extend(negs)

                if neg_users_list:
                    neg_users = torch.tensor(neg_users_list, device=self.device)
                    neg_items = torch.tensor(neg_items_list, device=self.device)
                    neg_scores = self.network(neg_users, neg_items)

                    pos_labels = torch.ones_like(pos_scores)
                    neg_labels = torch.zeros_like(neg_scores)
                    loss = criterion(pos_scores, pos_labels) + criterion(
                        neg_scores, neg_labels
                    )
                else:
                    loss = criterion(pos_scores, batch_ratings)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            logger.info("NCF epoch %s/%s loss=%.4f", epoch + 1, epochs, avg_loss)

        self.network.eval()
        logger.info("NCF training complete")
        return self

    def _user_index(self, user_id: str) -> int | None:
        if self.user_encoder is None:
            raise RuntimeError("NCFModel is not fitted.")
        idx = self._user_id_to_idx.get(str(user_id))
        if idx is None:
            logger.warning("Unknown user_id for NCF predict: %s", user_id)
        return idx

    @torch.no_grad()
    def _score_matrix_from_indices(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray | None = None,
        *,
        pair_batch_size: int = DEFAULT_EVAL_PAIR_BATCH_SIZE,
        user_chunk_size: int = DEFAULT_EVAL_USER_CHUNK_SIZE,
        item_chunk_size: int = DEFAULT_EVAL_ITEM_CHUNK_SIZE,
    ) -> np.ndarray:
        """
        Batched forward passes for all (user, item) pairs in chunks.

        Returns
        -------
        ndarray
            Shape ``(len(user_indices), len(item_indices))`` with sigmoid scores.
        """
        if self.network is None:
            raise RuntimeError("NCFModel is not fitted.")

        if item_indices is None:
            item_indices = np.arange(self._n_items, dtype=np.int64)

        n_users = len(user_indices)
        n_items = len(item_indices)
        scores = np.empty((n_users, n_items), dtype=np.float32)

        self.network.eval()
        for u_start in range(0, n_users, user_chunk_size):
            u_batch = user_indices[u_start : u_start + user_chunk_size]
            batch_rows = len(u_batch)
            row_offset = u_start

            for i_start in range(0, n_items, item_chunk_size):
                i_batch = item_indices[i_start : i_start + item_chunk_size]
                n_chunk_items = len(i_batch)
                col_offset = i_start

                users = np.repeat(u_batch, n_chunk_items)
                items = np.tile(i_batch, batch_rows)
                chunk_scores = np.empty(len(users), dtype=np.float32)

                for p_start in range(0, len(users), pair_batch_size):
                    p_end = min(p_start + pair_batch_size, len(users))
                    users_t = torch.from_numpy(users[p_start:p_end]).to(self.device)
                    items_t = torch.from_numpy(items[p_start:p_end]).to(self.device)
                    logits = self.network(users_t, items_t)
                    chunk_scores[p_start:p_end] = (
                        torch.sigmoid(logits).cpu().numpy().astype(np.float32)
                    )

                scores[
                    row_offset : row_offset + batch_rows,
                    col_offset : col_offset + n_chunk_items,
                ] = chunk_scores.reshape(batch_rows, n_chunk_items)

        return scores

    def predict(self, user_id: str, item_ids: list[str]) -> list[NCFPrediction]:
        """
        Predict scores for a user over a list of candidate item ids.
        """
        if self.network is None or self.item_encoder is None:
            raise RuntimeError("NCFModel is not fitted.")

        user_idx = self._user_index(user_id)
        if user_idx is None:
            return []

        item_indices: list[int] = []
        known_items: list[str] = []
        for item_id in item_ids:
            idx = self._item_id_to_idx.get(str(item_id))
            if idx is not None:
                known_items.append(str(item_id))
                item_indices.append(idx)

        if not known_items:
            return []

        item_arr = np.asarray(item_indices, dtype=np.int64)
        matrix = self._score_matrix_from_indices(
            np.array([user_idx], dtype=np.int64),
            item_arr,
            user_chunk_size=1,
            item_chunk_size=max(len(item_arr), 1),
        )
        row_scores = matrix[0]

        return [
            NCFPrediction(item_id=iid, score=float(score))
            for iid, score in zip(known_items, row_scores)
        ]

    def recommend(self, user_id: str, top_k: int = 10) -> list[str]:
        """
        Recommend top-k items for a user by scoring all known items.
        """
        batch = self.recommend_batch([user_id], top_k=top_k)
        return batch[0] if batch else []

    def recommend_batch(
        self,
        user_ids: Sequence[str],
        top_k: int = 10,
        *,
        pair_batch_size: int = DEFAULT_EVAL_PAIR_BATCH_SIZE,
        user_chunk_size: int = DEFAULT_EVAL_USER_CHUNK_SIZE,
        item_chunk_size: int = DEFAULT_EVAL_ITEM_CHUNK_SIZE,
    ) -> list[list[str]]:
        """
        Top-k recommendations for many users via batched inference.

        Output list aligns with ``user_ids`` (empty list when user is unknown).
        """
        if self._item_ids_ordered is None:
            raise RuntimeError("NCFModel is not fitted.")

        encoded_users: list[int] = []
        unique_to_row: dict[int, int] = {}
        request_row_indices: list[int | None] = []

        for user_id in user_ids:
            idx = self._user_id_to_idx.get(str(user_id))
            if idx is None:
                request_row_indices.append(None)
                continue
            if idx not in unique_to_row:
                unique_to_row[idx] = len(encoded_users)
                encoded_users.append(idx)
            request_row_indices.append(unique_to_row[idx])

        if not encoded_users:
            return [[] for _ in user_ids]

        user_indices = np.asarray(encoded_users, dtype=np.int64)
        score_matrix = self._score_matrix_from_indices(
            user_indices,
            pair_batch_size=pair_batch_size,
            user_chunk_size=user_chunk_size,
            item_chunk_size=item_chunk_size,
        )

        item_ids_ordered = self._item_ids_ordered
        per_encoded_row: list[list[str]] = []
        for row in score_matrix:
            top_idx = _fast_top_k_indices(row, top_k)
            per_encoded_row.append(item_ids_ordered[top_idx].tolist())

        results: list[list[str]] = []
        for row_idx in request_row_indices:
            if row_idx is None:
                results.append([])
            else:
                results.append(per_encoded_row[row_idx])
        return results

    def state_dict_bundle(self) -> dict[str, Any]:
        """Serializable checkpoint for save_load."""
        if self.network is None:
            raise RuntimeError("NCFModel is not fitted.")
        return {
            "state_dict": self.network.state_dict(),
            "config": self.config,
            "n_users": self._n_users,
            "n_items": self._n_items,
            "user_classes": self.user_encoder.classes_.tolist()
            if self.user_encoder
            else [],
            "item_classes": self.item_encoder.classes_.tolist()
            if self.item_encoder
            else [],
        }

    def load_state_dict_bundle(self, bundle: dict[str, Any]) -> None:
        """Restore model from a saved checkpoint bundle."""
        self.config = bundle["config"]
        self._n_users = int(bundle["n_users"])
        self._n_items = int(bundle["n_items"])

        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.user_encoder.classes_ = np.array(bundle["user_classes"])
        self.item_encoder.classes_ = np.array(bundle["item_classes"])

        embedding_dim = int(self.config.get("embedding_dim", 64))
        hidden_dims = [int(h) for h in self.config.get("hidden_dims", [128, 64, 32])]
        dropout = float(self.config.get("dropout", 0.2))

        self.network = NCFNetwork(
            n_users=self._n_users,
            n_items=self._n_items,
            embedding_dim=embedding_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        ).to(self.device)
        self.network.load_state_dict(bundle["state_dict"])
        self.network.eval()
        self._build_id_lookup_tables()
