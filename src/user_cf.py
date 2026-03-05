"""
User-Based Collaborative Filtering
------------------------------------
Recommends items that users with similar taste have interacted with.

Algorithm:
  1. Build user-item interaction matrix (sparse)
  2. Compute cosine similarity between users
  3. For a target user, find top-K most similar users
  4. Aggregate their interactions as a weighted score
  5. Return highest-scoring unseen items
"""

import os
import pickle
import numpy as np
from scipy.sparse import csr_matrix


class UserCF:
    """
    User-Based Collaborative Filtering using cosine similarity.

    Parameters
    ----------
    n_neighbors : int
        Number of similar users to aggregate from.
    min_sim : float
        Minimum cosine similarity threshold to include a neighbour.
    """

    def __init__(self, n_neighbors: int = 30, min_sim: float = 0.05) -> None:
        self.n_neighbors = n_neighbors
        self.min_sim = min_sim

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, train_df, n_users: int, n_items: int) -> "UserCF":
        self.n_users = n_users
        self.n_items = n_items

        rows = train_df["user_id"].values
        cols = train_df["item_id"].values
        data = np.ones(len(rows), dtype=np.float32)

        self.user_item = csr_matrix(
            (data, (rows, cols)), shape=(n_users, n_items), dtype=np.float32
        )

        # Precompute user L2-norms for fast cosine similarity
        sq = self.user_item.multiply(self.user_item).sum(axis=1)
        self._norms = np.sqrt(np.asarray(sq).flatten()) + 1e-10

        print(f"[UserCF] Fitted on {n_users:,} users × {n_items:,} items")
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _similarities(self, user_id: int) -> np.ndarray:
        """Return cosine similarity of user_id vs all users (shape: n_users)."""
        u_vec = self.user_item[user_id]                              # (1, n_items)
        dots  = self.user_item.dot(u_vec.T).toarray().flatten()      # (n_users,)
        sims  = dots / (self._norms * self._norms[user_id])
        sims[user_id] = -1.0                                         # exclude self
        return sims

    def score_all(self, user_id: int) -> np.ndarray:
        """
        Return a relevance score for every item for the given user.
        Uses weighted sum of neighbour interactions.
        """
        sims = self._similarities(user_id)

        # Select top neighbours above threshold
        top_idx = np.argsort(sims)[-self.n_neighbors:][::-1]
        top_sims = sims[top_idx]
        mask = top_sims >= self.min_sim
        top_idx, top_sims = top_idx[mask], top_sims[mask]

        if len(top_idx) == 0:
            return np.zeros(self.n_items, dtype=np.float32)

        # Weighted sum: (K,) @ (K, n_items) → (n_items,)
        neighbour_matrix = self.user_item[top_idx]        # (K, n_items)
        scores = np.asarray(top_sims @ neighbour_matrix).flatten()
        return scores.astype(np.float32)

    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_items: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        scores = self.score_all(user_id)
        if exclude_items:
            for item in exclude_items:
                scores[item] = -np.inf
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(int(i), float(scores[i])) for i in top_idx]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)
        print(f"[UserCF] Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "UserCF":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        print(f"[UserCF] Loaded from {path}")
        return obj
