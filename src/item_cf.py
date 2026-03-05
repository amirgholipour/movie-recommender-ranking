"""
Item-Based Collaborative Filtering
-------------------------------------
Recommends items similar to those a user has already interacted with.

Algorithm:
  1. Build item-user interaction matrix (transpose of user-item)
  2. For a target user's liked items, compute cosine similarity to all items
  3. Aggregate similarity scores across liked items
  4. Return highest-scoring unseen items
"""

import os
import pickle
import numpy as np
from scipy.sparse import csr_matrix


class ItemCF:
    """
    Item-Based Collaborative Filtering using cosine similarity.

    Parameters
    ----------
    n_neighbors : int
        Number of most-similar items to consider per liked item.
    min_sim : float
        Minimum cosine similarity threshold.
    max_liked_items : int
        Maximum number of a user's liked items to use (cap for speed).
    """

    def __init__(
        self,
        n_neighbors: int = 30,
        min_sim: float = 0.05,
        max_liked_items: int = 50,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.min_sim = min_sim
        self.max_liked_items = max_liked_items

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, train_df, n_users: int, n_items: int) -> "ItemCF":
        self.n_users = n_users
        self.n_items = n_items

        rows = train_df["user_id"].values
        cols = train_df["item_id"].values
        data = np.ones(len(rows), dtype=np.float32)

        user_item = csr_matrix(
            (data, (rows, cols)), shape=(n_users, n_items), dtype=np.float32
        )
        self.item_user = user_item.T.tocsr()   # (n_items, n_users)
        self.user_item = user_item             # kept for score_all

        # Precompute item L2-norms
        sq = self.item_user.multiply(self.item_user).sum(axis=1)
        self._item_norms = np.sqrt(np.asarray(sq).flatten()) + 1e-10

        print(f"[ItemCF] Fitted on {n_items:,} items × {n_users:,} users")
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _item_similarity(self, item_id: int) -> np.ndarray:
        """Return cosine similarity of item_id vs all items."""
        i_vec = self.item_user[item_id]
        dots  = self.item_user.dot(i_vec.T).toarray().flatten()
        sims  = dots / (self._item_norms * self._item_norms[item_id])
        sims[item_id] = -1.0
        return sims

    def score_all(self, user_id: int) -> np.ndarray:
        """
        Aggregate item-item similarity scores over the user's liked items.
        """
        user_vec   = self.user_item[user_id].toarray().flatten()
        liked_items = np.where(user_vec > 0)[0]

        if len(liked_items) == 0:
            return np.zeros(self.n_items, dtype=np.float32)

        # Use a random subset if the user has very many interactions
        if len(liked_items) > self.max_liked_items:
            rng = np.random.default_rng(42)
            liked_items = rng.choice(liked_items, self.max_liked_items, replace=False)

        scores = np.zeros(self.n_items, dtype=np.float32)
        for item_id in liked_items:
            sims = self._item_similarity(item_id)
            # Threshold and add top neighbours only
            top_idx = np.argsort(sims)[-self.n_neighbors:]
            top_sims = sims[top_idx]
            valid = top_sims >= self.min_sim
            scores[top_idx[valid]] += top_sims[valid].astype(np.float32)

        return scores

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
        print(f"[ItemCF] Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "ItemCF":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        print(f"[ItemCF] Loaded from {path}")
        return obj
