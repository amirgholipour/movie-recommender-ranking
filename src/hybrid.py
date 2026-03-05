"""
Hybrid Recommender System
--------------------------
Combines BPR (ranking model), User-Based CF, and Item-Based CF via
a weighted ensemble with min-max score normalisation.

The hybrid approach captures:
  - BPR:     Global preference patterns via latent factor ranking
  - UserCF:  Neighbourhood-based social signal ("users like you liked…")
  - ItemCF:  Content-signal ("because you liked X, you may like Y")

Fusion strategy: weighted linear combination of normalised scores.
"""

import os
import json
import numpy as np
import pickle


class HybridRecommender:
    """
    Weighted ensemble of BPR + UserCF + ItemCF.

    Parameters
    ----------
    bpr_weight : float
        Weight for BPR ranking model scores.
    user_cf_weight : float
        Weight for User-Based CF scores.
    item_cf_weight : float
        Weight for Item-Based CF scores.

    Weights are automatically re-normalised to sum to 1.
    """

    def __init__(
        self,
        bpr_weight: float = 0.50,
        user_cf_weight: float = 0.25,
        item_cf_weight: float = 0.25,
    ) -> None:
        total = bpr_weight + user_cf_weight + item_cf_weight
        if total <= 0:
            raise ValueError("At least one weight must be positive")
        self.bpr_weight      = bpr_weight / total
        self.user_cf_weight  = user_cf_weight / total
        self.item_cf_weight  = item_cf_weight / total

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def set_models(self, bpr_model, user_cf, item_cf) -> "HybridRecommender":
        self.bpr     = bpr_model
        self.user_cf = user_cf
        self.item_cf = item_cf
        self.n_users = bpr_model.n_users
        self.n_items = bpr_model.n_items
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _minmax(scores: np.ndarray) -> np.ndarray:
        """Normalise an array to [0, 1]; return zeros if flat."""
        mn, mx = scores.min(), scores.max()
        if mx - mn < 1e-10:
            return np.zeros_like(scores)
        return (scores - mn) / (mx - mn)

    def score_all(self, user_id: int) -> np.ndarray:
        """
        Compute ensemble score for every item for a given user.

        Returns
        -------
        np.ndarray of shape (n_items,) — higher means more relevant.
        """
        bpr_s  = self._minmax(self.bpr.score_all(user_id))
        ucf_s  = self._minmax(self.user_cf.score_all(user_id))
        icf_s  = self._minmax(self.item_cf.score_all(user_id))
        return (
            self.bpr_weight     * bpr_s
            + self.user_cf_weight * ucf_s
            + self.item_cf_weight * icf_s
        )

    def score_breakdown(self, user_id: int) -> dict[str, np.ndarray]:
        """Return individual normalised component scores for analysis."""
        return {
            "bpr":     self._minmax(self.bpr.score_all(user_id)),
            "user_cf": self._minmax(self.user_cf.score_all(user_id)),
            "item_cf": self._minmax(self.item_cf.score_all(user_id)),
            "hybrid":  self.score_all(user_id),
        }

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
    # Weight tuning helpers
    # ------------------------------------------------------------------

    def update_weights(
        self,
        bpr_weight: float,
        user_cf_weight: float,
        item_cf_weight: float,
    ) -> None:
        total = bpr_weight + user_cf_weight + item_cf_weight
        self.bpr_weight     = bpr_weight / total
        self.user_cf_weight = user_cf_weight / total
        self.item_cf_weight = item_cf_weight / total

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_weights(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        weights = {
            "bpr_weight":     self.bpr_weight,
            "user_cf_weight": self.user_cf_weight,
            "item_cf_weight": self.item_cf_weight,
        }
        with open(path, "w") as f:
            json.dump(weights, f, indent=2)
        print(f"[Hybrid] Weights saved to {path}")

    @classmethod
    def load_weights(cls, path: str) -> "HybridRecommender":
        with open(path) as f:
            w = json.load(f)
        return cls(
            bpr_weight=w["bpr_weight"],
            user_cf_weight=w["user_cf_weight"],
            item_cf_weight=w["item_cf_weight"],
        )
