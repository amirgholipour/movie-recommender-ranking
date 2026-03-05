"""
Bayesian Personalized Ranking (BPR) Matrix Factorization
---------------------------------------------------------
Reference: Rendle et al., "BPR: Bayesian Personalized Ranking from Implicit Feedback" (UAI 2009)

BPR is a pairwise ranking model:
  For each triplet (u, i, j) where user u interacted with i but not j,
  we maximize:  P(u prefers i > j) = sigmoid(score(u,i) - score(u,j))

  score(u, i) = U[u] · V[i] + b[i]
"""

import numpy as np
import pickle
import os


class BPRModel:
    """
    Matrix Factorization trained with BPR (Bayesian Personalized Ranking) loss.

    Parameters
    ----------
    n_users : int
        Total number of users.
    n_items : int
        Total number of items.
    n_factors : int
        Embedding dimensionality (latent factors).
    lr : float
        Learning rate for SGD.
    reg : float
        L2 regularisation coefficient.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 64,
        lr: float = 0.01,
        reg: float = 0.001,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.rng = np.random.default_rng(seed)

        # Xavier initialisation
        scale = 1.0 / np.sqrt(n_factors)
        self.U = self.rng.normal(0, scale, (n_users, n_factors))  # user embeddings
        self.V = self.rng.normal(0, scale, (n_items, n_factors))  # item embeddings
        self.b = np.zeros(n_items)                                  # item biases

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(self, user_id: int, item_ids: np.ndarray) -> np.ndarray:
        """Predict ranking scores for a user over an array of item IDs."""
        return self.U[user_id] @ self.V[item_ids].T + self.b[item_ids]

    def score_all(self, user_id: int) -> np.ndarray:
        """Return scores for a user over all items."""
        return self.U[user_id] @ self.V.T + self.b

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _sample_triplet(
        self, user_items: dict[int, set[int]], users: list[int]
    ) -> tuple[int, int, int]:
        """Sample a (user, positive_item, negative_item) triplet."""
        while True:
            u = users[self.rng.integers(len(users))]
            pos_items = list(user_items[u])
            if not pos_items:
                continue
            i = pos_items[self.rng.integers(len(pos_items))]
            j = self.rng.integers(self.n_items)
            if j not in user_items[u]:
                return u, i, j

    def _bpr_update(self, u: int, i: int, j: int) -> float:
        """
        Perform one SGD step for triplet (u, i, j) using BPR loss.
        Returns the log-sigmoid(x_uij) value for AUC monitoring.
        """
        x_uij = (self.U[u] @ (self.V[i] - self.V[j])) + (self.b[i] - self.b[j])
        sigmoid_neg = 1.0 / (1.0 + np.exp(x_uij))  # d/dx [-log sigmoid(x)] = -sigmoid(-x)

        # Gradients
        grad_u = sigmoid_neg * (self.V[i] - self.V[j]) - self.reg * self.U[u]
        grad_vi = sigmoid_neg * self.U[u] - self.reg * self.V[i]
        grad_vj = -sigmoid_neg * self.U[u] - self.reg * self.V[j]
        grad_bi = sigmoid_neg - self.reg * self.b[i]
        grad_bj = -sigmoid_neg - self.reg * self.b[j]

        self.U[u] += self.lr * grad_u
        self.V[i] += self.lr * grad_vi
        self.V[j] += self.lr * grad_vj
        self.b[i] += self.lr * grad_bi
        self.b[j] += self.lr * grad_bj

        return np.log(1.0 / (1.0 + np.exp(-x_uij)) + 1e-10)

    def fit(
        self,
        user_items: dict[int, set[int]],
        n_epochs: int = 20,
        n_samples_per_epoch: int = 100_000,
        verbose: bool = True,
    ) -> list[float]:
        """
        Train the model using stochastic gradient descent with BPR loss.

        Parameters
        ----------
        user_items : dict[int, set[int]]
            Mapping {user_id: set of positive item_ids}.
        n_epochs : int
            Number of training epochs.
        n_samples_per_epoch : int
            Number of triplet samples drawn per epoch.
        verbose : bool
            Print per-epoch loss.

        Returns
        -------
        list of float
            Average BPR log-likelihood per epoch (higher = better).
        """
        users = [u for u, items in user_items.items() if items]
        epoch_losses = []

        for epoch in range(1, n_epochs + 1):
            total_log_lik = 0.0
            for _ in range(n_samples_per_epoch):
                u, i, j = self._sample_triplet(user_items, users)
                total_log_lik += self._bpr_update(u, i, j)

            avg_loss = total_log_lik / n_samples_per_epoch
            epoch_losses.append(avg_loss)
            if verbose:
                print(f"  Epoch {epoch:>3}/{n_epochs}  BPR log-likelihood: {avg_loss:.4f}")

        return epoch_losses

    # ------------------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_items: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """
        Return top-K recommended items for a user, sorted by ranking score.

        Parameters
        ----------
        user_id : int
            Target user.
        top_k : int
            Number of items to return.
        exclude_items : set[int] | None
            Items to exclude (e.g., already interacted with).

        Returns
        -------
        list of (item_id, score) tuples, highest score first.
        """
        scores = self.score_all(user_id)

        if exclude_items:
            for item in exclude_items:
                scores[item] = -np.inf

        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)
        print(f"[model] Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "BPRModel":
        with open(path, "rb") as f:
            state = pickle.load(f)
        model = cls.__new__(cls)
        model.__dict__.update(state)
        print(f"[model] Loaded from {path}")
        return model
