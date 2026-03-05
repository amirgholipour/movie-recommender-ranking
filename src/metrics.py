"""
Ranking evaluation metrics:
  - Precision@K
  - Recall@K
  - NDCG@K
  - Hit Rate@K
"""

import numpy as np


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of top-K recommendations that are relevant."""
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of relevant items retrieved in top-K."""
    if not relevant:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """
    Normalised Discounted Cumulative Gain at K.
    Binary relevance: 1 if item is relevant, 0 otherwise.
    """
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(rank + 1)

    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """1 if at least one relevant item appears in top-K, else 0."""
    return float(any(item in relevant for item in recommended[:k]))


def evaluate(
    model,
    test_df,
    train_user_items: dict[int, set[int]],
    k: int = 10,
) -> dict[str, float]:
    """
    Compute mean ranking metrics over all test users.

    Parameters
    ----------
    model : BPRModel
    test_df : pd.DataFrame  columns: user_id, item_id
    train_user_items : dict[int, set[int]]
        Training interactions to exclude from recommendations.
    k : int
        Cut-off rank.

    Returns
    -------
    dict with keys: precision, recall, ndcg, hit_rate
    """
    # Build test relevant sets per user
    test_user_items: dict[int, set[int]] = {}
    for row in test_df.itertuples():
        test_user_items.setdefault(row.user_id, set()).add(row.item_id)

    metrics = {"precision": [], "recall": [], "ndcg": [], "hit_rate": []}

    for user_id, relevant in test_user_items.items():
        exclude = train_user_items.get(user_id, set())
        recs = model.recommend(user_id, top_k=k, exclude_items=exclude)
        rec_items = [item for item, _ in recs]

        metrics["precision"].append(precision_at_k(rec_items, relevant, k))
        metrics["recall"].append(recall_at_k(rec_items, relevant, k))
        metrics["ndcg"].append(ndcg_at_k(rec_items, relevant, k))
        metrics["hit_rate"].append(hit_rate_at_k(rec_items, relevant, k))

    return {key: float(np.mean(vals)) for key, vals in metrics.items()}
