"""
MovieLens 100K Data Loader
Downloads and preprocesses the public MovieLens 100K dataset.
Source: https://grouplens.org/datasets/movielens/100k/
"""

import os
import io
import zipfile
import requests
import numpy as np
import pandas as pd

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_DIR = os.path.join(DATA_DIR, "ml-100k")


def download_movielens(force: bool = False) -> None:
    """Download and extract MovieLens 100K if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(RAW_DIR) and not force:
        print(f"[data] Dataset already at {RAW_DIR}")
        return

    print("[data] Downloading MovieLens 100K ...")
    response = requests.get(MOVIELENS_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(DATA_DIR)
    print(f"[data] Extracted to {RAW_DIR}")


def load_ratings(min_rating: float = 4.0) -> pd.DataFrame:
    """
    Load ratings and convert to implicit positive feedback.
    Ratings >= min_rating are treated as positive interactions.

    Returns DataFrame with columns: user_id, item_id (0-indexed).
    """
    download_movielens()
    path = os.path.join(RAW_DIR, "u.data")
    df = pd.read_csv(
        path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    df = df[df["rating"] >= min_rating][["user_id", "item_id"]].copy()

    # Remap to 0-indexed contiguous IDs
    df["user_id"] = df["user_id"] - 1   # original IDs are 1-based
    df["item_id"] = df["item_id"] - 1
    return df.drop_duplicates().reset_index(drop=True)


def load_movies() -> pd.DataFrame:
    """Load movie metadata (id, title, genres)."""
    download_movielens()
    path = os.path.join(RAW_DIR, "u.item")
    df = pd.read_csv(
        path,
        sep="|",
        encoding="latin-1",
        header=None,
        usecols=[0, 1],
        names=["item_id", "title"],
    )
    df["item_id"] = df["item_id"] - 1  # 0-indexed
    return df


def train_test_split(
    interactions: pd.DataFrame,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Leave-last-out split per user:
    holds out `test_ratio` fraction of each user's interactions as test set.
    """
    rng = np.random.default_rng(seed)
    train_rows, test_rows = [], []

    for _, group in interactions.groupby("user_id"):
        indices = group.index.tolist()
        rng.shuffle(indices)
        n_test = max(1, int(len(indices) * test_ratio))
        test_rows.extend(indices[:n_test])
        train_rows.extend(indices[n_test:])

    train_df = interactions.loc[train_rows].reset_index(drop=True)
    test_df = interactions.loc[test_rows].reset_index(drop=True)
    return train_df, test_df


def build_interaction_sets(
    train_df: pd.DataFrame,
) -> dict[int, set[int]]:
    """Return {user_id: set of item_ids} for fast lookup during training."""
    user_items: dict[int, set[int]] = {}
    for row in train_df.itertuples():
        user_items.setdefault(row.user_id, set()).add(row.item_id)
    return user_items
