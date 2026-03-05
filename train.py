"""
Training script for the BPR Movie Recommender.

Usage:
    python train.py [--factors 64] [--epochs 20] [--lr 0.01] [--reg 0.001] [--topk 10]
"""

import argparse
import json
import os
import time

import numpy as np

from src.data_loader import load_ratings, train_test_split, build_interaction_sets
from src.bpr_model import BPRModel
from src.metrics import evaluate

MODEL_PATH = os.path.join("models", "bpr_model.pkl")
STATS_PATH = os.path.join("models", "stats.json")


def parse_args():
    p = argparse.ArgumentParser(description="Train BPR Recommender on MovieLens 100K")
    p.add_argument("--factors", type=int, default=64, help="Number of latent factors")
    p.add_argument("--epochs", type=int, default=20, help="Training epochs")
    p.add_argument("--samples", type=int, default=100_000, help="Triplet samples per epoch")
    p.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    p.add_argument("--reg", type=float, default=0.001, help="L2 regularisation")
    p.add_argument("--topk", type=int, default=10, help="K for evaluation metrics")
    p.add_argument("--min-rating", type=float, default=4.0,
                   help="Minimum rating to treat as positive interaction")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  BPR Movie Recommender — Training")
    print("=" * 60)
    print(f"  Factors:    {args.factors}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  LR:         {args.lr}")
    print(f"  Reg:        {args.reg}")
    print(f"  Samples/ep: {args.samples:,}")
    print(f"  Top-K:      {args.topk}")
    print()

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("[1/4] Loading MovieLens 100K ...")
    interactions = load_ratings(min_rating=args.min_rating)
    n_users = interactions["user_id"].max() + 1
    n_items = interactions["item_id"].max() + 1
    print(f"      Users: {n_users:,}  Items: {n_items:,}  Interactions: {len(interactions):,}")

    # ------------------------------------------------------------------
    # 2. Split data
    # ------------------------------------------------------------------
    print("[2/4] Splitting train / test ...")
    train_df, test_df = train_test_split(interactions, test_ratio=0.2)
    train_user_items = build_interaction_sets(train_df)
    print(f"      Train: {len(train_df):,}  Test: {len(test_df):,}")

    # ------------------------------------------------------------------
    # 3. Train
    # ------------------------------------------------------------------
    print("[3/4] Training BPR model ...")
    model = BPRModel(
        n_users=n_users,
        n_items=n_items,
        n_factors=args.factors,
        lr=args.lr,
        reg=args.reg,
    )

    t0 = time.time()
    losses = model.fit(
        train_user_items,
        n_epochs=args.epochs,
        n_samples_per_epoch=args.samples,
    )
    elapsed = time.time() - t0
    print(f"      Training finished in {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # 4. Evaluate
    # ------------------------------------------------------------------
    print(f"[4/4] Evaluating @ K={args.topk} ...")
    results = evaluate(model, test_df, train_user_items, k=args.topk)
    print()
    print("  Results:")
    for metric, value in results.items():
        print(f"    {metric:>12}@{args.topk}: {value:.4f}")

    # ------------------------------------------------------------------
    # Save model + stats
    # ------------------------------------------------------------------
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)

    stats = {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "n_interactions": len(interactions),
        "hyperparams": {
            "n_factors": args.factors,
            "n_epochs": args.epochs,
            "lr": args.lr,
            "reg": args.reg,
            "min_rating": args.min_rating,
        },
        "metrics": {f"{k}@{args.topk}": v for k, v in results.items()},
        "training_losses": losses,
    }
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[done] Stats saved to {STATS_PATH}")


if __name__ == "__main__":
    main()
