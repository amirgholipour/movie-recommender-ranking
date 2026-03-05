"""
Training script — Enterprise Movie Recommender
================================================
Trains all four models: BPR, UserCF, ItemCF, and Hybrid ensemble.
Evaluates each model, logs metrics to the MLOps monitor, and checks for drift.

Usage:
    python train.py [options]

Options:
    --factors INT      BPR latent factors          (default: 64)
    --epochs  INT      BPR training epochs          (default: 20)
    --lr      FLOAT    BPR learning rate            (default: 0.01)
    --reg     FLOAT    BPR L2 regularisation        (default: 0.001)
    --neighbors INT    CF neighbourhood size        (default: 30)
    --topk    INT      K for evaluation metrics     (default: 10)
    --bpr-w   FLOAT    Hybrid BPR weight            (default: 0.50)
    --ucf-w   FLOAT    Hybrid UserCF weight         (default: 0.25)
    --icf-w   FLOAT    Hybrid ItemCF weight         (default: 0.25)
"""

import argparse
import json
import os
import time

import numpy as np

from src.data_loader import load_ratings, train_test_split, build_interaction_sets
from src.bpr_model   import BPRModel
from src.user_cf     import UserCF
from src.item_cf     import ItemCF
from src.hybrid      import HybridRecommender
from src.metrics     import evaluate
from src.mlops       import monitor
from src.security    import audit

# ── Paths ──────────────────────────────────────────────────────────────────────
MODELS_DIR    = "models"
BPR_PATH      = os.path.join(MODELS_DIR, "bpr_model.pkl")
UCF_PATH      = os.path.join(MODELS_DIR, "user_cf.pkl")
ICF_PATH      = os.path.join(MODELS_DIR, "item_cf.pkl")
HYBRID_PATH   = os.path.join(MODELS_DIR, "hybrid_weights.json")
STATS_PATH    = os.path.join(MODELS_DIR, "stats.json")
os.makedirs(MODELS_DIR, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="Train all recommender models")
    p.add_argument("--factors",   type=int,   default=64)
    p.add_argument("--epochs",    type=int,   default=20)
    p.add_argument("--samples",   type=int,   default=100_000)
    p.add_argument("--lr",        type=float, default=0.01)
    p.add_argument("--reg",       type=float, default=0.001)
    p.add_argument("--neighbors", type=int,   default=30)
    p.add_argument("--topk",      type=int,   default=10)
    p.add_argument("--bpr-w",     type=float, default=0.50, dest="bpr_w")
    p.add_argument("--ucf-w",     type=float, default=0.25, dest="ucf_w")
    p.add_argument("--icf-w",     type=float, default=0.25, dest="icf_w")
    p.add_argument("--min-rating",type=float, default=4.0,  dest="min_rating")
    return p.parse_args()


def section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def main():
    args = parse_args()
    t_total = time.time()

    print("=" * 60)
    print("  Enterprise Movie Recommender — Training Pipeline")
    print("=" * 60)

    # ── 1. Load & split data ──────────────────────────────────────
    section("1 / 5  Data")
    interactions = load_ratings(min_rating=args.min_rating)
    n_users = int(interactions["user_id"].max()) + 1
    n_items = int(interactions["item_id"].max()) + 1
    print(f"  Users: {n_users:,}   Items: {n_items:,}   Interactions: {len(interactions):,}")

    train_df, test_df = train_test_split(interactions, test_ratio=0.2)
    train_user_items  = build_interaction_sets(train_df)
    print(f"  Train: {len(train_df):,}   Test: {len(test_df):,}")

    all_metrics: dict[str, dict] = {}
    all_losses:  dict[str, list] = {}

    # ── 2. BPR ────────────────────────────────────────────────────
    section("2 / 5  BPR — Bayesian Personalized Ranking")
    bpr = BPRModel(
        n_users=n_users, n_items=n_items,
        n_factors=args.factors, lr=args.lr, reg=args.reg,
    )
    t0 = time.time()
    losses = bpr.fit(
        train_user_items, n_epochs=args.epochs,
        n_samples_per_epoch=args.samples,
    )
    bpr_elapsed = time.time() - t0
    bpr.save(BPR_PATH)
    bpr_metrics = evaluate(bpr, test_df, train_user_items, k=args.topk)
    all_metrics["bpr"] = bpr_metrics
    all_losses["bpr"]  = losses
    print(f"  Elapsed: {bpr_elapsed:.1f}s")
    _print_metrics("BPR", bpr_metrics, args.topk)

    monitor.log_training_run(
        "bpr", bpr_metrics,
        hyperparams={"n_factors": args.factors, "lr": args.lr, "reg": args.reg,
                     "n_epochs": args.epochs},
        epoch=args.epochs, training_loss=losses,
    )
    drift_alerts = monitor.check_drift("bpr", bpr_metrics)
    if drift_alerts:
        print(f"  [DRIFT ALERT] {len(drift_alerts)} metric(s) degraded!")
        for a in drift_alerts:
            print(f"    {a['severity']}: {a['metric']} dropped {a['drop_pct']}%")
    audit.log_model_event("TRAINED", "bpr", {"epochs": args.epochs})

    # ── 3. UserCF ─────────────────────────────────────────────────
    section("3 / 5  User-Based Collaborative Filtering")
    t0 = time.time()
    ucf = UserCF(n_neighbors=args.neighbors).fit(train_df, n_users, n_items)
    ucf.save(UCF_PATH)
    ucf_metrics = evaluate(ucf, test_df, train_user_items, k=args.topk)
    all_metrics["user_cf"] = ucf_metrics
    print(f"  Elapsed: {time.time() - t0:.1f}s")
    _print_metrics("UserCF", ucf_metrics, args.topk)

    monitor.log_training_run("user_cf", ucf_metrics,
                             hyperparams={"n_neighbors": args.neighbors})
    audit.log_model_event("TRAINED", "user_cf")

    # ── 4. ItemCF ─────────────────────────────────────────────────
    section("4 / 5  Item-Based Collaborative Filtering")
    t0 = time.time()
    icf = ItemCF(n_neighbors=args.neighbors).fit(train_df, n_users, n_items)
    icf.save(ICF_PATH)
    icf_metrics = evaluate(icf, test_df, train_user_items, k=args.topk)
    all_metrics["item_cf"] = icf_metrics
    print(f"  Elapsed: {time.time() - t0:.1f}s")
    _print_metrics("ItemCF", icf_metrics, args.topk)

    monitor.log_training_run("item_cf", icf_metrics,
                             hyperparams={"n_neighbors": args.neighbors})
    audit.log_model_event("TRAINED", "item_cf")

    # ── 5. Hybrid ─────────────────────────────────────────────────
    section("5 / 5  Hybrid Ensemble")
    hybrid = (
        HybridRecommender(
            bpr_weight=args.bpr_w,
            user_cf_weight=args.ucf_w,
            item_cf_weight=args.icf_w,
        ).set_models(bpr, ucf, icf)
    )
    hybrid.save_weights(HYBRID_PATH)
    t0 = time.time()
    hybrid_metrics = evaluate(hybrid, test_df, train_user_items, k=args.topk)
    all_metrics["hybrid"] = hybrid_metrics
    print(f"  Elapsed: {time.time() - t0:.1f}s")
    print(f"  Weights  BPR={hybrid.bpr_weight:.2f}  "
          f"UserCF={hybrid.user_cf_weight:.2f}  "
          f"ItemCF={hybrid.item_cf_weight:.2f}")
    _print_metrics("Hybrid", hybrid_metrics, args.topk)

    monitor.log_training_run("hybrid", hybrid_metrics,
                             hyperparams={"bpr_w": hybrid.bpr_weight,
                                          "ucf_w": hybrid.user_cf_weight,
                                          "icf_w": hybrid.item_cf_weight})
    audit.log_model_event("TRAINED", "hybrid")

    # ── Summary ───────────────────────────────────────────────────
    section("Summary")
    header = f"{'Model':<12}" + "".join(f"  {m[:14]:<14}" for m in bpr_metrics)
    print(f"  {header}")
    print(f"  {'─' * len(header)}")
    for model_name, mets in all_metrics.items():
        row = f"  {model_name:<12}" + "".join(f"  {v:<14.4f}" for v in mets.values())
        print(row)

    # ── Save global stats ─────────────────────────────────────────
    stats = {
        "n_users":        n_users,
        "n_items":        n_items,
        "n_interactions": len(interactions),
        "models": {
            model_name: {
                "metrics":    {f"{k}@{args.topk}": v for k, v in mets.items()},
                "training_loss": all_losses.get(model_name, []),
            }
            for model_name, mets in all_metrics.items()
        },
        "hyperparams": {
            "n_factors":  args.factors,
            "n_epochs":   args.epochs,
            "lr":         args.lr,
            "reg":        args.reg,
            "n_neighbors":args.neighbors,
            "bpr_weight": hybrid.bpr_weight,
            "ucf_weight": hybrid.user_cf_weight,
            "icf_weight": hybrid.item_cf_weight,
            "topk":       args.topk,
            "min_rating": args.min_rating,
        },
        "total_training_secs": round(time.time() - t_total, 1),
    }
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)

    monitor.update_health({
        "bpr": BPR_PATH, "user_cf": UCF_PATH,
        "item_cf": ICF_PATH, "hybrid": HYBRID_PATH,
    })

    print(f"\n  Total training time: {time.time() - t_total:.1f}s")
    print(f"  Stats saved to {STATS_PATH}")
    print("\n  Done!")


def _print_metrics(name: str, metrics: dict, k: int) -> None:
    print(f"  Results ({name}):")
    for metric, value in metrics.items():
        print(f"    {metric:>12}@{k}: {value:.4f}")


if __name__ == "__main__":
    main()
