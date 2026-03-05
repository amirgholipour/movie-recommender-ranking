"""
Movie Recommender — Streamlit App
----------------------------------
Run:
    streamlit run app.py

The model is trained automatically on first launch if not already present.
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st

from src.bpr_model import BPRModel
from src.data_loader import (
    load_ratings, build_interaction_sets, load_movies, train_test_split
)
from src.metrics import evaluate

MODEL_PATH = os.path.join("models", "bpr_model.pkl")
STATS_PATH = os.path.join("models", "stats.json")

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Movie Recommender — BPR Ranking",
    page_icon="🎬",
    layout="wide",
)

# ------------------------------------------------------------------
# Auto-train if model is missing
# ------------------------------------------------------------------

def auto_train() -> None:
    """Train and save the BPR model with default hyperparameters."""
    os.makedirs("models", exist_ok=True)

    st.info("No trained model found. Training BPR model on MovieLens 100K — this takes ~1 minute...")
    progress = st.progress(0, text="Downloading dataset...")

    interactions = load_ratings(min_rating=4.0)
    n_users = interactions["user_id"].max() + 1
    n_items = interactions["item_id"].max() + 1

    progress.progress(10, text="Splitting train / test...")
    train_df, test_df = train_test_split(interactions, test_ratio=0.2)
    user_items = build_interaction_sets(train_df)

    progress.progress(20, text="Initialising BPR model...")
    model = BPRModel(n_users=n_users, n_items=n_items, n_factors=64, lr=0.01, reg=0.001)

    n_epochs = 20
    for epoch in range(1, n_epochs + 1):
        model.fit(user_items, n_epochs=1, n_samples_per_epoch=100_000, verbose=False)
        pct = 20 + int(70 * epoch / n_epochs)
        progress.progress(pct, text=f"Training epoch {epoch}/{n_epochs}...")

    progress.progress(92, text="Evaluating model...")
    results = evaluate(model, test_df, user_items, k=10)

    model.save(MODEL_PATH)

    stats = {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "n_interactions": len(interactions),
        "hyperparams": {"n_factors": 64, "n_epochs": n_epochs, "lr": 0.01,
                        "reg": 0.001, "min_rating": 4.0},
        "metrics": {f"{k}@10": v for k, v in results.items()},
    }
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)

    progress.progress(100, text="Done!")
    st.success("Model trained successfully! Reloading...")
    st.rerun()

# ------------------------------------------------------------------
# Caching helpers
# ------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return BPRModel.load(MODEL_PATH)


@st.cache_data(show_spinner="Loading data...")
def load_data():
    interactions = load_ratings(min_rating=4.0)
    movies = load_movies()
    user_items = build_interaction_sets(interactions)
    return interactions, movies, user_items


@st.cache_data(show_spinner=False)
def load_stats():
    if not os.path.exists(STATS_PATH):
        return None
    with open(STATS_PATH) as f:
        return json.load(f)


# ------------------------------------------------------------------
# UI helpers
# ------------------------------------------------------------------

def render_movie_card(rank: int, title: str, score: float, item_id: int) -> None:
    """Render a single recommendation card."""
    medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")
    score_bar = min(1.0, (score + 3) / 6)  # rough normalisation for display
    with st.container():
        col_rank, col_info, col_score = st.columns([1, 6, 2])
        with col_rank:
            st.markdown(f"### {medal}")
        with col_info:
            st.markdown(f"**{title}**")
            st.caption(f"Item ID: {item_id}")
        with col_score:
            st.metric("Score", f"{score:.3f}")
            st.progress(score_bar)


# ------------------------------------------------------------------
# Main app
# ------------------------------------------------------------------

def main():
    st.title("🎬 Movie Recommender")
    st.markdown(
        "Powered by **Bayesian Personalized Ranking (BPR)** — a learning-to-rank model "
        "trained on the public **MovieLens 100K** dataset."
    )

    # ---- Sidebar ----
    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top-K recommendations", min_value=5, max_value=50, value=10, step=5)
        exclude_seen = st.checkbox("Exclude already-seen movies", value=True)

        st.markdown("---")
        st.header("Model Info")

        stats = load_stats()
        if stats:
            hp = stats.get("hyperparams", {})
            st.markdown(f"- **Dataset:** MovieLens 100K")
            st.markdown(f"- **Users:** {stats['n_users']:,}")
            st.markdown(f"- **Movies:** {stats['n_items']:,}")
            st.markdown(f"- **Interactions:** {stats['n_interactions']:,}")
            st.markdown(f"- **Latent factors:** {hp.get('n_factors', '-')}")
            st.markdown(f"- **Epochs:** {hp.get('n_epochs', '-')}")

            st.markdown("---")
            st.subheader("Evaluation Metrics")
            for metric, value in stats.get("metrics", {}).items():
                st.metric(metric, f"{value:.4f}")
        else:
            st.warning("No stats file found. Run `python train.py` first.")

    # ---- Model loading (auto-train if missing) ----
    if not os.path.exists(MODEL_PATH):
        auto_train()

    model = load_model()
    if model is None:
        st.stop()

    interactions, movies, user_items = load_data()

    # Build title lookup
    title_map: dict[int, str] = dict(zip(movies["item_id"], movies["title"]))

    # ---- Tabs ----
    tab_rec, tab_explore, tab_about = st.tabs(
        ["Recommendations", "Explore Dataset", "About"]
    )

    # ==========================================================
    # Tab 1 — Recommendations
    # ==========================================================
    with tab_rec:
        st.subheader("Get Personalised Movie Recommendations")

        n_users = model.n_users
        user_id = st.number_input(
            f"Enter User ID (0 – {n_users - 1})",
            min_value=0,
            max_value=n_users - 1,
            value=0,
            step=1,
        )

        if st.button("Get Recommendations", type="primary"):
            seen = user_items.get(int(user_id), set()) if exclude_seen else set()
            recs = model.recommend(int(user_id), top_k=top_k, exclude_items=seen)

            if not recs:
                st.warning("No recommendations found for this user.")
            else:
                st.markdown(f"### Top {top_k} recommendations for User {user_id}")

                # Score chart data
                chart_data = pd.DataFrame(
                    {
                        "Movie": [title_map.get(item, f"Movie {item}") for item, _ in recs],
                        "Score": [score for _, score in recs],
                    }
                )
                st.bar_chart(chart_data.set_index("Movie"))

                st.markdown("---")
                for rank, (item_id, score) in enumerate(recs, start=1):
                    title = title_map.get(item_id, f"Movie {item_id}")
                    render_movie_card(rank, title, score, item_id)

            # Show already-seen movies
            if exclude_seen and seen:
                with st.expander(f"Movies this user already rated positively ({len(seen)})"):
                    seen_titles = [title_map.get(i, f"Movie {i}") for i in sorted(seen)]
                    seen_df = pd.DataFrame({"Movie": seen_titles, "Item ID": sorted(seen)})
                    st.dataframe(seen_df, use_container_width=True)

    # ==========================================================
    # Tab 2 — Dataset Explorer
    # ==========================================================
    with tab_explore:
        st.subheader("MovieLens 100K Dataset Explorer")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Interactions", f"{len(interactions):,}")
        col2.metric("Unique Users", f"{interactions['user_id'].nunique():,}")
        col3.metric("Unique Movies", f"{interactions['item_id'].nunique():,}")

        st.markdown("#### Interactions per User")
        user_counts = interactions.groupby("user_id").size().reset_index(name="count")
        st.bar_chart(user_counts.set_index("user_id")["count"])

        st.markdown("#### Most Popular Movies (by positive interactions)")
        pop = (
            interactions.groupby("item_id")
            .size()
            .reset_index(name="interactions")
            .sort_values("interactions", ascending=False)
            .head(20)
        )
        pop["title"] = pop["item_id"].map(title_map)
        st.dataframe(pop[["title", "interactions"]].reset_index(drop=True), use_container_width=True)

        st.markdown("#### Sample Interactions")
        sample = interactions.sample(min(20, len(interactions)), random_state=42).copy()
        sample["title"] = sample["item_id"].map(title_map)
        st.dataframe(sample[["user_id", "item_id", "title"]], use_container_width=True)

    # ==========================================================
    # Tab 3 — About
    # ==========================================================
    with tab_about:
        st.markdown("""
## About This App

### Dataset
**MovieLens 100K** — a public benchmark released by the GroupLens Research Lab.
- 100,000 ratings (1–5) from 943 users on 1,682 movies
- Ratings ≥ 4 are treated as **positive interactions** (implicit feedback)

### Model: Bayesian Personalized Ranking (BPR)
BPR is a **pairwise learning-to-rank** algorithm designed for implicit feedback.

**Objective:** For each user *u*, item *i* (seen/positive) and item *j* (unseen/negative):

> maximise P(u prefers i over j) = σ(score(u,i) − score(u,j))

**Score function** (Matrix Factorization):

> score(u, i) = **U**[u] · **V**[i] + b[i]

where **U** and **V** are user/item embedding matrices learned via SGD.

### Ranking Pipeline
1. Download & preprocess MovieLens 100K
2. Convert explicit ratings → implicit positive interactions (rating ≥ 4)
3. Sample (user, positive item, negative item) triplets
4. Optimise BPR objective with SGD
5. At inference: rank **all** items for a user by score, return top-K

### Evaluation Metrics (computed on held-out test set)
| Metric | Description |
|---|---|
| Precision@K | Fraction of top-K that are relevant |
| Recall@K | Fraction of relevant items in top-K |
| NDCG@K | Position-weighted ranking quality |
| HitRate@K | ≥1 relevant item in top-K |

### References
- Rendle et al. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI.
- GroupLens Research. *MovieLens Datasets.* https://grouplens.org/datasets/movielens/
        """)


if __name__ == "__main__":
    main()
