"""
Enterprise Movie Recommender — Streamlit App
=============================================
Hybrid recommender system (BPR + UserCF + ItemCF) with:
  • Model comparison & evaluation visualisations
  • Training analytics (loss curves, per-model metrics)
  • MLOps monitoring dashboard (drift, latency, request log)
  • Security: input validation, rate limiting, audit logging
  • Architecture diagram

Run:
    streamlit run app.py
"""

import os, json, time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.bpr_model   import BPRModel
from src.user_cf     import UserCF
from src.item_cf     import ItemCF
from src.hybrid      import HybridRecommender
from src.data_loader import load_ratings, build_interaction_sets, load_movies, train_test_split
from src.metrics     import evaluate
from src.mlops       import monitor
from src.security    import audit
from src.security.validator    import validate_user_id, validate_top_k, validate_weights
from src.security.rate_limiter import rate_limit_guard

# ── Model paths ────────────────────────────────────────────────────────────────
MODELS_DIR  = "models"
BPR_PATH    = os.path.join(MODELS_DIR, "bpr_model.pkl")
UCF_PATH    = os.path.join(MODELS_DIR, "user_cf.pkl")
ICF_PATH    = os.path.join(MODELS_DIR, "item_cf.pkl")
HYBRID_PATH = os.path.join(MODELS_DIR, "hybrid_weights.json")
STATS_PATH  = os.path.join(MODELS_DIR, "stats.json")

MODEL_LABELS = {
    "hybrid":  "Hybrid (BPR + UserCF + ItemCF)",
    "bpr":     "BPR (Ranking Model)",
    "user_cf": "User-Based CF",
    "item_cf": "Item-Based CF",
}
COLORS = {
    "bpr":     "#6366F1",
    "user_cf": "#10B981",
    "item_cf": "#F59E0B",
    "hybrid":  "#EF4444",
}
METRIC_DESCRIPTIONS = {
    "precision": "Fraction of Top-K that are relevant",
    "recall":    "Fraction of relevant items retrieved in Top-K",
    "ndcg":      "Position-weighted ranking quality (NDCG)",
    "hit_rate":  "≥1 relevant item in Top-K",
}

st.set_page_config(
    page_title="Enterprise Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═══════════════════════════════════════════════════════════════════════════════
# Auto-train on first launch
# ═══════════════════════════════════════════════════════════════════════════════

def auto_train() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    st.info(
        "No trained models found. Training BPR + UserCF + ItemCF + Hybrid on "
        "MovieLens 100K — first launch takes ~2 minutes."
    )
    prog = st.progress(0, text="Downloading MovieLens 100K…")

    interactions = load_ratings(min_rating=4.0)
    n_users = int(interactions["user_id"].max()) + 1
    n_items = int(interactions["item_id"].max()) + 1

    prog.progress(5, text="Splitting train / test (80/20)…")
    train_df, test_df = train_test_split(interactions, test_ratio=0.2)
    user_items = build_interaction_sets(train_df)

    # BPR
    prog.progress(10, text="Initialising BPR model…")
    bpr = BPRModel(n_users=n_users, n_items=n_items, n_factors=64, lr=0.01, reg=0.001)
    n_epochs, all_losses = 20, []
    for ep in range(1, n_epochs + 1):
        ep_loss = bpr.fit(user_items, n_epochs=1, n_samples_per_epoch=100_000, verbose=False)
        all_losses.extend(ep_loss)
        prog.progress(10 + int(55 * ep / n_epochs), text=f"Training BPR — epoch {ep}/{n_epochs}…")
    bpr.save(BPR_PATH)

    prog.progress(67, text="Fitting User-Based CF…")
    ucf = UserCF(n_neighbors=30).fit(train_df, n_users, n_items)
    ucf.save(UCF_PATH)

    prog.progress(75, text="Fitting Item-Based CF…")
    icf = ItemCF(n_neighbors=30).fit(train_df, n_users, n_items)
    icf.save(ICF_PATH)

    prog.progress(82, text="Setting up Hybrid ensemble…")
    hybrid = HybridRecommender().set_models(bpr, ucf, icf)
    hybrid.save_weights(HYBRID_PATH)

    prog.progress(88, text="Evaluating all models…")
    all_metrics = {
        "bpr":     evaluate(bpr,    test_df, user_items, k=10),
        "user_cf": evaluate(ucf,    test_df, user_items, k=10),
        "item_cf": evaluate(icf,    test_df, user_items, k=10),
        "hybrid":  evaluate(hybrid, test_df, user_items, k=10),
    }
    for name, mets in all_metrics.items():
        monitor.log_training_run(name, mets)
        audit.log_model_event("TRAINED", name)

    stats = {
        "n_users": n_users, "n_items": n_items,
        "n_interactions": len(interactions),
        "models": {
            n: {"metrics": {f"{k}@10": v for k, v in m.items()},
                "training_loss": all_losses if n == "bpr" else []}
            for n, m in all_metrics.items()
        },
        "hyperparams": {
            "n_factors": 64, "n_epochs": n_epochs, "lr": 0.01,
            "reg": 0.001, "n_neighbors": 30, "min_rating": 4.0,
            "topk": 10,
        },
    }
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)

    monitor.update_health({
        "bpr": BPR_PATH, "user_cf": UCF_PATH,
        "item_cf": ICF_PATH, "hybrid": HYBRID_PATH,
    })
    prog.progress(100, text="All models trained!")
    st.success("Training complete! Reloading…")
    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# Cached loaders
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading models…")
def load_all_models():
    bpr    = BPRModel.load(BPR_PATH)
    ucf    = UserCF.load(UCF_PATH)
    icf    = ItemCF.load(ICF_PATH)
    hybrid = HybridRecommender.load_weights(HYBRID_PATH).set_models(bpr, ucf, icf)
    return {"bpr": bpr, "user_cf": ucf, "item_cf": icf, "hybrid": hybrid}


@st.cache_data(show_spinner="Loading dataset…")
def load_data():
    return load_ratings(min_rating=4.0), load_movies(), build_interaction_sets(load_ratings(min_rating=4.0))


@st.cache_data(show_spinner=False)
def load_stats() -> dict:
    if not os.path.exists(STATS_PATH):
        return {}
    with open(STATS_PATH) as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════════
# Chart helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _dark_layout(fig, title=""):
    fig.update_layout(
        title=title,
        plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
        font_color="white",
        xaxis=dict(gridcolor="#2D2D2D"),
        yaxis=dict(gridcolor="#2D2D2D"),
    )
    return fig


def chart_metrics_bar(stats: dict, k: int) -> go.Figure:
    rows = []
    for m, md in stats.get("models", {}).items():
        for mk, v in md.get("metrics", {}).items():
            rows.append({"Model": MODEL_LABELS[m], "Metric": mk.split("@")[0], "Value": v, "_k": m})
    if not rows:
        return go.Figure()
    df = pd.DataFrame(rows)
    fig = px.bar(df, x="Metric", y="Value", color="Model", barmode="group",
                 color_discrete_map={MODEL_LABELS[k]: v for k, v in COLORS.items()},
                 title=f"All Models — Metrics @ {k}", text_auto=".3f")
    fig.update_layout(yaxis_range=[0, 1])
    return _dark_layout(fig)


def chart_radar(stats: dict, k: int) -> go.Figure:
    cats = ["precision", "recall", "ndcg", "hit_rate"]
    fig = go.Figure()
    for m, md in stats.get("models", {}).items():
        vals = [md.get("metrics", {}).get(f"{c}@{k}", 0) for c in cats]
        vals.append(vals[0])
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=cats + [cats[0]], fill="toself",
            opacity=0.45, name=MODEL_LABELS[m],
            line=dict(color=COLORS.get(m, "#888"), width=2),
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title=f"Radar @ {k}",
        plot_bgcolor="#0E1117", paper_bgcolor="#0E1117", font_color="white",
    )
    return fig


def chart_loss_curve(stats: dict) -> go.Figure:
    losses = stats.get("models", {}).get("bpr", {}).get("training_loss", [])
    if not losses:
        return go.Figure()
    fig = go.Figure(go.Scatter(
        y=losses, mode="lines+markers",
        line=dict(color=COLORS["bpr"], width=2), marker=dict(size=4),
        name="BPR log-likelihood",
    ))
    return _dark_layout(fig, "BPR Training Loss per Epoch")


def chart_score_hist(scores: np.ndarray, model_name: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=scores, nbinsx=50,
                                  marker_color=COLORS.get(model_name, "#888"), opacity=0.85))
    return _dark_layout(fig, f"Score Distribution — {MODEL_LABELS.get(model_name, '')}")


def chart_history_line(history: list, metric: str, k: int) -> go.Figure:
    fig = go.Figure()
    for m in ["bpr", "user_cf", "item_cf", "hybrid"]:
        vals = [e.get("metrics", {}).get(f"{metric}@{k}") for e in history if e.get("model") == m]
        vals = [v for v in vals if v is not None]
        if vals:
            fig.add_trace(go.Scatter(
                y=vals, mode="lines+markers", name=MODEL_LABELS[m],
                line=dict(color=COLORS[m], width=2),
            ))
    fig.update_layout(yaxis_range=[0, 1])
    return _dark_layout(fig, f"{metric}@{k} across training runs")


def chart_latency(recent: list) -> go.Figure:
    if not recent:
        return go.Figure()
    df = pd.DataFrame(recent)
    fig = px.scatter(df, x="timestamp", y="response_ms", color="model",
                     color_discrete_map=COLORS, title="Recent Prediction Latency (ms)")
    return _dark_layout(fig)


def chart_popularity(interactions: pd.DataFrame, title_map: dict) -> go.Figure:
    pop = (interactions.groupby("item_id").size()
           .reset_index(name="count").sort_values("count", ascending=False).head(20))
    pop["title"] = pop["item_id"].map(title_map)
    fig = px.bar(pop, x="count", y="title", orientation="h",
                 color="count", color_continuous_scale="Blues", title="Top 20 Movies")
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _dark_layout(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# Movie card widget
# ═══════════════════════════════════════════════════════════════════════════════

def movie_card(rank: int, title: str, score: float, item_id: int, model: str) -> None:
    medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")
    c1, c2, c3 = st.columns([1, 6, 2])
    with c1:
        st.markdown(f"### {medal}")
    with c2:
        st.markdown(f"**{title}**")
        st.caption(f"Item ID: {item_id}")
    with c3:
        st.metric("Score", f"{score:.4f}")
        st.progress(max(0.0, min(1.0, score)))


# ═══════════════════════════════════════════════════════════════════════════════
# Main app
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    if not all(os.path.exists(p) for p in [BPR_PATH, UCF_PATH, ICF_PATH]):
        auto_train()

    models       = load_all_models()
    interactions, movies, user_items = load_data()
    stats        = load_stats()
    title_map    = dict(zip(movies["item_id"], movies["title"]))
    n_users      = models["bpr"].n_users
    k_global     = stats.get("hyperparams", {}).get("topk", 10)

    # ── Header ────────────────────────────────────────────────────────────────
    st.title("🎬 Enterprise Movie Recommender")
    st.caption(
        "Hybrid system · BPR ranking + User-Based CF + Item-Based CF · "
        "MLOps monitoring · Enterprise security"
    )

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        top_k = st.slider("Top-K", 5, 50, 10, 5)
        exclude_seen = st.checkbox("Exclude already-seen movies", value=True)
        selected_model = st.selectbox(
            "Active model",
            options=list(MODEL_LABELS.keys()),
            format_func=lambda k: MODEL_LABELS[k],
        )

        st.markdown("---")
        st.markdown("### 🔀 Hybrid Weights")
        bpr_w = st.slider("BPR",    0.0, 1.0, 0.50, 0.05)
        ucf_w = st.slider("UserCF", 0.0, 1.0, 0.25, 0.05)
        icf_w = st.slider("ItemCF", 0.0, 1.0, 0.25, 0.05)
        try:
            bpr_w, ucf_w, icf_w = validate_weights(bpr_w, ucf_w, icf_w)
            models["hybrid"].update_weights(bpr_w, ucf_w, icf_w)
            st.caption(f"Normalised: BPR={bpr_w:.2f} UCF={ucf_w:.2f} ICF={icf_w:.2f}")
        except ValueError as e:
            st.warning(str(e))

        st.markdown("---")
        st.markdown("### 📦 Dataset")
        hp = stats.get("hyperparams", {})
        st.markdown(f"- Users: `{stats.get('n_users', n_users):,}`")
        st.markdown(f"- Movies: `{stats.get('n_items', '?'):,}`")
        st.markdown(f"- Interactions: `{stats.get('n_interactions', '?'):,}`")
        st.markdown(f"- BPR factors: `{hp.get('n_factors', 64)}`")
        st.markdown(f"- Epochs: `{hp.get('n_epochs', 20)}`")
        st.markdown(f"- Neighbours: `{hp.get('n_neighbors', 30)}`")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_labels = [
        "🎯 Recommendations",
        "📊 Model Comparison",
        "📈 Training Analytics",
        "🔍 Dataset",
        "🛡️ MLOps & Security",
        "🏗️ Architecture",
        "ℹ️ About",
    ]
    tabs = st.tabs(tab_labels)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — Recommendations
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[0]:
        st.subheader("Personalised Movie Recommendations")
        col_in, col_m = st.columns([3, 2])
        with col_in:
            raw_uid = st.number_input(
                f"User ID (0 – {n_users - 1})", min_value=0, max_value=n_users - 1,
                value=0, step=1,
            )
        with col_m:
            st.info(f"**{MODEL_LABELS[selected_model]}**")

        if st.button("Get Recommendations", type="primary", use_container_width=True):
            rate_limit_guard(action="recommend", max_requests=30, window_secs=60)
            try:
                user_id = validate_user_id(raw_uid, n_users)
                k_val   = validate_top_k(top_k)
            except ValueError as e:
                audit.log_validation_failure("user_id/top_k", str(raw_uid), str(e))
                st.error(f"Validation error: {e}")
                st.stop()

            seen   = user_items.get(user_id, set()) if exclude_seen else set()
            model  = models[selected_model]
            t0     = time.time()
            recs   = model.recommend(user_id, top_k=k_val, exclude_items=seen)
            elapsed_ms = (time.time() - t0) * 1000

            monitor.log_prediction(user_id, selected_model, k_val, elapsed_ms, len(recs))
            audit.log_recommendation(user_id, selected_model, k_val, len(recs))

            if not recs:
                st.warning("No recommendations found.")
            else:
                st.caption(f"Served in **{elapsed_ms:.1f} ms** — {len(recs)} items")

                rec_df = pd.DataFrame({
                    "Movie": [title_map.get(i, f"Movie {i}") for i, _ in recs],
                    "Score": [s for _, s in recs],
                })
                fig = px.bar(
                    rec_df, x="Score", y="Movie", orientation="h", color="Score",
                    color_continuous_scale=["#374151", COLORS.get(selected_model, "#6366F1")],
                    title=f"Top-{k_val} — {MODEL_LABELS[selected_model]}",
                )
                fig.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
                st.plotly_chart(_dark_layout(fig), use_container_width=True)

                st.markdown("---")
                for rank, (iid, sc) in enumerate(recs, 1):
                    movie_card(rank, title_map.get(iid, f"Movie {iid}"), sc, iid, selected_model)

                with st.expander("Score distribution across all movies"):
                    st.plotly_chart(
                        chart_score_hist(model.score_all(user_id), selected_model),
                        use_container_width=True,
                    )

            if exclude_seen and seen:
                with st.expander(f"Already rated positively ({len(seen)} movies)"):
                    st.dataframe(
                        pd.DataFrame({"Movie": [title_map.get(i, str(i)) for i in sorted(seen)],
                                      "Item ID": sorted(seen)}),
                        use_container_width=True,
                    )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — Model Comparison
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[1]:
        st.subheader("Model Comparison")
        if not stats:
            st.warning("Run `python train.py` first.")
        else:
            # Summary table
            rows = []
            for m, md in stats.get("models", {}).items():
                row = {"Model": MODEL_LABELS[m]}
                row.update({mk: f"{v:.4f}" for mk, v in md.get("metrics", {}).items()})
                rows.append(row)
            st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

            col_l, col_r = st.columns(2)
            with col_l:
                st.plotly_chart(chart_metrics_bar(stats, k_global), use_container_width=True)
            with col_r:
                st.plotly_chart(chart_radar(stats, k_global), use_container_width=True)

            # Side-by-side for a specific user
            st.markdown("---")
            st.subheader("Side-by-Side Top-10 for a User")
            cmp_uid = st.number_input(
                f"User ID (0–{n_users - 1})", min_value=0, max_value=n_users - 1,
                value=42, step=1, key="cmp_uid",
            )
            if st.button("Compare all models", key="cmp_btn"):
                rate_limit_guard(action="compare", max_requests=20, window_secs=60)
                seen_cmp = user_items.get(int(cmp_uid), set())
                cols = st.columns(4)
                for col, (mname, mobj) in zip(cols, models.items()):
                    with col:
                        st.markdown(f"**{MODEL_LABELS[mname]}**")
                        for rank, (iid, sc) in enumerate(
                            mobj.recommend(int(cmp_uid), top_k=10, exclude_items=seen_cmp), 1
                        ):
                            st.markdown(f"{rank}. {title_map.get(iid, str(iid))} `{sc:.3f}`")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — Training Analytics
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[2]:
        st.subheader("Training Analytics")
        if not stats:
            st.warning("No stats. Run `python train.py`.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            for col, mname in zip([c1, c2, c3, c4], ["bpr", "user_cf", "item_cf", "hybrid"]):
                mets = stats.get("models", {}).get(mname, {}).get("metrics", {})
                best = max(mets.values()) if mets else 0.0
                col.metric(mname.upper(), f"{best:.4f}")

            st.markdown("#### BPR Training Loss Curve")
            st.plotly_chart(chart_loss_curve(stats), use_container_width=True)

            st.markdown("#### Metric History Across Runs")
            history = monitor.get_metrics_history()
            sel_metric = st.selectbox(
                "Metric", ["precision", "recall", "ndcg", "hit_rate"], key="sel_metric"
            )
            st.plotly_chart(chart_history_line(history, sel_metric, k_global),
                            use_container_width=True)

            st.markdown("#### Per-Model Breakdown")
            for mname, mdata in stats.get("models", {}).items():
                with st.expander(MODEL_LABELS[mname]):
                    mets = mdata.get("metrics", {})
                    st.dataframe(
                        pd.DataFrame([{"Metric": k, "Value": f"{v:.4f}"} for k, v in mets.items()]),
                        use_container_width=True,
                    )
                    loss = mdata.get("training_loss", [])
                    if loss:
                        fig_l = go.Figure(go.Scatter(
                            y=loss, mode="lines",
                            line=dict(color=COLORS.get(mname, "#888"), width=2),
                        ))
                        st.plotly_chart(
                            _dark_layout(fig_l, f"{mname} training loss"),
                            use_container_width=True,
                        )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — Dataset Explorer
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[3]:
        st.subheader("MovieLens 100K Explorer")
        c1, c2, c3 = st.columns(3)
        c1.metric("Interactions", f"{len(interactions):,}")
        c2.metric("Users",        f"{interactions['user_id'].nunique():,}")
        c3.metric("Movies",       f"{interactions['item_id'].nunique():,}")

        col_l, col_r = st.columns(2)
        with col_l:
            u_hist = interactions.groupby("user_id").size().reset_index(name="count")
            fig_u = px.histogram(u_hist, x="count", nbins=40,
                                  color_discrete_sequence=["#6366F1"],
                                  title="User interaction distribution")
            st.plotly_chart(_dark_layout(fig_u), use_container_width=True)
        with col_r:
            i_hist = interactions.groupby("item_id").size().reset_index(name="count")
            fig_i = px.histogram(i_hist, x="count", nbins=40,
                                  color_discrete_sequence=["#F59E0B"],
                                  title="Movie interaction distribution (long tail)")
            st.plotly_chart(_dark_layout(fig_i), use_container_width=True)

        st.plotly_chart(chart_popularity(interactions, title_map), use_container_width=True)

        with st.expander("Sample interactions (20 rows)"):
            s = interactions.sample(20, random_state=42).copy()
            s["title"] = s["item_id"].map(title_map)
            st.dataframe(s[["user_id", "item_id", "title"]], use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5 — MLOps & Security
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[4]:
        st.subheader("MLOps Monitoring & Security Dashboard")

        # Model health
        st.markdown("#### Model Health")
        health = monitor.get_health()
        if health:
            for hname, hinfo in health.get("models", {}).items():
                s = hinfo.get("status", "UNKNOWN")
                icon = "✅" if s == "OK" else "❌"
                a, b, c = st.columns([2, 2, 4])
                a.markdown(f"**{icon} {hname}**")
                b.markdown(f"`{hinfo.get('size_kb', '?')} KB`")
                c.markdown(f"`{hinfo.get('last_modified', '?')[:19]}`")
        else:
            st.info("No health snapshot — run `python train.py`.")

        # Drift alerts
        st.markdown("---")
        st.markdown("#### Drift Alerts")
        drift_alerts = monitor.get_alerts()
        if drift_alerts:
            for run in drift_alerts[-5:][::-1]:
                with st.expander(f"🚨 {run['model']} — {run['timestamp'][:19]}"):
                    for a in run["alerts"]:
                        icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡"}.get(a["severity"], "⚪")
                        st.markdown(
                            f"{icon} **{a['severity']}** `{a['metric']}` "
                            f"dropped {a['drop_pct']}%  "
                            f"(best: `{a['best']}` → current: `{a['current']}`)"
                        )
        else:
            st.success("No drift alerts detected.")

        # Prediction stats
        st.markdown("---")
        st.markdown("#### Prediction Request Statistics")
        pred_stats = monitor.get_prediction_stats()
        if pred_stats.get("total_requests", 0) > 0:
            p1, p2, p3 = st.columns(3)
            p1.metric("Total Requests",   pred_stats["total_requests"])
            p2.metric("Avg Latency (ms)", pred_stats["avg_response_ms"])
            p3.metric("P95 Latency (ms)", pred_stats["p95_response_ms"])

            by_model = pred_stats.get("requests_by_model", {})
            if by_model:
                st.dataframe(
                    pd.DataFrame([
                        {"Model": MODEL_LABELS.get(m, m),
                         "Requests": v["count"], "Avg ms": v["avg_ms"]}
                        for m, v in by_model.items()
                    ]),
                    use_container_width=True,
                )
            recent = pred_stats.get("recent_requests", [])
            if recent:
                st.plotly_chart(chart_latency(recent), use_container_width=True)
        else:
            st.info("No prediction requests logged yet.")

        # Training runs history
        st.markdown("---")
        st.markdown("#### Training Runs History")
        history = monitor.get_metrics_history()
        if history:
            hist_df = pd.DataFrame([
                {
                    "Run":   e.get("run_id", "-"),
                    "Model": e.get("model", "-"),
                    "Time":  e.get("timestamp", "")[:19],
                    **{k: f"{v:.4f}" for k, v in e.get("metrics", {}).items()},
                }
                for e in history
            ])
            st.dataframe(hist_df, use_container_width=True)

        # Audit log
        st.markdown("---")
        st.markdown("#### Security Audit Log (last 50 events)")
        audit_entries = audit.read_recent(50)
        if audit_entries:
            sev_icon = {"INFO": "🔵", "WARNING": "🟠", "ERROR": "🔴"}
            for e in reversed(audit_entries):
                icon = sev_icon.get(e.get("severity", "INFO"), "⚪")
                extras = {k: v for k, v in e.items() if k not in ("ts", "event", "severity")}
                st.markdown(
                    f"{icon} `{e.get('ts','')[:19]}` **{e.get('event','?')}** "
                    f"— {json.dumps(extras)}"
                )

            counts = audit.count_by_event(audit_entries)
            count_df = pd.DataFrame(
                [{"Event": k, "Count": v} for k, v in sorted(counts.items(), key=lambda x: -x[1])]
            )
            fig_ev = px.bar(count_df, x="Event", y="Count",
                            color="Count", color_continuous_scale="Viridis",
                            title="Audit Events Summary")
            st.plotly_chart(_dark_layout(fig_ev), use_container_width=True)
        else:
            st.info("Audit log is empty.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 6 — Architecture
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[5]:
        st.subheader("System Design & Architecture")
        st.markdown("End-to-end enterprise pipeline: data → 3 models → hybrid fusion → app.")

        st.graphviz_chart("""
digraph enterprise {
    rankdir=TB compound=true
    node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10]
    edge [fontsize=9]

    subgraph cluster_sec {
        label="Security Layer"
        style=filled fillcolor="#FEF2F2"
        RateLimit [label="Rate Limiter\\n30 req/min/session" fillcolor="#FECACA"]
        Validator [label="Input Validator\\nuser_id | top_k | weights" fillcolor="#FECACA"]
        AuditLog  [label="Audit Logger\\nNDJSON append-only" fillcolor="#FCA5A5"]
    }

    subgraph cluster_data {
        label="Data Pipeline"
        style=filled fillcolor="#EFF6FF"
        ML100K  [label="MovieLens 100K\\n100K ratings" fillcolor="#DBEAFE"]
        Preproc [label="Preprocessing\\nrating >= 4 positive" fillcolor="#DBEAFE"]
        Split   [label="Train/Test Split 80/20" fillcolor="#BFDBFE"]
    }

    subgraph cluster_bpr {
        label="BPR (Ranking Model)"
        style=filled fillcolor="#F0FDF4"
        BPR_E [label="Embeddings U V b" fillcolor="#BBF7D0"]
        BPR_L [label="Pairwise BPR Loss\\n-log sigma(s_ui - s_uj)" fillcolor="#86EFAC"]
        BPR_S [label="SGD lr=0.01 reg=0.001" fillcolor="#BBF7D0"]
    }

    subgraph cluster_ucf {
        label="User-Based CF"
        style=filled fillcolor="#FEF9C3"
        UCF_S [label="Cosine Similarity\\nuser x user" fillcolor="#FEF08A"]
        UCF_A [label="Weighted Aggregation\\ntop-K neighbours" fillcolor="#FDE047"]
    }

    subgraph cluster_icf {
        label="Item-Based CF"
        style=filled fillcolor="#FFF7ED"
        ICF_S [label="Cosine Similarity\\nitem x item" fillcolor="#FED7AA"]
        ICF_A [label="Liked-Item Aggregation\\ntop-K similar" fillcolor="#FDBA74"]
    }

    subgraph cluster_hybrid {
        label="Hybrid Fusion"
        style=filled fillcolor="#F5F3FF"
        Norm     [label="Min-Max Normalise\\neach model score" fillcolor="#EDE9FE"]
        Ensemble [label="Weighted Ensemble\\nw1*BPR + w2*UCF + w3*ICF" fillcolor="#C4B5FD"]
        Rank     [label="Global Ranking\\nsort desc, exclude seen" fillcolor="#A78BFA"]
    }

    subgraph cluster_mlops {
        label="MLOps Layer"
        style=filled fillcolor="#ECFDF5"
        Monitor [label="Model Monitor\\nmetrics history" fillcolor="#A7F3D0"]
        Drift   [label="Drift Detector\\n5% relative threshold" fillcolor="#6EE7B7"]
        PredLog [label="Prediction Logger\\nlatency + usage" fillcolor="#A7F3D0"]
        Health  [label="Health Snapshot" fillcolor="#A7F3D0"]
    }

    subgraph cluster_app {
        label="Streamlit App (7 tabs)"
        style=filled fillcolor="#FFFBEB"
        AppRec   [label="Recommendations" fillcolor="#FEF3C7"]
        AppCmp   [label="Model Comparison" fillcolor="#FDE68A"]
        AppTrain [label="Training Analytics" fillcolor="#FEF3C7"]
        AppData  [label="Dataset Explorer" fillcolor="#FEF3C7"]
        AppOps   [label="MLOps & Security" fillcolor="#FEF3C7"]
        AppArch  [label="Architecture" fillcolor="#FEF3C7"]
    }

    ML100K -> Preproc -> Split
    Split -> BPR_L [label="train"]
    Split -> UCF_S [label="train"]
    Split -> ICF_S [label="train"]
    BPR_L -> BPR_S -> BPR_E
    UCF_S -> UCF_A
    ICF_S -> ICF_A
    BPR_E -> Norm [label="BPR score"]
    UCF_A -> Norm [label="UCF score"]
    ICF_A -> Norm [label="ICF score"]
    Norm -> Ensemble -> Rank
    RateLimit -> Validator -> Rank [style=dashed label="guard"]
    Validator -> AuditLog [style=dashed]
    Rank -> PredLog [style=dashed]
    Rank -> Monitor [style=dashed]
    Monitor -> Drift
    Monitor -> Health
    Rank -> AppRec
    Rank -> AppCmp
    BPR_E -> AppTrain [style=dashed label="loss"]
    Monitor -> AppTrain [style=dashed]
    PredLog -> AppOps
    Drift -> AppOps
    Health -> AppOps
    AuditLog -> AppOps
}
""", use_container_width=True)

        st.markdown("---")
        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("#### Model Equations")
            st.code(
                "BPR:\n"
                "  score(u,i)  = U[u]·V[i] + b[i]\n"
                "  loss        = -log σ(s_ui - s_uj) + λ‖θ‖²\n\n"
                "UserCF:\n"
                "  sim(u,v)    = (r_u · r_v) / (‖r_u‖ ‖r_v‖)\n"
                "  score(u,i)  = Σ_v sim(u,v) · r_v[i]\n\n"
                "ItemCF:\n"
                "  sim(i,j)    = (c_i · c_j) / (‖c_i‖ ‖c_j‖)\n"
                "  score(u,i)  = Σ_{j∈liked(u)} sim(i,j)\n\n"
                "Hybrid:\n"
                "  score       = w₁·norm(BPR)\n"
                "              + w₂·norm(UCF)\n"
                "              + w₃·norm(ICF)\n"
                "  (w₁+w₂+w₃ = 1, tunable in sidebar)",
                language="text",
            )

        with col_r:
            st.markdown("#### Security Controls")
            st.code(
                "Rate Limiting:\n"
                "  Recommendations : 30 / min / session\n"
                "  Comparisons     : 20 / min / session\n\n"
                "Input Validation:\n"
                "  user_id  ∈ [0, n_users)\n"
                "  top_k    ∈ [1, 100]\n"
                "  weights  ∈ [0,1],  Σ = 1\n"
                "  names    alphanum + _ -\n\n"
                "Audit Events:\n"
                "  RECOMMENDATION_SERVED\n"
                "  VALIDATION_FAILURE\n"
                "  RATE_LIMIT_BREACH\n"
                "  MODEL_TRAINED / LOADED\n"
                "  APPLICATION_ERROR\n\n"
                "MLOps Drift:\n"
                "  threshold : 5% relative drop\n"
                "  severities: MEDIUM / HIGH / CRITICAL",
                language="text",
            )

        st.markdown("---")
        st.markdown("#### Repository Structure")
        st.code(
            "movie-recommender-ranking/\n"
            "├── app.py                     ← Streamlit app (7 tabs)\n"
            "├── train.py                   ← Train all 4 models\n"
            "├── requirements.txt\n"
            "├── src/\n"
            "│   ├── bpr_model.py           ← BPR ranking (MF + pairwise loss)\n"
            "│   ├── user_cf.py             ← User-Based CF (cosine sim)\n"
            "│   ├── item_cf.py             ← Item-Based CF (cosine sim)\n"
            "│   ├── hybrid.py              ← Weighted ensemble\n"
            "│   ├── data_loader.py         ← MovieLens 100K (auto-download)\n"
            "│   ├── metrics.py             ← Precision/Recall/NDCG/HitRate\n"
            "│   ├── mlops/\n"
            "│   │   └── monitor.py         ← Metrics, drift, latency, health\n"
            "│   └── security/\n"
            "│       ├── validator.py       ← Input validation + sanitisation\n"
            "│       ├── rate_limiter.py    ← Session-based sliding window\n"
            "│       └── audit.py           ← NDJSON append-only audit log\n"
            "├── models/                    ← Saved models (git-ignored)\n"
            "└── data/                      ← Dataset (git-ignored)",
            language="text",
        )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 7 — About
    # ══════════════════════════════════════════════════════════════════════════
    with tabs[6]:
        st.markdown("""
## About

### Dataset
**MovieLens 100K** from GroupLens Research Lab (auto-downloaded on first launch).
- 100,000 ratings (1–5) · 943 users · 1,682 movies
- Ratings ≥ 4 treated as implicit positive interactions

### Models

| Model | Algorithm | Key Idea |
|---|---|---|
| **BPR** | Pairwise ranking (MF) | Maximise P(user prefers seen item over random item) |
| **UserCF** | Neighbourhood CF | "Users with similar taste also liked…" |
| **ItemCF** | Neighbourhood CF | "Because you liked X, you may like Y" |
| **Hybrid** | Weighted ensemble | Normalise + blend BPR + UserCF + ItemCF |

### Evaluation Metrics
| Metric | Definition |
|---|---|
| Precision@K | fraction of top-K that are relevant |
| Recall@K    | fraction of relevant items in top-K |
| NDCG@K      | position-weighted gain (penalises relevant items ranked low) |
| HitRate@K   | binary: at least 1 relevant item in top-K |

### MLOps
- Per-run metric logging (JSON), drift detection (5% relative threshold)
- Prediction latency tracking, rolling 5K request window
- Model file health snapshots
- Full NDJSON audit trail

### Security
- Rate limiting (sliding window, per session)
- Input validation (type, range, format on all inputs)
- HTML sanitisation on all free-text inputs
- Append-only audit log for every recommendation, error, and model event

### References
- Rendle et al. (2009). *BPR: Bayesian Personalized Ranking.* UAI.
- Sarwar et al. (2001). *Item-based CF Recommendation Algorithms.* WWW.
- Harper & Konstan (2015). *The MovieLens Datasets.* ACM TIIS.
""")


if __name__ == "__main__":
    main()
