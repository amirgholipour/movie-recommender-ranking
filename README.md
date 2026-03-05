# Movie Recommender — Enterprise Hybrid Ranking System

An enterprise-ready ML recommender system combining **BPR (Bayesian Personalized Ranking)**, **User-Based CF**, and **Item-Based CF** in a weighted hybrid ensemble — trained on the public **MovieLens 100K** dataset.

Includes full MLOps monitoring, drift detection, enterprise security (rate limiting, input validation, audit logging), and an interactive 7-tab Streamlit dashboard.

## Demo

![Streamlit App](https://img.shields.io/badge/App-Streamlit-red)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens%20100K-green)
![Models](https://img.shields.io/badge/Models-BPR%20%7C%20UserCF%20%7C%20ItemCF%20%7C%20Hybrid-orange)

## Enterprise Architecture

```mermaid
flowchart TB
    subgraph SEC ["🛡️ Security Layer"]
        direction LR
        V["Input Validator\nuser_id · top_k · weights"]
        RL["Rate Limiter\nSliding Window · Session-based"]
        AL["Audit Logger\nNDJSON · Append-only"]
    end

    subgraph DP ["① Data Pipeline"]
        A["MovieLens 100K\n(Public Dataset)"] --> B["Data Loader"]
        B --> C["Preprocessing\nrating ≥ 4 → positive"]
        C --> D["Train / Test Split\n80% / 20%"]
    end

    subgraph BPR_TR ["② BPR Training"]
        D -->|train set| E["Triplet Sampler\n(u, i⁺, j⁻)"]
        E --> F["BPR Loss\n−log σ(score_ui − score_uj)"]
        F --> G["SGD Optimizer"]
        G --> H["BPR Model\nU · V · b embeddings"]
        H -->|update| E
    end

    subgraph UCF_TR ["③ User-Based CF"]
        D -->|train set| UC1["Sparse User-Item Matrix\ncsr_matrix"]
        UC1 --> UC2["Cosine Similarity\nbetween users"]
        UC2 --> UC3["Top-K Neighbours\nweighted aggregation"]
    end

    subgraph ICF_TR ["④ Item-Based CF"]
        D -->|train set| IC1["Sparse Item-User Matrix\ncsr_matrix"]
        IC1 --> IC2["Cosine Similarity\nbetween items"]
        IC2 --> IC3["Liked-Item Aggregation\nweighted item scores"]
    end

    subgraph HYB ["⑤ Hybrid Ensemble"]
        H --> N1["Min-Max Normalise\nBPR scores → 0..1"]
        UC3 --> N2["Min-Max Normalise\nUserCF scores → 0..1"]
        IC3 --> N3["Min-Max Normalise\nItemCF scores → 0..1"]
        N1 --> BLEND["Weighted Linear Blend\nw₁·BPR + w₂·UCF + w₃·ICF"]
        N2 --> BLEND
        N3 --> BLEND
        BLEND --> TOP["Top-K Recommendations"]
    end

    subgraph EV ["⑥ Evaluation"]
        D -->|test set| M["Metrics per model\nPrecision@K · Recall@K\nNDCG@K · HitRate@K"]
        TOP --> M
    end

    subgraph MLOPS ["⑦ MLOps & Monitoring"]
        M --> ML1["Metrics Logger\nJSON history"]
        ML1 --> ML2["Drift Detector\n5% threshold · MEDIUM/HIGH/CRITICAL"]
        TOP --> ML3["Prediction Logger\nlatency · rolling 5K"]
        ML3 --> ML4["Health Monitor\nfile size · last modified"]
    end

    subgraph APP ["⑧ Streamlit Dashboard  (7 tabs)"]
        T1["🎯 Recommendations"]
        T2["📊 Model Comparison"]
        T3["📈 Training Analytics"]
        T4["🔍 Dataset Explorer"]
        T5["🛡️ MLOps & Security"]
        T6["🏗️ Architecture"]
        T7["ℹ️ About"]
    end

    SEC --> DP
    EV --> MLOPS
    MLOPS --> APP
    TOP --> APP
```

## Model Architecture

### Hybrid Ensemble Scoring

```
For user u, item i:

  BPR_score(u,i)  = U[u] · V[i] + b[i]
  UCF_score(u,i)  = Σ_{v ∈ neighbors(u)} sim(u,v) · R[v,i]
  ICF_score(u,i)  = Σ_{j ∈ liked(u)} sim(i,j)

  Normalised:  s̃_model = (s - min) / (max - min)

  Hybrid(u,i) = w₁ · BPR_norm + w₂ · UCF_norm + w₃ · ICF_norm
               (w₁ + w₂ + w₃ = 1, default: 0.5, 0.25, 0.25)
```

### BPR Pairwise Objective

```
Triplet (u, i⁺, j⁻):  user u rated i highly, j is unseen

  x_uij = score(u, i) − score(u, j)
  Loss  = −log σ(x_uij)  +  λ‖θ‖²

SGD gradient updates:
  ΔU[u]  ∝  σ(−x_uij) · (V[i] − V[j])
  ΔV[i]  ∝  σ(−x_uij) · U[u]
  ΔV[j]  ∝ −σ(−x_uij) · U[u]
  Δb[i]  ∝  σ(−x_uij)
  Δb[j]  ∝ −σ(−x_uij)
```

## Dataset

**MovieLens 100K** — automatically downloaded on first run.

| Stat | Value |
|---|---|
| Users | 943 |
| Movies | 1,682 |
| Ratings | 100,000 |
| Rating scale | 1–5 (≥4 treated as positive) |
| Source | https://grouplens.org/datasets/movielens/100k/ |

## Project Structure

```
movie-recommender-ranking/
├── app.py                        # Streamlit 7-tab enterprise dashboard
├── train.py                      # CLI: trains all 4 models + evaluates
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Download & preprocess MovieLens 100K
│   ├── bpr_model.py              # BPR Matrix Factorization ranking model
│   ├── user_cf.py                # User-Based Collaborative Filtering
│   ├── item_cf.py                # Item-Based Collaborative Filtering
│   ├── hybrid.py                 # Weighted hybrid ensemble
│   ├── metrics.py                # Precision, Recall, NDCG, HitRate @ K
│   ├── mlops/
│   │   ├── __init__.py
│   │   └── monitor.py            # Metrics logging, drift detection, health
│   └── security/
│       ├── __init__.py
│       ├── validator.py          # Input validation & sanitisation
│       ├── rate_limiter.py       # Session-based sliding window limiter
│       └── audit.py              # NDJSON append-only audit log
├── models/                       # Saved models (auto-created, git-ignored)
│   ├── bpr_model.pkl
│   ├── user_cf.pkl
│   ├── item_cf.pkl
│   ├── hybrid_weights.json
│   └── mlops/                    # MLOps artefacts (audit log, metrics, alerts)
└── data/                         # Raw dataset (auto-downloaded, git-ignored)
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train all models

```bash
python train.py
```

This will:
- Automatically download MovieLens 100K
- Train BPR (20 epochs, SGD), UserCF, ItemCF, and Hybrid
- Evaluate all 4 models: Precision, Recall, NDCG, HitRate @ 10
- Log metrics to MLOps monitor and audit log
- Save all model files to `models/`

**Training options:**

```bash
python train.py --factors 64 --epochs 30 --lr 0.01 --reg 0.001 \
                --neighbors 30 --topk 10 \
                --bpr-w 0.5 --ucf-w 0.25 --icf-w 0.25
```

| Argument | Default | Description |
|---|---|---|
| `--factors` | 64 | BPR latent embedding dimension |
| `--epochs` | 20 | BPR training epochs |
| `--samples` | 100000 | Triplets sampled per epoch |
| `--lr` | 0.01 | BPR learning rate |
| `--reg` | 0.001 | BPR L2 regularisation |
| `--neighbors` | 30 | CF top-K neighbours |
| `--topk` | 10 | K for evaluation metrics |
| `--min-rating` | 4.0 | Minimum rating for positive interaction |
| `--bpr-w` | 0.5 | Hybrid BPR weight |
| `--ucf-w` | 0.25 | Hybrid UserCF weight |
| `--icf-w` | 0.25 | Hybrid ItemCF weight |

### 3. Launch the web app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

> **Note**: If models are not found (e.g. on Streamlit Cloud), the app automatically trains all models on first launch with a live progress bar.

## Streamlit Dashboard Tabs

| Tab | Contents |
|---|---|
| 🎯 Recommendations | Model selector, live hybrid weight tuning, movie recommendations with score histogram |
| 📊 Model Comparison | Bar chart + radar chart comparing all 4 models across all metrics |
| 📈 Training Analytics | BPR loss curve, per-model metric history line charts |
| 🔍 Dataset Explorer | Rating distribution, popularity charts, interaction stats |
| 🛡️ MLOps & Security | Model health, drift alerts, prediction latency scatter, audit log |
| 🏗️ Architecture | Interactive Graphviz pipeline diagram + equations |
| ℹ️ About | Project summary, tech stack, references |

## Enterprise Features

### Security
- **Input Validation**: all user inputs (user_id, top_k, weights) are type- and range-checked
- **Rate Limiting**: sliding window limiter (60 req/min, 10/min per model, 5/min for comparisons) via `st.session_state`
- **Audit Logging**: every recommendation served, validation failure, and rate-limit breach is written to an NDJSON append-only log
- **HTML Sanitisation**: all free-text inputs are HTML-escaped and truncated

### MLOps
- **Metrics History**: all training runs logged to `models/mlops/metrics_history.json`
- **Drift Detection**: compares current metrics vs historical best; raises MEDIUM/HIGH/CRITICAL alerts at 5%/10%/20% relative degradation
- **Prediction Logging**: rolling 5K window of response times, user IDs, model names
- **Model Health**: file size and last-modified timestamps for all model artefacts

## Evaluation Results (default config)

| Model | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 |
|---|---|---|---|---|
| BPR | ~0.30 | ~0.18 | ~0.35 | ~0.77 |
| UserCF | ~0.25 | ~0.15 | ~0.30 | ~0.72 |
| ItemCF | ~0.22 | ~0.14 | ~0.27 | ~0.68 |
| **Hybrid** | **~0.32** | **~0.20** | **~0.37** | **~0.80** |

## References

- Rendle, S. et al. (2009). [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). *UAI*.
- F. Maxwell Harper and Joseph A. Konstan. (2015). [The MovieLens Datasets](https://doi.org/10.1145/2827872). *ACM TIIS*.
- Sarwar, B. et al. (2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://dl.acm.org/doi/10.1145/371920.372071). *WWW*.
