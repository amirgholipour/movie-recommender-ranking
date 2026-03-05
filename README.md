# Movie Recommender with BPR Ranking

A machine learning recommender system built with **Bayesian Personalized Ranking (BPR)** — a learning-to-rank model for implicit feedback — trained on the public **MovieLens 100K** dataset.

## Demo

![Streamlit App](https://img.shields.io/badge/App-Streamlit-red)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens%20100K-green)

## System Architecture

### End-to-End Pipeline

```mermaid
flowchart LR
    subgraph DP ["① Data Pipeline"]
        A["MovieLens 100K\n(Public Dataset)"] --> B["Data Loader"]
        B --> C["Preprocessing\nrating ≥ 4 → positive"]
        C --> D["Train / Test Split\n80% / 20%"]
    end

    subgraph TR ["② BPR Training Loop"]
        D -->|train set| E["Triplet Sampler\n(u, i⁺, j⁻)"]
        E --> F["BPR Loss\n−log σ(score_ui − score_uj)"]
        F --> G["SGD Optimizer\nlr=0.01  reg=0.001"]
        G --> H["Model Parameters\nU · V · b"]
        H -->|update| E
    end

    subgraph IN ["③ Inference"]
        I["User ID"] --> J["Score All Items\nscore(u,i) = U[u]·V[i] + b[i]"]
        H -->|weights| J
        J --> K["Sort ↓  Exclude seen"]
        K --> L["Top-K Recommendations"]
    end

    subgraph EV ["④ Evaluation"]
        D -->|test set| M["Metrics\nPrecision@K · Recall@K\nNDCG@K · HitRate@K"]
        L --> M
    end

    subgraph APP ["⑤ Streamlit App"]
        L --> N["Recommendations Tab"]
        N ~~~ O["Explorer Tab"]
        O ~~~ P["Architecture Tab"]
        P ~~~ Q["About Tab"]
    end
```

### Score Function & BPR Objective

```
Embedding lookup:
  score(u, i) = U[u] · V[i] + b[i]

BPR pairwise loss for triplet (u, i⁺, j⁻):
  x_uij = score(u, i) − score(u, j)
  Loss  = −log σ(x_uij)  +  λ‖θ‖²

SGD gradient updates:
  ΔU[u]  ∝  σ(−x_uij) · (V[i] − V[j])
  ΔV[i]  ∝  σ(−x_uij) · U[u]
  ΔV[j]  ∝ −σ(−x_uij) · U[u]
  Δb[i]  ∝  σ(−x_uij)
  Δb[j]  ∝ −σ(−x_uij)
```

### Why BPR?
BPR is a **pairwise ranking** algorithm — instead of predicting absolute ratings, it learns *relative preferences*:

> For each (user u, seen movie i, unseen movie j): maximise P(u prefers i over j)

This is more appropriate for implicit feedback (clicks, views, ratings) than pointwise regression.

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
├── app.py                  # Streamlit web app
├── train.py                # CLI training script
├── requirements.txt
├── README.md
├── src/
│   ├── data_loader.py      # Download & preprocess MovieLens 100K
│   ├── bpr_model.py        # BPR Matrix Factorization ranking model
│   ├── metrics.py          # Precision, Recall, NDCG, HitRate @ K
│   └── __init__.py
├── models/                 # Saved model (auto-created, git-ignored)
└── data/                   # Raw dataset (auto-downloaded, git-ignored)
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
```

This will:
- Automatically download MovieLens 100K
- Train a BPR model for 20 epochs
- Evaluate Precision, Recall, NDCG, HitRate @ 10
- Save the model to `models/bpr_model.pkl`

**Training options:**

```bash
python train.py --factors 64 --epochs 30 --lr 0.01 --reg 0.001 --topk 10
```

| Argument | Default | Description |
|---|---|---|
| `--factors` | 64 | Latent embedding dimension |
| `--epochs` | 20 | Training epochs |
| `--samples` | 100000 | Triplets sampled per epoch |
| `--lr` | 0.01 | Learning rate |
| `--reg` | 0.001 | L2 regularisation |
| `--topk` | 10 | K for evaluation metrics |
| `--min-rating` | 4.0 | Minimum rating for positive interaction |

### 3. Launch the web app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Evaluation Results (default config)

| Metric | Value |
|---|---|
| Precision@10 | ~0.30 |
| Recall@10 | ~0.18 |
| NDCG@10 | ~0.35 |
| HitRate@10 | ~0.77 |

## How BPR Works

```
Training loop:
  for each epoch:
    sample N triplets (u, i, j)  where u rated i highly, j randomly
    x_uij = score(u,i) - score(u,j)
    loss  = -log(sigmoid(x_uij))    ← BPR loss
    update U[u], V[i], V[j], b[i], b[j] via SGD

Inference:
  scores = U[user] @ V.T + b
  return argsort(scores)[::-1][:K]
```

## References

- Rendle, S. et al. (2009). [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). *UAI*.
- F. Maxwell Harper and Joseph A. Konstan. (2015). [The MovieLens Datasets](https://doi.org/10.1145/2827872). *ACM TIIS*.
