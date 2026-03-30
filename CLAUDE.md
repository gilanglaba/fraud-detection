# Fraud Detection — LOB Market Manipulation

## Competition
Kaggle: Detecting market manipulation (pump-and-dump, layering, quote stuffing) in Limit Order Book data. Unsupervised/semi-supervised anomaly detection — training data is all normal, test has both normal and fraud.

## Current Status
| Version | Kaggle AUC-ROC | Status |
|---------|---------------|--------|
| **V2** | **0.923** | Best |
| V5 | 0.915 | Second best |
| V3 | 0.864 | Over-ensembled |
| V1 | 0.79 | Baseline |
| V4 | 0.58 | Failed approach |
| V6 | 0.908 | Deep autoencoder hurt |

See [docs/model-iterations.md](docs/model-iterations.md) for full experiment history.

## Stack
- Python 3, pandas, numpy, scipy
- scikit-learn (IsolationForest, PCA, StandardScaler, LOF)
- xgboost, lightgbm
- PyTorch (autoencoder in V6)
- matplotlib, seaborn

## Data Files
All in project root:
- `train_data.csv` — 1.07M rows, all normal (Target=0), 5 stocks (AAPL, AMZN, GOOG, INTC, MSFT)
- `val_data.csv` — 468K rows, all normal
- `test_data.csv` — 289K rows, mix of normal + fraud (submit predictions for this)

17 numeric features + ExternalSymbol. Key columns: ReturnBid1, ReturnAsk1, BidSize1, AskSize1, TradeBidSize, TradeAskSize, CancelledBidSize, CancelledAskSize, plus derivatives and indicators.

## Key Commands
```bash
# Install dependencies
pip install scikit-learn xgboost lightgbm torch matplotlib seaborn umap-learn

# Run a specific version
python3 notebook_best_model_v2.py      # Best model (0.923)
python3 notebook_best_model_v5.py      # Self-training approach (0.915)
python3 notebook_best_model_v6.py      # Autoencoder ensemble (0.908)

# Output
# -> submission.csv (289,101 rows with ID and TARGET columns)
```

## Project Structure
```
notebook_best_model.py      # V1: XGBoost pseudo-classifier
notebook_best_model_v2.py   # V2: Unsupervised ensemble (BEST)
notebook_best_model_v3.py   # V3: 9-component ensemble with iteration loop
notebook_best_model_v4.py   # V4: Per-symbol raw OOD (failed)
notebook_best_model_v5.py   # V5: V2 + self-trained XGBoost
notebook_best_model_v6.py   # V6: V2 + deep autoencoder ensemble
pipeline_full.py            # Original full pipeline (15+ models)
feature_engineering.py      # Reusable feature engineering module
models/                     # Saved model artifacts (.pkl, .pt)
scores/                     # Per-model anomaly scores
plots/                      # Visualization PNGs
docs/model-iterations.md    # Experiment history and lessons
.claude/rules/ml-rules.md   # ML conventions for this project
.claude/skills/             # Claude skill files (see below)
```

## Skills
Reusable workflows in `.claude/skills/`:

| Skill | File | Purpose |
|-------|------|---------|
| train-model | `train-model.md` | Training conventions, proven configs, anti-patterns |
| feature-eng | `feature-eng.md` | Feature engineering groups, proven 174-feature pipeline |
| evaluate | `evaluate.md` | Evaluation procedure, visualization checklist, proxy metric trust levels |
| new-experiment | `new-experiment.md` | Workflow for starting V7+, decision framework, ideas not yet tried |
| data-explore | `data-explore.md` | EDA workflow, data quality reporting template |
| hyperparameter-tune | `hyperparameter-tune.md` | Optuna search spaces for all model types |
| deploy-model | `deploy-model.md` | Submission generation, artifact saving, inference pipeline |

## Git Conventions
- Do NOT add `Co-Authored-By` lines in commit messages
- Keep commit messages concise (1-2 sentences)

## Core Approach (V2)
1. Engineer 174 features from raw LOB data (rolling stats, z-scores, event rates, sign changes, interactions)
2. StandardScaler fit on train only, clip to [-10, 10]
3. 4 unsupervised anomaly scores: Isolation Forest, PCA reconstruction error, Mean |Z-Score|, Mahalanobis distance
4. Rank-normalize each in combined test+val space
5. Equal-weight average → submission
