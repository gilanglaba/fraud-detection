#!/usr/bin/env python3
"""
Detecting Market Manipulation in LOB Data — V4: Per-Symbol OOD
Best approach found through 5 iterations of experimentation.
Copy into Google Colab / Jupyter cell-by-cell using section headers as cell boundaries.
"""

# %% ============================================================
# SECTION 1: IMPORTS & SETUP
# ============================================================
# In Colab/Jupyter, add this in the first cell: %matplotlib inline

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
np.random.seed(42)

print("All imports successful.")


# %% ============================================================
# SECTION 2: DATA LOADING
# ============================================================
print("=" * 60)
print("SECTION 2: DATA LOADING")
print("=" * 60)

train = pd.read_csv("train_data.csv")
val = pd.read_csv("val_data.csv")
test = pd.read_csv("test_data.csv")

print(f"Train shape: {train.shape}")
print(f"Val shape:   {val.shape}")
print(f"Test shape:  {test.shape}")

test_ids = test['index'].values

# Fill missing values in test
for col in train.select_dtypes(include=[np.number]).columns:
    if col in test.columns and test[col].isnull().any():
        test[col].fillna(train[col].median(), inplace=True)

# Encode symbols
le = LabelEncoder()
le.fit(pd.concat([train['ExternalSymbol'], val['ExternalSymbol'],
                   test['ExternalSymbol']]).unique())
symbols = le.classes_
print(f"Symbols: {list(symbols)}")


# %% ============================================================
# SECTION 3: PER-SYMBOL OUT-OF-DISTRIBUTION ANOMALY DETECTION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: PER-SYMBOL OOD ANOMALY DETECTION")
print("=" * 60)

# The 14 LOB features that matter for fraud detection (excluding time columns).
# Time features add noise — fraud is defined by abnormal prices, sizes, and
# cancellations, not by when they happen.
feat_cols = [
    'ReturnBid1', 'ReturnAsk1',
    'DerivativeReturnBid1', 'DerivativeReturnAsk1',
    'BidSize1', 'AskSize1',
    'TradeBidSize', 'TradeAskSize',
    'CancelledBidSize', 'CancelledAskSize',
    'TradeBidIndicator', 'TradeAskIndicator',
    'CancelledBidIndicator', 'CancelledAskIndicator',
]

train_X = train[feat_cols].values.astype(np.float32)
val_X = val[feat_cols].values.astype(np.float32)
test_X = test[feat_cols].values.astype(np.float32)

print(f"Using {len(feat_cols)} features: {feat_cols}")

# For each stock symbol, compute the per-feature [p0.2, p99.8] range from training data.
# For each test sample, measure how far each feature falls outside its symbol's
# training range. The anomaly score = mean(OOD) + 0.5 * max(OOD).
#
# Why this works: fraud events (pump-and-dump, layering, quote stuffing) produce
# extreme values in returns, sizes, and cancellations that fall far outside
# the normal range for that specific stock.

LO_PCT = 0.2   # Lower percentile threshold
HI_PCT = 99.8  # Upper percentile threshold

test_scores = np.zeros(len(test_X))
val_scores = np.zeros(len(val_X))

for sym_name in symbols:
    train_mask = (train['ExternalSymbol'] == sym_name).values
    test_mask = (test['ExternalSymbol'] == sym_name).values
    val_mask = (val['ExternalSymbol'] == sym_name).values

    # Compute the "normal" range for this symbol from training data
    sym_train = train_X[train_mask]
    p_lo = np.percentile(sym_train, LO_PCT, axis=0)
    p_hi = np.percentile(sym_train, HI_PCT, axis=0)
    range_width = p_hi - p_lo + 1e-10  # Avoid division by zero

    # Score test and val samples
    for X, mask, target in [(test_X, test_mask, test_scores),
                             (val_X, val_mask, val_scores)]:
        if mask.sum() == 0:
            continue
        Xm = X[mask]

        # Per-feature OOD: how far outside [p_lo, p_hi], normalized by range width
        above = np.maximum(Xm - p_hi, 0) / range_width
        below = np.maximum(p_lo - Xm, 0) / range_width
        ood = np.clip(np.maximum(above, below), 0, 100)

        # Aggregate: mean captures overall abnormality, max captures single extreme feature
        target[mask] = ood.mean(axis=1) + 0.5 * ood.max(axis=1)

    n_train = train_mask.sum()
    n_test = test_mask.sum()
    test_mean = test_scores[test_mask].mean() if test_mask.sum() > 0 else 0
    val_mean = val_scores[val_mask].mean() if val_mask.sum() > 0 else 0
    print(f"  {sym_name}: train={n_train:>7d}, test={n_test:>6d}, "
          f"test_mean={test_mean:.4f}, val_mean={val_mean:.6f}")


# %% ============================================================
# SECTION 4: NORMALIZE SCORES & GENERATE SUBMISSION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 4: NORMALIZE & SUBMIT")
print("=" * 60)

# Min-max normalize to [0, 1]
score_min = test_scores.min()
score_max = test_scores.max()
final_scores = (test_scores - score_min) / (score_max - score_min + 1e-10)

print(f"Raw score range: [{score_min:.6f}, {score_max:.4f}]")
print(f"\nNormalized score distribution:")
print(f"  Mean:   {final_scores.mean():.4f}")
print(f"  Median: {np.median(final_scores):.4f}")
print(f"  P5:     {np.percentile(final_scores, 5):.4f}")
print(f"  P95:    {np.percentile(final_scores, 95):.4f}")
print(f"  P99:    {np.percentile(final_scores, 99):.4f}")
print(f"  Fraction < 0.01 (normal):   {(final_scores < 0.01).mean():.4f}")
print(f"  Fraction > 0.5 (anomalous): {(final_scores > 0.5).mean():.4f}")
print(f"  Fraction > 0.9 (extreme):   {(final_scores > 0.9).mean():.4f}")

# Validation sanity check
val_norm = (val_scores - score_min) / (score_max - score_min + 1e-10)
print(f"\nVal scores (all normal, should be ~0):")
print(f"  Mean:   {val_norm.mean():.6f}")
print(f"  P99:    {np.percentile(val_norm, 99):.6f}")
print(f"  Fraction = 0: {(val_scores == 0).mean():.4f}")

# Save submission
submission = pd.DataFrame({
    'ID': test_ids,
    'TARGET': final_scores
})
submission.to_csv('submission.csv', index=False, float_format='%.10f')
print(f"\nSaved submission.csv ({len(submission)} rows)")
print(f"\nFirst 10 rows:\n{submission.head(10)}")


# %% ============================================================
# SECTION 5: VISUALIZATIONS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: VISUALIZATIONS")
print("=" * 60)

# Plot 1: Score distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(final_scores, bins=200, alpha=0.7, color='steelblue', edgecolor='none')
axes[0].axvline(0.5, color='red', ls='--', lw=1.5, label='0.5 threshold')
axes[0].set_title(f'Test Anomaly Scores\n{(final_scores>0.5).mean()*100:.1f}% flagged as anomalous')
axes[0].set_xlabel('Anomaly Score')
axes[0].set_ylabel('Count')
axes[0].legend()

axes[1].hist(val_norm, bins=200, alpha=0.7, color='green', edgecolor='none')
axes[1].set_title(f'Val Scores (all normal)\n{(val_scores==0).mean()*100:.1f}% exactly zero')
axes[1].set_xlabel('Anomaly Score')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.show()

# Plot 2: Per-symbol score comparison
fig, ax = plt.subplots(figsize=(10, 6))
for sym_name in symbols:
    mask = (test['ExternalSymbol'] == sym_name).values
    sym_scores = final_scores[mask]
    ax.hist(sym_scores, bins=100, alpha=0.5, label=f'{sym_name} (n={mask.sum()})', edgecolor='none')
ax.set_xlabel('Anomaly Score')
ax.set_ylabel('Count')
ax.set_title('Score Distribution by Symbol')
ax.legend()
plt.tight_layout()
plt.show()

# Plot 3: Per-feature contribution analysis
fig, ax = plt.subplots(figsize=(10, 6))
test_ood_per_feat = np.zeros(len(feat_cols))
for i, col in enumerate(feat_cols):
    for sym_name in symbols:
        tr_m = (train['ExternalSymbol'] == sym_name).values
        te_m = (test['ExternalSymbol'] == sym_name).values
        plo = np.percentile(train_X[tr_m, i], LO_PCT)
        phi = np.percentile(train_X[tr_m, i], HI_PCT)
        rng = phi - plo + 1e-10
        above = np.maximum(test_X[te_m, i] - phi, 0) / rng
        below = np.maximum(plo - test_X[te_m, i], 0) / rng
        test_ood_per_feat[i] += np.clip(np.maximum(above, below), 0, 100).mean()

order = np.argsort(test_ood_per_feat)[::-1]
ax.barh([feat_cols[i] for i in order], [test_ood_per_feat[i] for i in order], color='steelblue')
ax.set_xlabel('Mean OOD Score')
ax.set_title('Per-Feature OOD Contribution (Summed Across Symbols)')
ax.invert_yaxis()
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
