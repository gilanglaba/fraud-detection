#!/usr/bin/env python3
"""
Detecting Market Manipulation in LOB Data — V2: Unsupervised Ensemble
Improved approach: purely unsupervised anomaly detection (no synthetic anomaly dependency).
Copy into Google Colab / Jupyter cell-by-cell using section headers as cell boundaries.
"""

# %% ============================================================
# SECTION 1: IMPORTS & SETUP
# ============================================================
# In Colab/Jupyter, add this in the first cell: %matplotlib inline

import os
import warnings
import pickle
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import mahalanobis

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
np.random.seed(42)
os.makedirs('models', exist_ok=True)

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

# Save test IDs for submission
test_ids = test['index'].values

# Identify shared numeric columns
shared_cols = [c for c in train.columns if c in test.columns
               and c not in ['Date', 'OriginalSequenceNumber', 'ClusterNo',
                             'TARGET', 'ID', 'index', 'ExternalSymbol']]
print(f"\nShared numeric columns ({len(shared_cols)}): {shared_cols}")

# Fill missing values in test with train medians
for col in shared_cols:
    if test[col].isnull().any():
        median_val = train[col].median()
        test[col].fillna(median_val, inplace=True)
        print(f"  Filled {col} NaNs in test with train median {median_val:.4f}")

# Encode stock symbols
le = LabelEncoder()
le.fit(pd.concat([train['ExternalSymbol'], val['ExternalSymbol'],
                   test['ExternalSymbol']]).unique())
train['Symbol_encoded'] = le.transform(train['ExternalSymbol'])
val['Symbol_encoded'] = le.transform(val['ExternalSymbol'])
test['Symbol_encoded'] = le.transform(test['ExternalSymbol'])

print(f"\nSymbol encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")


# %% ============================================================
# SECTION 3: ENHANCED FEATURE ENGINEERING (~180 features)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: ENHANCED FEATURE ENGINEERING")
print("=" * 60)

def engineer_features(df):
    """Engineer ~180 features for LOB anomaly detection."""
    feat = pd.DataFrame(index=df.index)

    # --- Raw features ---
    raw_cols = ['Time', 'MilliSeconds', 'TimeInMilliSecs',
                'ReturnBid1', 'ReturnAsk1', 'DerivativeReturnBid1', 'DerivativeReturnAsk1',
                'BidSize1', 'AskSize1', 'TradeBidSize', 'TradeAskSize',
                'CancelledBidSize', 'CancelledAskSize',
                'TradeBidIndicator', 'TradeAskIndicator',
                'CancelledBidIndicator', 'CancelledAskIndicator',
                'Symbol_encoded']
    for col in raw_cols:
        if col in df.columns:
            feat[col] = df[col].values

    # --- Bid-Ask Spread Features ---
    feat['Spread'] = df['ReturnAsk1'].values - df['ReturnBid1'].values
    feat['Spread_abs'] = np.abs(feat['Spread'].values)
    feat['ReturnBid1_abs'] = np.abs(df['ReturnBid1'].values)
    feat['ReturnAsk1_abs'] = np.abs(df['ReturnAsk1'].values)
    feat['ReturnBid1_sq'] = df['ReturnBid1'].values ** 2
    feat['ReturnAsk1_sq'] = df['ReturnAsk1'].values ** 2
    feat['Return_sum'] = df['ReturnBid1'].values + df['ReturnAsk1'].values
    feat['Return_product'] = df['ReturnBid1'].values * df['ReturnAsk1'].values

    # --- Derivative Features ---
    feat['DerivSpread'] = df['DerivativeReturnAsk1'].values - df['DerivativeReturnBid1'].values
    feat['DerivSpread_abs'] = np.abs(feat['DerivSpread'].values)
    feat['DerivBid_abs'] = np.abs(df['DerivativeReturnBid1'].values)
    feat['DerivAsk_abs'] = np.abs(df['DerivativeReturnAsk1'].values)

    # --- Size Imbalances ---
    feat['BidAskSize_diff'] = df['BidSize1'].values - df['AskSize1'].values
    feat['BidAskSize_ratio'] = df['BidSize1'].values / (df['AskSize1'].values + 1e-10)
    feat['TradeBidAsk_diff'] = df['TradeBidSize'].values - df['TradeAskSize'].values
    feat['CancelBidAsk_diff'] = df['CancelledBidSize'].values - df['CancelledAskSize'].values
    feat['TradeIndicator_diff'] = df['TradeBidIndicator'].values - df['TradeAskIndicator'].values
    feat['CancelIndicator_diff'] = df['CancelledBidIndicator'].values - df['CancelledAskIndicator'].values

    # --- Total Activity ---
    feat['Total_size'] = df['BidSize1'].values + df['AskSize1'].values
    feat['Total_trade'] = df['TradeBidSize'].values + df['TradeAskSize'].values
    feat['Total_cancel'] = df['CancelledBidSize'].values + df['CancelledAskSize'].values
    feat['Total_indicator'] = (df['TradeBidIndicator'].values + df['TradeAskIndicator'].values +
                               df['CancelledBidIndicator'].values + df['CancelledAskIndicator'].values)

    # --- Temporal Features ---
    feat['TimeNorm'] = df['TimeInMilliSecs'].values / df['TimeInMilliSecs'].max()

    feat['TimeDelta'] = 0.0
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym
        idx = df.index[mask]
        td = df.loc[mask, 'TimeInMilliSecs'].diff().fillna(0).values
        feat.loc[idx, 'TimeDelta'] = td
    feat['TimeDelta_inv'] = 1.0 / (feat['TimeDelta'].values + 1.0)

    time_vals = df['Time'].values
    feat['IsMarketOpen'] = ((time_vals >= 93000) & (time_vals <= 93300)).astype(float)
    feat['IsMarketClose'] = ((time_vals >= 155700) & (time_vals <= 160000)).astype(float)

    # --- Rolling Features (per symbol, windows 10/50/100/500) ---
    windows = [10, 50, 100, 500]  # V2: added 500 for long manipulation episodes
    roll_cols = ['ReturnBid1', 'ReturnAsk1', 'Spread', 'DerivativeReturnBid1', 'DerivativeReturnAsk1',
                 'BidSize1', 'AskSize1', 'TradeBidSize', 'TradeAskSize']

    print("  Computing rolling features...")
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym
        idx = df.index[mask]

        for col in roll_cols:
            series = feat.loc[idx, col] if col == 'Spread' else df.loc[idx, col]
            for w in windows:
                rolling = series.rolling(window=w, min_periods=1)
                feat.loc[idx, f'{col}_rmean_{w}'] = rolling.mean().values
                feat.loc[idx, f'{col}_rstd_{w}'] = rolling.std().fillna(0).values

        # Event rate
        td_series = feat.loc[idx, 'TimeDelta']
        for w in windows:
            rolling_td = td_series.rolling(window=w, min_periods=1)
            feat.loc[idx, f'EventRate_{w}'] = 1.0 / (rolling_td.mean().values + 1.0)
            feat.loc[idx, f'TimeDelta_rstd_{w}'] = rolling_td.std().fillna(0).values

        # Sign change count
        bid_sign = np.sign(df.loc[idx, 'ReturnBid1'])
        ask_sign = np.sign(df.loc[idx, 'ReturnAsk1'])
        bid_change = (bid_sign.diff().abs() > 0).astype(float)
        ask_change = (ask_sign.diff().abs() > 0).astype(float)
        for w in windows:
            feat.loc[idx, f'BidSignChange_{w}'] = bid_change.rolling(w, min_periods=1).sum().values
            feat.loc[idx, f'AskSignChange_{w}'] = ask_change.rolling(w, min_periods=1).sum().values

        # Momentum runs
        bid_dir = np.sign(df.loc[idx, 'ReturnBid1'].values)
        run_length = np.zeros(len(bid_dir))
        for i in range(1, len(bid_dir)):
            if bid_dir[i] == bid_dir[i-1] and bid_dir[i] != 0:
                run_length[i] = run_length[i-1] + 1
        feat.loc[idx, 'BidRunLength'] = run_length

        # --- V2 NEW: Rolling skewness & kurtosis ---
        for col in ['ReturnBid1', 'ReturnAsk1', 'Spread']:
            series = feat.loc[idx, col] if col == 'Spread' else df.loc[idx, col]
            for w in [50, 100]:
                feat.loc[idx, f'{col}_rskew_{w}'] = series.rolling(w, min_periods=10).skew().fillna(0).values
                feat.loc[idx, f'{col}_rkurt_{w}'] = series.rolling(w, min_periods=10).kurt().fillna(0).values

        # --- V2 NEW: Ratio features (current / rolling mean) ---
        for col in ['ReturnBid1_abs', 'ReturnAsk1_abs', 'Spread_abs']:
            series = feat.loc[idx, col]
            for w in [50, 100]:
                rmean = series.rolling(w, min_periods=1).mean()
                feat.loc[idx, f'{col}_ratio_{w}'] = (series / (rmean + 1e-10)).values

        for col in ['TradeBidSize', 'TradeAskSize', 'Total_cancel']:
            if col in ['TradeBidSize', 'TradeAskSize']:
                series = df.loc[idx, col]
            else:
                series = feat.loc[idx, col]
            for w in [50, 100]:
                rmean = series.rolling(w, min_periods=1).mean()
                feat.loc[idx, f'{col}_ratio_{w}'] = (series / (rmean + 1e-10)).values

        # --- V2 NEW: Cumulative return sums (directional pressure) ---
        for col in ['ReturnBid1', 'ReturnAsk1']:
            series = df.loc[idx, col]
            for w in [50, 100, 500]:
                feat.loc[idx, f'{col}_cumsum_{w}'] = series.rolling(w, min_periods=1).sum().values

    # --- Z-scores relative to rolling stats ---
    for col in ['ReturnBid1', 'ReturnAsk1', 'Spread']:
        raw = feat[col] if col == 'Spread' else df[col]
        for w in [50, 100]:
            feat[f'{col}_zscore_{w}'] = ((raw.values - feat[f'{col}_rmean_{w}'].values) /
                                         (feat[f'{col}_rstd_{w}'].values + 1e-10))

    # --- Interaction Features ---
    feat['Spread_x_EventRate'] = feat['Spread_abs'].values * feat.get('EventRate_50', pd.Series(0)).values
    feat['Return_x_TimeDelta'] = (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values) * feat['TimeDelta_inv'].values
    feat['Size_x_Return'] = feat['Total_size'].values * (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values)
    feat['Cancel_x_Spread'] = feat['Total_cancel'].values * feat['Spread_abs'].values

    # Clean up
    feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    feat.fillna(0, inplace=True)

    print(f"  Total features: {feat.shape[1]}")
    return feat


# Engineer features for all datasets
print("\nProcessing TRAIN...")
t0 = time.time()
train_feat = engineer_features(train)
print(f"  Done in {time.time()-t0:.1f}s")

print("\nProcessing VAL...")
t0 = time.time()
val_feat = engineer_features(val)
print(f"  Done in {time.time()-t0:.1f}s")

print("\nProcessing TEST...")
t0 = time.time()
test_feat = engineer_features(test)
print(f"  Done in {time.time()-t0:.1f}s")

# Align columns
common_cols = sorted(set(train_feat.columns) & set(val_feat.columns) & set(test_feat.columns))
train_feat = train_feat[common_cols]
val_feat = val_feat[common_cols]
test_feat = test_feat[common_cols]
print(f"\nAligned feature columns: {len(common_cols)}")


# %% ============================================================
# SECTION 4: SCALING (preserve unscaled copy for OOD)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 4: SCALING")
print("=" * 60)

# Keep unscaled copy for OOD computation (clipping destroys extreme value signal)
train_unscaled = train_feat.values.astype(np.float32)
val_unscaled = val_feat.values.astype(np.float32)
test_unscaled = test_feat.values.astype(np.float32)

# Scale features (fit on train only)
scaler = StandardScaler()
train_scaled = np.clip(scaler.fit_transform(train_unscaled), -10, 10)
val_scaled = np.clip(scaler.transform(val_unscaled), -10, 10)
test_scaled = np.clip(scaler.transform(test_unscaled), -10, 10)

print(f"Train: {train_scaled.shape}, Val: {val_scaled.shape}, Test: {test_scaled.shape}")

# Free memory
del train_feat, val_feat, test_feat
import gc; gc.collect()


# %% ============================================================
# SECTION 5: UNSUPERVISED ANOMALY SCORES
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: UNSUPERVISED ANOMALY SCORES (5 methods)")
print("=" * 60)

all_test_scores = {}
all_val_scores = {}

# --------------------------------------------------
# Score 1: Out-of-Distribution (OOD) Score
# --------------------------------------------------
print("\n--- Score 1: Out-of-Distribution (OOD) ---")
t0 = time.time()

# Compute training distribution percentiles (on UNSCALED features)
n_features = train_unscaled.shape[1]
train_p01 = np.percentile(train_unscaled, 1, axis=0)
train_p05 = np.percentile(train_unscaled, 5, axis=0)
train_p95 = np.percentile(train_unscaled, 95, axis=0)
train_p99 = np.percentile(train_unscaled, 99, axis=0)
train_range = train_p99 - train_p01 + 1e-10

def compute_ood_scores(X_unscaled):
    """Compute per-feature OOD scores: how far outside training [p01, p99] range."""
    ood = np.zeros_like(X_unscaled)
    for i in range(X_unscaled.shape[1]):
        above = np.maximum(X_unscaled[:, i] - train_p99[i], 0) / train_range[i]
        below = np.maximum(train_p01[i] - X_unscaled[:, i], 0) / train_range[i]
        ood[:, i] = np.maximum(above, below)
    # Aggregate
    ood_mean = np.mean(ood, axis=1)
    ood_max = np.max(ood, axis=1)
    ood_count = np.sum(ood > 0.5, axis=1).astype(float)
    # Combined score (weighted sum of all three)
    combined = 0.4 * ood_mean / (ood_mean.max() + 1e-10) + \
               0.4 * ood_max / (ood_max.max() + 1e-10) + \
               0.2 * ood_count / (ood_count.max() + 1e-10)
    return combined

test_ood = compute_ood_scores(test_unscaled)
val_ood = compute_ood_scores(val_unscaled)

all_test_scores['OOD'] = test_ood
all_val_scores['OOD'] = val_ood
print(f"  Test OOD - mean: {test_ood.mean():.4f}, p95: {np.percentile(test_ood, 95):.4f}, "
      f"p99: {np.percentile(test_ood, 99):.4f}")
print(f"  Val OOD  - mean: {val_ood.mean():.4f}, p95: {np.percentile(val_ood, 95):.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

# Free unscaled memory
del train_unscaled, val_unscaled, test_unscaled
gc.collect()


# --------------------------------------------------
# Score 2: Isolation Forest
# --------------------------------------------------
print("\n--- Score 2: Isolation Forest ---")
t0 = time.time()

# Subsample for training
train_sub_idx = np.random.choice(len(train_scaled), min(200000, len(train_scaled)), replace=False)
iso = IsolationForest(n_estimators=500, max_samples=10000,
                       contamination='auto', random_state=42, n_jobs=-1)
iso.fit(train_scaled[train_sub_idx])

test_iso = -iso.score_samples(test_scaled)   # Higher = more anomalous
val_iso = -iso.score_samples(val_scaled)

all_test_scores['IsoForest'] = test_iso
all_val_scores['IsoForest'] = val_iso
print(f"  Test IsoForest - mean: {test_iso.mean():.4f}, p95: {np.percentile(test_iso, 95):.4f}")
print(f"  Val IsoForest  - mean: {val_iso.mean():.4f}, p95: {np.percentile(val_iso, 95):.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

pickle.dump(iso, open('models/iso_forest_v2.pkl', 'wb'))


# --------------------------------------------------
# Score 3: PCA Reconstruction Error
# --------------------------------------------------
print("\n--- Score 3: PCA Reconstruction Error ---")
t0 = time.time()

pca = PCA(n_components=30, random_state=42)
pca.fit(train_scaled[train_sub_idx])

def pca_recon_error(X):
    X_proj = pca.transform(X)
    X_recon = pca.inverse_transform(X_proj)
    return np.mean((X - X_recon) ** 2, axis=1)

test_pca_err = pca_recon_error(test_scaled)
val_pca_err = pca_recon_error(val_scaled)

all_test_scores['PCA'] = test_pca_err
all_val_scores['PCA'] = val_pca_err
print(f"  Test PCA error - mean: {test_pca_err.mean():.4f}, p95: {np.percentile(test_pca_err, 95):.4f}")
print(f"  Val PCA error  - mean: {val_pca_err.mean():.4f}, p95: {np.percentile(val_pca_err, 95):.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

pickle.dump(pca, open('models/pca_v2.pkl', 'wb'))


# --------------------------------------------------
# Score 4: Mean Absolute Z-Score
# --------------------------------------------------
print("\n--- Score 4: Mean Absolute Z-Score ---")
t0 = time.time()

# Z-scores relative to training distribution
train_mean = train_scaled.mean(axis=0)
train_std = train_scaled.std(axis=0) + 1e-10

def mean_abs_zscore(X):
    z = np.abs((X - train_mean) / train_std)
    return np.mean(z, axis=1)

test_zscore = mean_abs_zscore(test_scaled)
val_zscore = mean_abs_zscore(val_scaled)

all_test_scores['ZScore'] = test_zscore
all_val_scores['ZScore'] = val_zscore
print(f"  Test Z-Score - mean: {test_zscore.mean():.4f}, p95: {np.percentile(test_zscore, 95):.4f}")
print(f"  Val Z-Score  - mean: {val_zscore.mean():.4f}, p95: {np.percentile(val_zscore, 95):.4f}")
print(f"  Time: {time.time()-t0:.1f}s")


# --------------------------------------------------
# Score 5: Mahalanobis Distance (in PCA space)
# --------------------------------------------------
print("\n--- Score 5: Mahalanobis Distance ---")
t0 = time.time()

train_pca_proj = pca.transform(train_scaled[train_sub_idx])
pca_center = train_pca_proj.mean(axis=0)
pca_cov = np.cov(train_pca_proj.T)
# Regularize covariance to ensure invertibility
pca_cov_inv = np.linalg.inv(pca_cov + 1e-6 * np.eye(pca_cov.shape[0]))

def mahal_distance(X):
    X_pca = pca.transform(X)
    diff = X_pca - pca_center
    # Vectorized Mahalanobis: sqrt(diff @ cov_inv @ diff.T) per row
    return np.sqrt(np.sum(diff @ pca_cov_inv * diff, axis=1))

test_mahal = mahal_distance(test_scaled)
val_mahal = mahal_distance(val_scaled)

all_test_scores['Mahalanobis'] = test_mahal
all_val_scores['Mahalanobis'] = val_mahal
print(f"  Test Mahalanobis - mean: {test_mahal.mean():.4f}, p95: {np.percentile(test_mahal, 95):.4f}")
print(f"  Val Mahalanobis  - mean: {val_mahal.mean():.4f}, p95: {np.percentile(val_mahal, 95):.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

del train_pca_proj
gc.collect()


# %% ============================================================
# SECTION 6: RANK-BASED ENSEMBLE
# ============================================================
print("\n" + "=" * 60)
print("SECTION 6: RANK-BASED ENSEMBLE")
print("=" * 60)

def rank_normalize(scores):
    """Convert to percentile ranks [0, 1]."""
    return stats.rankdata(scores) / len(scores)

# Rank-normalize each score within test set
components = ['OOD', 'IsoForest', 'PCA', 'ZScore', 'Mahalanobis']
test_ranks = {}
val_ranks = {}

print("\nComponent score correlations on test set:")
for name in components:
    test_ranks[name] = rank_normalize(all_test_scores[name])
    val_ranks[name] = rank_normalize(all_val_scores[name])

# Print correlation matrix
rank_df = pd.DataFrame({n: test_ranks[n] for n in components})
print(rank_df.corr().round(3).to_string())

# Equal-weighted ensemble
weights = {name: 1.0 / len(components) for name in components}
print(f"\nWeights: {weights}")

final_test_scores = np.zeros(len(test_scaled))
final_val_scores = np.zeros(len(val_scaled))
for name in components:
    final_test_scores += weights[name] * test_ranks[name]
    final_val_scores += weights[name] * val_ranks[name]

print(f"\nFinal ensemble test scores:")
print(f"  Mean:   {final_test_scores.mean():.4f}")
print(f"  Std:    {final_test_scores.std():.4f}")
print(f"  Median: {np.median(final_test_scores):.4f}")
print(f"  P95:    {np.percentile(final_test_scores, 95):.4f}")
print(f"  P99:    {np.percentile(final_test_scores, 99):.4f}")

print(f"\nFinal ensemble val scores (should be low):")
print(f"  Mean:   {final_val_scores.mean():.4f}")
print(f"  P95:    {np.percentile(final_val_scores, 95):.4f}")
print(f"  P99:    {np.percentile(final_val_scores, 99):.4f}")


# %% ============================================================
# SECTION 7: GENERATE SUBMISSION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 7: GENERATE SUBMISSION")
print("=" * 60)

submission = pd.DataFrame({
    'ID': test_ids,
    'TARGET': final_test_scores
})
submission.to_csv('submission.csv', index=False, float_format='%.10f')
print(f"Saved submission.csv ({len(submission)} rows)")
print(f"\nFirst 10 rows:\n{submission.head(10)}")
print(f"\nScore distribution:")
print(f"  Fraction > 0.5:  {(final_test_scores > 0.5).mean():.4f}")
print(f"  Fraction > 0.7:  {(final_test_scores > 0.7).mean():.4f}")
print(f"  Fraction > 0.9:  {(final_test_scores > 0.9).mean():.4f}")
print(f"  Fraction < 0.3:  {(final_test_scores < 0.3).mean():.4f}")


# %% ============================================================
# SECTION 8: VISUALIZATIONS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 8: VISUALIZATIONS")
print("=" * 60)

# --- Plot 1: Per-component score distributions (test) ---
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, name in enumerate(components):
    axes[i].hist(all_test_scores[name], bins=150, alpha=0.7, color='steelblue', edgecolor='none')
    axes[i].set_title(f'{name}\nTest mean={all_test_scores[name].mean():.4f}', fontsize=10)
    axes[i].set_xlabel('Score')

# Final ensemble
axes[5].hist(final_test_scores, bins=150, alpha=0.7, color='darkorange', edgecolor='none')
axes[5].set_title(f'ENSEMBLE (Final)\nTest mean={final_test_scores.mean():.4f}', fontsize=10)
axes[5].set_xlabel('Score')
plt.tight_layout()
plt.show()

# --- Plot 2: Component correlation heatmap ---
fig, ax = plt.subplots(figsize=(8, 6))
corr = pd.DataFrame({n: test_ranks[n] for n in components}).corr()
sns.heatmap(corr, annot=True, fmt='.3f', cmap='coolwarm', ax=ax, vmin=0, vmax=1)
ax.set_title('Component Score Correlations (Rank-Normalized)')
plt.tight_layout()
plt.show()

# --- Plot 3: Final ensemble distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(final_test_scores, bins=200, alpha=0.7, color='steelblue', edgecolor='none')
ax.axvline(0.5, color='red', linestyle='--', lw=1.5, label='0.5')
ax.axvline(0.7, color='orange', linestyle='--', lw=1.5, label='0.7')
ax.set_xlabel('Anomaly Score (Ensemble)')
ax.set_ylabel('Count')
ax.set_title('Final Submission Score Distribution')
ax.legend()
plt.tight_layout()
plt.show()

# --- Plot 4: Val vs Test comparison ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(final_val_scores, bins=100, alpha=0.7, color='green', edgecolor='none')
axes[0].set_title(f'Validation Ensemble Scores (all normal)\nMean={final_val_scores.mean():.4f}')
axes[0].set_xlabel('Ensemble Score')
axes[1].hist(final_test_scores, bins=100, alpha=0.7, color='steelblue', edgecolor='none')
axes[1].set_title(f'Test Ensemble Scores (normal + anomalies)\nMean={final_test_scores.mean():.4f}')
axes[1].set_xlabel('Ensemble Score')
plt.tight_layout()
plt.show()


# %% ============================================================
# SECTION 9: SAVE MODEL ARTIFACTS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 9: SAVE MODEL ARTIFACTS")
print("=" * 60)

pickle.dump(scaler, open('models/scaler_v2.pkl', 'wb'))
pickle.dump(common_cols, open('models/feature_columns_v2.pkl', 'wb'))
pickle.dump({'train_mean': train_mean, 'train_std': train_std,
             'pca_center': pca_center, 'pca_cov_inv': pca_cov_inv},
            open('models/stats_v2.pkl', 'wb'))

print("Saved: models/scaler_v2.pkl, models/feature_columns_v2.pkl, models/stats_v2.pkl")
print("Saved: models/iso_forest_v2.pkl, models/pca_v2.pkl")

print("\n" + "=" * 60)
print("DONE — V2 Unsupervised Ensemble trained and submission generated.")
print("=" * 60)
