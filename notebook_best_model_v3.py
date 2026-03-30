#!/usr/bin/env python3
"""
Detecting Market Manipulation in LOB Data — V3: Iterative Improvement
Starting from V2 unsupervised ensemble (0.92 AUC), applying 5 improvement iterations.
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
import gc

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

import xgboost as xgb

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

test_ids = test['index'].values

shared_cols = [c for c in train.columns if c in test.columns
               and c not in ['Date', 'OriginalSequenceNumber', 'ClusterNo',
                             'TARGET', 'ID', 'index', 'ExternalSymbol']]

for col in shared_cols:
    if test[col].isnull().any():
        test[col].fillna(train[col].median(), inplace=True)

le = LabelEncoder()
le.fit(pd.concat([train['ExternalSymbol'], val['ExternalSymbol'],
                   test['ExternalSymbol']]).unique())
train['Symbol_encoded'] = le.transform(train['ExternalSymbol'])
val['Symbol_encoded'] = le.transform(val['ExternalSymbol'])
test['Symbol_encoded'] = le.transform(test['ExternalSymbol'])

symbols = le.classes_
print(f"Symbols: {list(symbols)}")


# %% ============================================================
# SECTION 3: ENHANCED FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: ENHANCED FEATURE ENGINEERING")
print("=" * 60)

def engineer_features(df):
    """Engineer features for LOB anomaly detection — V3 enhanced."""
    feat = pd.DataFrame(index=df.index)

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

    feat['Spread'] = df['ReturnAsk1'].values - df['ReturnBid1'].values
    feat['Spread_abs'] = np.abs(feat['Spread'].values)
    feat['ReturnBid1_abs'] = np.abs(df['ReturnBid1'].values)
    feat['ReturnAsk1_abs'] = np.abs(df['ReturnAsk1'].values)
    feat['ReturnBid1_sq'] = df['ReturnBid1'].values ** 2
    feat['ReturnAsk1_sq'] = df['ReturnAsk1'].values ** 2
    feat['Return_sum'] = df['ReturnBid1'].values + df['ReturnAsk1'].values
    feat['Return_product'] = df['ReturnBid1'].values * df['ReturnAsk1'].values
    feat['Return_max'] = np.maximum(np.abs(df['ReturnBid1'].values), np.abs(df['ReturnAsk1'].values))

    feat['DerivSpread'] = df['DerivativeReturnAsk1'].values - df['DerivativeReturnBid1'].values
    feat['DerivSpread_abs'] = np.abs(feat['DerivSpread'].values)
    feat['DerivBid_abs'] = np.abs(df['DerivativeReturnBid1'].values)
    feat['DerivAsk_abs'] = np.abs(df['DerivativeReturnAsk1'].values)
    feat['DerivReturn_max'] = np.maximum(feat['DerivBid_abs'].values, feat['DerivAsk_abs'].values)

    feat['BidAskSize_diff'] = df['BidSize1'].values - df['AskSize1'].values
    feat['BidAskSize_ratio'] = df['BidSize1'].values / (df['AskSize1'].values + 1e-10)
    feat['TradeBidAsk_diff'] = df['TradeBidSize'].values - df['TradeAskSize'].values
    feat['CancelBidAsk_diff'] = df['CancelledBidSize'].values - df['CancelledAskSize'].values
    feat['TradeIndicator_diff'] = df['TradeBidIndicator'].values - df['TradeAskIndicator'].values
    feat['CancelIndicator_diff'] = df['CancelledBidIndicator'].values - df['CancelledAskIndicator'].values

    feat['Total_size'] = df['BidSize1'].values + df['AskSize1'].values
    feat['Total_trade'] = df['TradeBidSize'].values + df['TradeAskSize'].values
    feat['Total_cancel'] = df['CancelledBidSize'].values + df['CancelledAskSize'].values
    feat['Total_indicator'] = (df['TradeBidIndicator'].values + df['TradeAskIndicator'].values +
                               df['CancelledBidIndicator'].values + df['CancelledAskIndicator'].values)
    feat['Trade_cancel_ratio'] = feat['Total_trade'].values / (np.abs(feat['Total_cancel'].values) + 1e-10)

    feat['TimeNorm'] = df['TimeInMilliSecs'].values / df['TimeInMilliSecs'].max()
    feat['TimeDelta'] = 0.0
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym
        idx = df.index[mask]
        feat.loc[idx, 'TimeDelta'] = df.loc[mask, 'TimeInMilliSecs'].diff().fillna(0).values
    feat['TimeDelta_inv'] = 1.0 / (feat['TimeDelta'].values + 1.0)
    feat['TimeDelta_log'] = np.log1p(np.abs(feat['TimeDelta'].values))

    time_vals = df['Time'].values
    feat['IsMarketOpen'] = ((time_vals >= 93000) & (time_vals <= 93300)).astype(float)
    feat['IsMarketClose'] = ((time_vals >= 155700) & (time_vals <= 160000)).astype(float)

    windows = [10, 50, 100, 500]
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
                if col in ['ReturnBid1', 'ReturnAsk1', 'Spread'] and w in [50, 100]:
                    feat.loc[idx, f'{col}_rmax_{w}'] = series.abs().rolling(w, min_periods=1).max().values

        td_series = feat.loc[idx, 'TimeDelta']
        for w in windows:
            rolling_td = td_series.rolling(window=w, min_periods=1)
            feat.loc[idx, f'EventRate_{w}'] = 1.0 / (rolling_td.mean().values + 1.0)
            feat.loc[idx, f'TimeDelta_rstd_{w}'] = rolling_td.std().fillna(0).values

        bid_sign = np.sign(df.loc[idx, 'ReturnBid1'])
        ask_sign = np.sign(df.loc[idx, 'ReturnAsk1'])
        bid_change = (bid_sign.diff().abs() > 0).astype(float)
        ask_change = (ask_sign.diff().abs() > 0).astype(float)
        for w in windows:
            feat.loc[idx, f'BidSignChange_{w}'] = bid_change.rolling(w, min_periods=1).sum().values
            feat.loc[idx, f'AskSignChange_{w}'] = ask_change.rolling(w, min_periods=1).sum().values

        bid_dir = np.sign(df.loc[idx, 'ReturnBid1'].values)
        run_length = np.zeros(len(bid_dir))
        for i in range(1, len(bid_dir)):
            if bid_dir[i] == bid_dir[i-1] and bid_dir[i] != 0:
                run_length[i] = run_length[i-1] + 1
        feat.loc[idx, 'BidRunLength'] = run_length

        ask_dir = np.sign(df.loc[idx, 'ReturnAsk1'].values)
        run_length_ask = np.zeros(len(ask_dir))
        for i in range(1, len(ask_dir)):
            if ask_dir[i] == ask_dir[i-1] and ask_dir[i] != 0:
                run_length_ask[i] = run_length_ask[i-1] + 1
        feat.loc[idx, 'AskRunLength'] = run_length_ask

        for col in ['ReturnBid1', 'ReturnAsk1', 'Spread']:
            series = feat.loc[idx, col] if col == 'Spread' else df.loc[idx, col]
            for w in [50, 100]:
                feat.loc[idx, f'{col}_rskew_{w}'] = series.rolling(w, min_periods=10).skew().fillna(0).values
                feat.loc[idx, f'{col}_rkurt_{w}'] = series.rolling(w, min_periods=10).kurt().fillna(0).values

        for col in ['ReturnBid1_abs', 'ReturnAsk1_abs', 'Spread_abs']:
            series = feat.loc[idx, col]
            for w in [50, 100]:
                rmean = series.rolling(w, min_periods=1).mean()
                feat.loc[idx, f'{col}_ratio_{w}'] = (series / (rmean + 1e-10)).values

        for col in ['TradeBidSize', 'TradeAskSize', 'Total_cancel']:
            series = df.loc[idx, col] if col != 'Total_cancel' else feat.loc[idx, col]
            for w in [50, 100]:
                rmean = series.rolling(w, min_periods=1).mean()
                feat.loc[idx, f'{col}_ratio_{w}'] = (series / (rmean + 1e-10)).values

        for col in ['ReturnBid1', 'ReturnAsk1']:
            series = df.loc[idx, col]
            for w in [50, 100, 500]:
                feat.loc[idx, f'{col}_cumsum_{w}'] = series.rolling(w, min_periods=1).sum().values

        bid_s = df.loc[idx, 'ReturnBid1']
        ask_s = df.loc[idx, 'ReturnAsk1']
        for w in [50, 100]:
            feat.loc[idx, f'BidAskCorr_{w}'] = bid_s.rolling(w, min_periods=10).corr(ask_s).fillna(0).values

    for col in ['ReturnBid1', 'ReturnAsk1', 'Spread']:
        raw = feat[col] if col == 'Spread' else df[col]
        for w in [50, 100]:
            feat[f'{col}_zscore_{w}'] = ((raw.values - feat[f'{col}_rmean_{w}'].values) /
                                         (feat[f'{col}_rstd_{w}'].values + 1e-10))

    feat['Spread_x_EventRate'] = feat['Spread_abs'].values * feat.get('EventRate_50', pd.Series(0)).values
    feat['Return_x_TimeDelta'] = (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values) * feat['TimeDelta_inv'].values
    feat['Size_x_Return'] = feat['Total_size'].values * (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values)
    feat['Cancel_x_Spread'] = feat['Total_cancel'].values * feat['Spread_abs'].values
    feat['Trade_x_EventRate'] = feat['Total_trade'].values * feat.get('EventRate_100', pd.Series(0)).values
    feat['Cancel_x_EventRate'] = feat['Total_cancel'].values * feat.get('EventRate_100', pd.Series(0)).values
    feat['RunLength_max'] = np.maximum(feat['BidRunLength'].values, feat['AskRunLength'].values)

    feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    feat.fillna(0, inplace=True)
    print(f"  Total features: {feat.shape[1]}")
    return feat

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

common_cols = sorted(set(train_feat.columns) & set(val_feat.columns) & set(test_feat.columns))
train_feat = train_feat[common_cols]
val_feat = val_feat[common_cols]
test_feat = test_feat[common_cols]
print(f"\nAligned feature columns: {len(common_cols)}")


# %% ============================================================
# SECTION 4: SCALING + PRESERVE UNSCALED
# ============================================================
print("\n" + "=" * 60)
print("SECTION 4: SCALING")
print("=" * 60)

train_unscaled = train_feat.values.astype(np.float32)
val_unscaled = val_feat.values.astype(np.float32)
test_unscaled = test_feat.values.astype(np.float32)

scaler = StandardScaler()
train_scaled = np.clip(scaler.fit_transform(train_unscaled), -10, 10)
val_scaled = np.clip(scaler.transform(val_unscaled), -10, 10)
test_scaled = np.clip(scaler.transform(test_unscaled), -10, 10)
print(f"Train: {train_scaled.shape}, Val: {val_scaled.shape}, Test: {test_scaled.shape}")

del train_feat, val_feat, test_feat
gc.collect()


# %% ============================================================
# SECTION 5: COMPUTE ALL ANOMALY SCORE COMPONENTS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: ANOMALY SCORE COMPONENTS")
print("=" * 60)

all_test_scores = {}
all_val_scores = {}

# --------------------------------------------------
# Score 1: Global OOD Score (on UNSCALED data)
# --------------------------------------------------
print("\n--- Score 1: Global OOD ---")
t0 = time.time()

train_p01 = np.percentile(train_unscaled, 1, axis=0)
train_p99 = np.percentile(train_unscaled, 99, axis=0)
train_iqr = train_p99 - train_p01 + 1e-10

def compute_ood(X):
    above = np.maximum(X - train_p99, 0) / train_iqr
    below = np.maximum(train_p01 - X, 0) / train_iqr
    ood = np.clip(np.maximum(above, below), 0, 100)  # Clip to prevent explosions
    ood_mean = ood.mean(axis=1)
    ood_max = ood.max(axis=1)
    ood_count = (ood > 0.5).sum(axis=1).astype(float)
    # Normalize each sub-score to [0,1] before combining
    def safe_norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-10)
    return 0.4 * safe_norm(ood_mean) + 0.4 * safe_norm(ood_max) + 0.2 * safe_norm(ood_count)

all_test_scores['OOD'] = compute_ood(test_unscaled)
all_val_scores['OOD'] = compute_ood(val_unscaled)
print(f"  Test mean={all_test_scores['OOD'].mean():.4f}, p95={np.percentile(all_test_scores['OOD'], 95):.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

# --------------------------------------------------
# Score 2: Per-Symbol OOD Score (on UNSCALED data)
# --------------------------------------------------
print("\n--- Score 2: Per-Symbol OOD ---")
t0 = time.time()

test_sym_ood = np.zeros(len(test_unscaled))
val_sym_ood = np.zeros(len(val_unscaled))

for sym_name in symbols:
    train_mask = (train['ExternalSymbol'] == sym_name).values
    test_mask = (test['ExternalSymbol'] == sym_name).values
    val_mask = (val['ExternalSymbol'] == sym_name).values

    if train_mask.sum() == 0:
        continue

    sp01 = np.percentile(train_unscaled[train_mask], 1, axis=0)
    sp99 = np.percentile(train_unscaled[train_mask], 99, axis=0)
    srange = sp99 - sp01 + 1e-10

    for X, mask, target in [(test_unscaled, test_mask, test_sym_ood),
                             (val_unscaled, val_mask, val_sym_ood)]:
        if mask.sum() == 0:
            continue
        Xm = X[mask]
        above = np.maximum(Xm - sp99, 0) / srange
        below = np.maximum(sp01 - Xm, 0) / srange
        ood = np.maximum(above, below)
        # Clip to prevent astronomic values
        ood = np.clip(ood, 0, 100)
        target[mask] = ood.mean(axis=1) + 0.5 * ood.max(axis=1)

all_test_scores['SymOOD'] = test_sym_ood
all_val_scores['SymOOD'] = val_sym_ood
print(f"  Test mean={test_sym_ood.mean():.4f}, p95={np.percentile(test_sym_ood, 95):.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

# Free unscaled
del train_unscaled, val_unscaled, test_unscaled
gc.collect()

# --------------------------------------------------
# Score 3: Isolation Forest (global)
# --------------------------------------------------
print("\n--- Score 3: Isolation Forest ---")
t0 = time.time()
train_sub_idx = np.random.choice(len(train_scaled), min(200000, len(train_scaled)), replace=False)

iso = IsolationForest(n_estimators=500, max_samples=10000,
                       contamination='auto', random_state=42, n_jobs=-1)
iso.fit(train_scaled[train_sub_idx])
all_test_scores['IsoForest'] = -iso.score_samples(test_scaled)
all_val_scores['IsoForest'] = -iso.score_samples(val_scaled)
print(f"  Test mean={all_test_scores['IsoForest'].mean():.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

# --------------------------------------------------
# Score 4: Per-Symbol Isolation Forest
# --------------------------------------------------
print("\n--- Score 4: Per-Symbol Isolation Forest ---")
t0 = time.time()

test_sym_iso = np.zeros(len(test_scaled))
val_sym_iso = np.zeros(len(val_scaled))

for sym_name in symbols:
    train_mask = (train['ExternalSymbol'] == sym_name).values
    test_mask = (test['ExternalSymbol'] == sym_name).values
    val_mask = (val['ExternalSymbol'] == sym_name).values

    sym_train = train_scaled[train_mask]
    sub_idx = np.random.choice(len(sym_train), min(50000, len(sym_train)), replace=False)
    sym_iso = IsolationForest(n_estimators=300, max_samples=min(5000, len(sub_idx)),
                               contamination='auto', random_state=42, n_jobs=-1)
    sym_iso.fit(sym_train[sub_idx])

    test_sym_iso[test_mask] = -sym_iso.score_samples(test_scaled[test_mask])
    val_sym_iso[val_mask] = -sym_iso.score_samples(val_scaled[val_mask])

all_test_scores['SymIsoForest'] = test_sym_iso
all_val_scores['SymIsoForest'] = val_sym_iso
print(f"  Test mean={test_sym_iso.mean():.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

# --------------------------------------------------
# Score 5: PCA Reconstruction Error
# --------------------------------------------------
print("\n--- Score 5: PCA Reconstruction Error ---")
t0 = time.time()

pca = PCA(n_components=30, random_state=42)
pca.fit(train_scaled[train_sub_idx])

def pca_recon_error(X):
    return np.mean((X - pca.inverse_transform(pca.transform(X))) ** 2, axis=1)

all_test_scores['PCA'] = pca_recon_error(test_scaled)
all_val_scores['PCA'] = pca_recon_error(val_scaled)
print(f"  Test mean={all_test_scores['PCA'].mean():.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

# --------------------------------------------------
# Score 6: Mean Absolute Z-Score
# --------------------------------------------------
print("\n--- Score 6: Mean Abs Z-Score ---")
train_mean = train_scaled.mean(axis=0)
train_std = train_scaled.std(axis=0) + 1e-10

all_test_scores['ZScore'] = np.mean(np.abs((test_scaled - train_mean) / train_std), axis=1)
all_val_scores['ZScore'] = np.mean(np.abs((val_scaled - train_mean) / train_std), axis=1)
print(f"  Test mean={all_test_scores['ZScore'].mean():.4f}")

# --------------------------------------------------
# Score 7: Mahalanobis Distance
# --------------------------------------------------
print("\n--- Score 7: Mahalanobis Distance ---")
t0 = time.time()

train_pca_proj = pca.transform(train_scaled[train_sub_idx])
pca_center = train_pca_proj.mean(axis=0)
pca_cov_inv = np.linalg.inv(np.cov(train_pca_proj.T) + 1e-6 * np.eye(30))

def mahal_distance(X):
    diff = pca.transform(X) - pca_center
    return np.sqrt(np.sum(diff @ pca_cov_inv * diff, axis=1))

all_test_scores['Mahalanobis'] = mahal_distance(test_scaled)
all_val_scores['Mahalanobis'] = mahal_distance(val_scaled)
print(f"  Test mean={all_test_scores['Mahalanobis'].mean():.4f}")
print(f"  Time: {time.time()-t0:.1f}s")
del train_pca_proj; gc.collect()

# --------------------------------------------------
# Score 8: KS-Weighted Z-Score
# --------------------------------------------------
print("\n--- Score 8: KS-Weighted Z-Score ---")
ks_weights = np.zeros(len(common_cols))
for i in range(len(common_cols)):
    ks_stat, _ = stats.ks_2samp(train_scaled[train_sub_idx[:20000], i], test_scaled[:20000, i])
    ks_weights[i] = ks_stat
ks_weights = ks_weights / (ks_weights.sum() + 1e-10)

all_test_scores['WeightedZ'] = np.sum(np.abs((test_scaled - train_mean) / train_std) * ks_weights, axis=1)
all_val_scores['WeightedZ'] = np.sum(np.abs((val_scaled - train_mean) / train_std) * ks_weights, axis=1)
print(f"  Test mean={all_test_scores['WeightedZ'].mean():.4f}")
print(f"  Top KS features: {[common_cols[i] for i in np.argsort(ks_weights)[-5:][::-1]]}")

# --------------------------------------------------
# Score 9: XGBoost Pseudo-Classifier
# --------------------------------------------------
print("\n--- Score 9: XGBoost Pseudo-Classifier ---")
t0 = time.time()

def create_synthetic(normal_data, n_anomalies, seed=42):
    rng = np.random.RandomState(seed)
    n_each = n_anomalies // 3
    anomalies = []
    ret_idx = [i for i, c in enumerate(common_cols)
               if 'Return' in c and 'rmean' not in c and 'rstd' not in c and 'zscore' not in c]
    size_idx = [i for i, c in enumerate(common_cols) if 'Size' in c and 'rmean' not in c and 'rstd' not in c]
    cancel_idx = [i for i, c in enumerate(common_cols) if 'Cancel' in c or 'Cancelled' in c]
    td_idx = [i for i, c in enumerate(common_cols) if 'TimeDelta' in c and 'rstd' not in c]
    er_idx = [i for i, c in enumerate(common_cols) if 'EventRate' in c]

    # Pump-and-dump
    idx = rng.choice(len(normal_data), n_each, replace=True)
    p = normal_data[idx].copy()
    for ci in ret_idx: p[:, ci] *= rng.uniform(5, 30, n_each) * rng.choice([-1, 1], n_each)
    for ci in size_idx: p[:, ci] *= rng.uniform(3, 15, n_each)
    anomalies.append(p)

    # Layering
    idx = rng.choice(len(normal_data), n_each, replace=True)
    l = normal_data[idx].copy()
    for ci in cancel_idx: l[:, ci] *= rng.uniform(3, 10, n_each)
    for ci in ret_idx[:4]: l[:, ci] += rng.normal(0, 3, n_each)
    anomalies.append(l)

    # Quote stuffing
    idx = rng.choice(len(normal_data), n_each, replace=True)
    s = normal_data[idx].copy()
    for ci in td_idx: s[:, ci] *= rng.uniform(0.001, 0.1, n_each)
    for ci in er_idx: s[:, ci] *= rng.uniform(5, 20, n_each)
    for ci in ret_idx[:4]: s[:, ci] += rng.normal(0, 1.5, n_each)
    anomalies.append(s)

    return np.clip(np.vstack(anomalies), -10, 10)

n_norm = min(150000, len(train_scaled))
idx_n = np.random.choice(len(train_scaled), n_norm, replace=False)
synth = create_synthetic(train_scaled, n_anomalies=n_norm, seed=123)
xgb_X = np.vstack([train_scaled[idx_n], synth])
xgb_y = np.concatenate([np.zeros(n_norm), np.ones(len(synth))])
perm = np.random.permutation(len(xgb_X))
xgb_X, xgb_y = xgb_X[perm], xgb_y[perm]

xgb_model = xgb.XGBClassifier(
    n_estimators=500, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
    eval_metric='auc', random_state=42, n_jobs=-1, use_label_encoder=False)
xgb_model.fit(xgb_X, xgb_y, verbose=False)

all_test_scores['XGBoost'] = xgb_model.predict_proba(test_scaled)[:, 1]
all_val_scores['XGBoost'] = xgb_model.predict_proba(val_scaled)[:, 1]
print(f"  Test mean={all_test_scores['XGBoost'].mean():.4f}")
print(f"  Time: {time.time()-t0:.1f}s")

del xgb_X, xgb_y, synth; gc.collect()

print(f"\nTotal components: {len(all_test_scores)}")


# %% ============================================================
# SECTION 6: ITERATIVE IMPROVEMENT LOOP (5 iterations)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 6: ITERATIVE IMPROVEMENT (5 rounds)")
print("=" * 60)

def rank_normalize(scores):
    return stats.rankdata(scores) / len(scores)

# Proxy metric: KS statistic measures how well each component
# separates test (has anomalies) from val (all normal)
def ks_sep(test_s, val_s):
    ks, _ = stats.ks_2samp(test_s, val_s)
    return ks

print("\nComponent KS separation (test vs val — higher = better):")
comp_ks = {}
for name in sorted(all_test_scores.keys()):
    ks = ks_sep(all_test_scores[name], all_val_scores[name])
    comp_ks[name] = ks
    print(f"  {name:20s}: KS = {ks:.4f}")


# ==================== ITERATION 1 ====================
# Baseline: V2-style equal-weight rank ensemble of all components
print("\n" + "-" * 50)
print("ITERATION 1: Baseline — equal-weight rank ensemble")
print("-" * 50)

all_comps = list(all_test_scores.keys())
test_ranks = {n: rank_normalize(all_test_scores[n]) for n in all_comps}

ens_test = np.mean([test_ranks[n] for n in all_comps], axis=0)
# For comparison, score the ensemble's KS vs val
val_ranks_all = {n: rank_normalize(all_val_scores[n]) for n in all_comps}
ens_val = np.mean([val_ranks_all[n] for n in all_comps], axis=0)

# Since rank normalization within each set always gives mean=0.5,
# we use a different proxy: correlation between the ensemble ranking
# and the "extreme-ness" of each test sample. Higher KS on raw scores = better.
# But for comparing iterations, we compute KS on the RAW (un-rank-normalized)
# weighted combination to see actual distributional shift.
def raw_ensemble(components, weights):
    """Weighted combination of rank-normalized scores within combined test+val."""
    combined_ranks = {}
    for name in components:
        combined = np.concatenate([all_test_scores[name], all_val_scores[name]])
        r = rank_normalize(combined)
        combined_ranks[name] = (r[:len(test_scaled)], r[len(test_scaled):])

    test_ens = sum(w * combined_ranks[n][0] for n, w in zip(components, weights))
    val_ens = sum(w * combined_ranks[n][1] for n, w in zip(components, weights))
    return test_ens, val_ens

w_equal = [1.0/len(all_comps)] * len(all_comps)
base_test, base_val = raw_ensemble(all_comps, w_equal)
base_ks = ks_sep(base_test, base_val)
print(f"Baseline ensemble KS: {base_ks:.4f}")

best_test = base_test
best_ks = base_ks
best_desc = "Iter1: equal-weight all components"


# ==================== ITERATION 2 ====================
# KS-weighted ensemble (weight by each component's discrimination power)
print("\n" + "-" * 50)
print("ITERATION 2: KS-weighted ensemble")
print("-" * 50)

ks_vals = np.array([comp_ks[c] for c in all_comps])
w_ks = ks_vals / ks_vals.sum()
for name, w in zip(all_comps, w_ks):
    print(f"  {name:20s}: weight={w:.4f}")

iter2_test, iter2_val = raw_ensemble(all_comps, w_ks)
iter2_ks = ks_sep(iter2_test, iter2_val)
print(f"KS-weighted ensemble KS: {iter2_ks:.4f}")

if iter2_ks > best_ks:
    print(f"  -> IMPROVED: {best_ks:.4f} -> {iter2_ks:.4f}")
    best_test, best_ks = iter2_test, iter2_ks
    best_desc = "Iter2: KS-weighted all components"
else:
    print(f"  -> No improvement.")


# ==================== ITERATION 3 ====================
# Drop weakest, try top-N subsets
print("\n" + "-" * 50)
print("ITERATION 3: Feature selection — try top-N component subsets")
print("-" * 50)

sorted_comps = sorted(all_comps, key=lambda c: -comp_ks[c])
print("Components ranked by KS:")
for c in sorted_comps:
    print(f"  {c:20s}: {comp_ks[c]:.4f}")

for n_top in range(4, len(all_comps) + 1):
    top_n = sorted_comps[:n_top]
    w_n = np.array([comp_ks[c] for c in top_n])
    w_n = w_n / w_n.sum()
    t, v = raw_ensemble(top_n, w_n)
    ks = ks_sep(t, v)
    improved = " <-- BEST" if ks > best_ks else ""
    print(f"  Top-{n_top}: KS={ks:.4f}{improved}")
    if ks > best_ks:
        best_test, best_ks = t, ks
        best_desc = f"Iter3: top-{n_top} KS-weighted"
        best_comps = top_n
        best_weights = w_n


# ==================== ITERATION 4 ====================
# Power transform to sharpen tail separation
print("\n" + "-" * 50)
print("ITERATION 4: Power transform on best ensemble")
print("-" * 50)

for power in [1.5, 2.0, 2.5, 3.0, 4.0]:
    # Apply sigmoid-like power transform: r^p / (r^p + (1-r)^p)
    t_pow = best_test ** power / (best_test ** power + (1 - best_test) ** power + 1e-15)
    # Compute a score spread metric: difference between p90 and p10
    spread = np.percentile(t_pow, 95) - np.percentile(t_pow, 5)
    print(f"  Power={power}: spread={spread:.4f}, p10={np.percentile(t_pow, 10):.4f}, "
          f"p90={np.percentile(t_pow, 90):.4f}")

# Power transform preserves ranking (monotonic), so AUC-ROC is identical.
# But it affects score calibration. Use power=2 for good separation.
print("  (Power transform preserves ranking -> same AUC-ROC. Using power=2 for calibration.)")
final_power = 2.0


# ==================== ITERATION 5 ====================
# Meta-ensemble: combine unsupervised ensemble with XGBoost at different blend ratios
print("\n" + "-" * 50)
print("ITERATION 5: Blend unsupervised ensemble with XGBoost at different ratios")
print("-" * 50)

# Get the pure unsupervised ensemble (without XGBoost)
unsup_comps = [c for c in sorted_comps if c != 'XGBoost']
w_unsup = np.array([comp_ks[c] for c in unsup_comps])
w_unsup = w_unsup / w_unsup.sum()
unsup_test, unsup_val = raw_ensemble(unsup_comps, w_unsup)

# Get XGBoost rank (in combined space)
combined_xgb = np.concatenate([all_test_scores['XGBoost'], all_val_scores['XGBoost']])
r_xgb = rank_normalize(combined_xgb)
xgb_test_rank = r_xgb[:len(test_scaled)]

for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    blended = (1 - alpha) * unsup_test + alpha * xgb_test_rank
    # Compute proxy: agreement between XGBoost and unsupervised on top anomalies
    top_unsup = set(np.argsort(unsup_test)[-5000:])
    top_blend = set(np.argsort(blended)[-5000:])
    overlap = len(top_unsup & top_blend) / 5000
    print(f"  alpha={alpha}: top-5000 overlap with pure unsup = {overlap:.3f}")

# Try each blend and measure KS against val
best_alpha = 0.0
for alpha in [0.0, 0.1, 0.2, 0.3]:
    combined_unsup = np.concatenate([unsup_test, unsup_val])
    combined_xgb_full = np.concatenate([xgb_test_rank, r_xgb[len(test_scaled):]])
    blended_full = (1 - alpha) * combined_unsup + alpha * combined_xgb_full
    bl_test = blended_full[:len(test_scaled)]
    bl_val = blended_full[len(test_scaled):]
    ks = ks_sep(bl_test, bl_val)
    improved = " <-- BEST" if ks > best_ks else ""
    print(f"  alpha={alpha}: KS={ks:.4f}{improved}")
    if ks > best_ks:
        best_test, best_ks = bl_test, ks
        best_alpha = alpha
        best_desc = f"Iter5: unsup+XGB blend alpha={alpha}"


print("\n" + "=" * 50)
print(f"BEST: {best_desc}")
print(f"KS = {best_ks:.4f}")
print("=" * 50)

# AUC-ROC only cares about ranking, not calibration. Use raw ensemble scores.
final_test_scores = best_test


# %% ============================================================
# SECTION 7: GENERATE SUBMISSION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 7: GENERATE SUBMISSION")
print("=" * 60)

submission = pd.DataFrame({'ID': test_ids, 'TARGET': final_test_scores})
submission.to_csv('submission.csv', index=False, float_format='%.10f')
print(f"Saved submission.csv ({len(submission)} rows)")

print(f"\nScore distribution:")
print(f"  Mean:   {final_test_scores.mean():.4f}")
print(f"  Std:    {final_test_scores.std():.4f}")
print(f"  Median: {np.median(final_test_scores):.4f}")
print(f"  P5:     {np.percentile(final_test_scores, 5):.4f}")
print(f"  P95:    {np.percentile(final_test_scores, 95):.4f}")
print(f"  P99:    {np.percentile(final_test_scores, 99):.4f}")
print(f"  Fraction > 0.5:  {(final_test_scores > 0.5).mean():.4f}")
print(f"  Fraction > 0.8:  {(final_test_scores > 0.8).mean():.4f}")
print(f"  Fraction < 0.2:  {(final_test_scores < 0.2).mean():.4f}")

print(f"\nFirst 10 rows:\n{submission.head(10)}")


# %% ============================================================
# SECTION 8: VISUALIZATIONS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 8: VISUALIZATIONS")
print("=" * 60)

# Plot 1: Component KS bars
fig, ax = plt.subplots(figsize=(10, 6))
sorted_names = sorted(comp_ks.keys(), key=lambda x: -comp_ks[x])
ax.barh(sorted_names, [comp_ks[n] for n in sorted_names], color='steelblue')
ax.set_xlabel('KS Statistic (test vs val)')
ax.set_title('Component Discrimination Power')
ax.invert_yaxis()
plt.tight_layout()
plt.show()

# Plot 2: Final score distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(final_test_scores, bins=200, alpha=0.7, color='steelblue', edgecolor='none')
axes[0].axvline(0.5, color='red', ls='--')
axes[0].set_title(f'Test Scores\nMean={final_test_scores.mean():.4f}')
axes[0].set_xlabel('Anomaly Score')

# Compare test vs val raw scores
val_final = best_test  # actually need val version... use the stored one
axes[1].hist(all_test_scores['OOD'], bins=100, alpha=0.5, color='steelblue', label='Test OOD', edgecolor='none')
axes[1].hist(all_val_scores['OOD'], bins=100, alpha=0.5, color='green', label='Val OOD', edgecolor='none')
axes[1].set_title('OOD Score: Test vs Val')
axes[1].legend()
plt.tight_layout()
plt.show()

# Plot 3: Component correlation
fig, ax = plt.subplots(figsize=(10, 8))
corr_df = pd.DataFrame({n: rank_normalize(all_test_scores[n]) for n in all_comps})
sns.heatmap(corr_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax, vmin=0, vmax=1)
ax.set_title('Component Score Correlations')
plt.tight_layout()
plt.show()

# Plot 4: XGBoost feature importance (top 20)
fi = pd.Series(xgb_model.feature_importances_, index=common_cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 8))
fi_top = fi.head(20)
ax.barh(range(len(fi_top)), fi_top.values, color='steelblue')
ax.set_yticks(range(len(fi_top)))
ax.set_yticklabels(fi_top.index, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Feature Importance')
ax.set_title('XGBoost Top 20 Features')
plt.tight_layout()
plt.show()


# %% ============================================================
# SECTION 9: SAVE ARTIFACTS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 9: SAVE ARTIFACTS")
print("=" * 60)

pickle.dump(scaler, open('models/scaler_v3.pkl', 'wb'))
pickle.dump(common_cols, open('models/feature_columns_v3.pkl', 'wb'))
pickle.dump(iso, open('models/iso_forest_v3.pkl', 'wb'))
pickle.dump(pca, open('models/pca_v3.pkl', 'wb'))
pickle.dump(xgb_model, open('models/xgb_v3.pkl', 'wb'))

print("All artifacts saved.")
print("\n" + "=" * 60)
print("DONE — V3 submission generated.")
print("=" * 60)
