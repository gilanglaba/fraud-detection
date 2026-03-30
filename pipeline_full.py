#!/usr/bin/env python3
"""
Complete Pipeline for Detecting Market Manipulation in LOB Data
Kaggle Competition - Anomaly Detection
"""

import os
import sys
import warnings
import pickle
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import mahalanobis

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
from sklearn.linear_model import SGDOneClassSVM, LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

import xgboost as xgb
import lightgbm as lgb

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
np.random.seed(42)

# Directories
os.makedirs('models', exist_ok=True)
os.makedirs('plots', exist_ok=True)
os.makedirs('scores', exist_ok=True)

print("=" * 60)
print("SECTION 1: IMPORTS & SETUP")
print("=" * 60)
print("All imports successful. Directories created.")

# ============================================================
# SECTION 2: DATA LOADING & EXPLORATION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 2: DATA LOADING & EXPLORATION")
print("=" * 60)

train = pd.read_csv("train_data.csv")
val = pd.read_csv("val_data.csv")
test = pd.read_csv("test_data.csv")

print(f"Train shape: {train.shape}")
print(f"Val shape: {val.shape}")
print(f"Test shape: {test.shape}")

# Drop ClusterNo (all NaN) and non-feature columns
drop_cols_train = ['ClusterNo', 'TARGET', 'Date', 'OriginalSequenceNumber']
drop_cols_test = ['Date', 'OriginalSequenceNumber']

# Save test IDs
test_ids = test['index'].values

# Identify numeric feature columns (shared between train and test)
shared_cols = [c for c in train.columns if c in test.columns
               and c not in ['Date', 'OriginalSequenceNumber', 'ClusterNo', 'TARGET', 'ID', 'index', 'ExternalSymbol']]
print(f"\nShared numeric columns ({len(shared_cols)}): {shared_cols}")

# Fill missing values in test
for col in shared_cols:
    if test[col].isnull().any():
        median_val = train[col].median()
        test[col].fillna(median_val, inplace=True)
        print(f"  Filled {col} NaNs in test with train median {median_val:.4f}")

# Encode ExternalSymbol
le = LabelEncoder()
le.fit(pd.concat([train['ExternalSymbol'], val['ExternalSymbol'], test['ExternalSymbol']]).unique())
train['Symbol_encoded'] = le.transform(train['ExternalSymbol'])
val['Symbol_encoded'] = le.transform(val['ExternalSymbol'])
test['Symbol_encoded'] = le.transform(test['ExternalSymbol'])

print(f"\nSymbol encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
print(f"Unique symbols: {train['ExternalSymbol'].unique()}")

# ============================================================
# SECTION 3: FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: FEATURE ENGINEERING")
print("=" * 60)

def engineer_features(df, is_train=False, train_stats=None):
    """Engineer features for LOB anomaly detection."""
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

    # --- Group A: Bid-Ask Spread Features ---
    feat['Spread'] = df['ReturnAsk1'].values - df['ReturnBid1'].values
    feat['Spread_abs'] = np.abs(feat['Spread'].values)
    feat['ReturnBid1_abs'] = np.abs(df['ReturnBid1'].values)
    feat['ReturnAsk1_abs'] = np.abs(df['ReturnAsk1'].values)
    feat['ReturnBid1_sq'] = df['ReturnBid1'].values ** 2
    feat['ReturnAsk1_sq'] = df['ReturnAsk1'].values ** 2
    feat['Return_sum'] = df['ReturnBid1'].values + df['ReturnAsk1'].values
    feat['Return_product'] = df['ReturnBid1'].values * df['ReturnAsk1'].values

    # Derivative features
    feat['DerivSpread'] = df['DerivativeReturnAsk1'].values - df['DerivativeReturnBid1'].values
    feat['DerivSpread_abs'] = np.abs(feat['DerivSpread'].values)
    feat['DerivBid_abs'] = np.abs(df['DerivativeReturnBid1'].values)
    feat['DerivAsk_abs'] = np.abs(df['DerivativeReturnAsk1'].values)

    # Size imbalances
    feat['BidAskSize_diff'] = df['BidSize1'].values - df['AskSize1'].values
    feat['BidAskSize_ratio'] = df['BidSize1'].values / (df['AskSize1'].values + 1e-10)
    feat['TradeBidAsk_diff'] = df['TradeBidSize'].values - df['TradeAskSize'].values
    feat['CancelBidAsk_diff'] = df['CancelledBidSize'].values - df['CancelledAskSize'].values
    feat['TradeIndicator_diff'] = df['TradeBidIndicator'].values - df['TradeAskIndicator'].values
    feat['CancelIndicator_diff'] = df['CancelledBidIndicator'].values - df['CancelledAskIndicator'].values

    # Total activity measures
    feat['Total_size'] = df['BidSize1'].values + df['AskSize1'].values
    feat['Total_trade'] = df['TradeBidSize'].values + df['TradeAskSize'].values
    feat['Total_cancel'] = df['CancelledBidSize'].values + df['CancelledAskSize'].values
    feat['Total_indicator'] = (df['TradeBidIndicator'].values + df['TradeAskIndicator'].values +
                               df['CancelledBidIndicator'].values + df['CancelledAskIndicator'].values)

    # --- Group C: Temporal Features ---
    # Normalize time of day
    feat['TimeNorm'] = df['TimeInMilliSecs'].values / df['TimeInMilliSecs'].max()

    # Per-symbol time deltas
    feat['TimeDelta'] = 0.0
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym
        idx = df.index[mask]
        td = df.loc[mask, 'TimeInMilliSecs'].diff().fillna(0).values
        feat.loc[idx, 'TimeDelta'] = td

    feat['TimeDelta_inv'] = 1.0 / (feat['TimeDelta'].values + 1.0)  # High when events are rapid

    # Market open/close flag (first/last 30 min)
    time_vals = df['Time'].values
    feat['IsMarketOpen'] = ((time_vals >= 93000) & (time_vals <= 93300)).astype(float)
    feat['IsMarketClose'] = ((time_vals >= 155700) & (time_vals <= 160000)).astype(float)

    # --- Rolling features per symbol ---
    windows = [10, 50, 100]
    roll_cols = ['ReturnBid1', 'ReturnAsk1', 'Spread', 'DerivativeReturnBid1', 'DerivativeReturnAsk1',
                 'BidSize1', 'AskSize1', 'TradeBidSize', 'TradeAskSize']

    print("  Computing rolling features...")
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym
        idx = df.index[mask]

        for col in roll_cols:
            if col == 'Spread':
                series = feat.loc[idx, col]
            else:
                series = df.loc[idx, col]

            for w in windows:
                rolling = series.rolling(window=w, min_periods=1)
                feat.loc[idx, f'{col}_rmean_{w}'] = rolling.mean().values
                feat.loc[idx, f'{col}_rstd_{w}'] = rolling.std().fillna(0).values

        # Rolling event rate (inverse of mean time delta)
        td_series = feat.loc[idx, 'TimeDelta']
        for w in windows:
            rolling_td = td_series.rolling(window=w, min_periods=1)
            feat.loc[idx, f'EventRate_{w}'] = 1.0 / (rolling_td.mean().values + 1.0)
            feat.loc[idx, f'TimeDelta_rstd_{w}'] = rolling_td.std().fillna(0).values

        # Sign change count (flickering detection)
        bid_sign = np.sign(df.loc[idx, 'ReturnBid1'])
        ask_sign = np.sign(df.loc[idx, 'ReturnAsk1'])
        bid_change = (bid_sign.diff().abs() > 0).astype(float)
        ask_change = (ask_sign.diff().abs() > 0).astype(float)
        for w in windows:
            feat.loc[idx, f'BidSignChange_{w}'] = bid_change.rolling(w, min_periods=1).sum().values
            feat.loc[idx, f'AskSignChange_{w}'] = ask_change.rolling(w, min_periods=1).sum().values

        # Consecutive same-direction returns (momentum runs)
        bid_dir = np.sign(df.loc[idx, 'ReturnBid1'].values)
        run_length = np.zeros(len(bid_dir))
        for i in range(1, len(bid_dir)):
            if bid_dir[i] == bid_dir[i-1] and bid_dir[i] != 0:
                run_length[i] = run_length[i-1] + 1
            else:
                run_length[i] = 0
        feat.loc[idx, 'BidRunLength'] = run_length

    # --- Group E: Z-scores relative to rolling stats ---
    for col in ['ReturnBid1', 'ReturnAsk1', 'Spread']:
        if col == 'Spread':
            raw = feat[col]
        else:
            raw = df[col]
        for w in [50, 100]:
            mean_col = f'{col}_rmean_{w}'
            std_col = f'{col}_rstd_{w}'
            feat[f'{col}_zscore_{w}'] = (raw.values - feat[mean_col].values) / (feat[std_col].values + 1e-10)

    # --- Group G: Interaction Features ---
    feat['Spread_x_EventRate'] = feat['Spread_abs'].values * feat.get('EventRate_50', pd.Series(0)).values
    feat['Return_x_TimeDelta'] = (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values) * feat['TimeDelta_inv'].values
    feat['Size_x_Return'] = feat['Total_size'].values * (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values)
    feat['Cancel_x_Spread'] = feat['Total_cancel'].values * feat['Spread_abs'].values

    # Replace inf/nan
    feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    feat.fillna(0, inplace=True)

    print(f"  Total features engineered: {feat.shape[1]}")
    return feat


print("\nEngineering TRAIN features...")
t0 = time.time()
train_feat = engineer_features(train, is_train=True)
print(f"  Done in {time.time()-t0:.1f}s")

print("\nEngineering VAL features...")
t0 = time.time()
val_feat = engineer_features(val)
print(f"  Done in {time.time()-t0:.1f}s")

print("\nEngineering TEST features...")
t0 = time.time()
test_feat = engineer_features(test)
print(f"  Done in {time.time()-t0:.1f}s")

# Align columns
common_cols = sorted(set(train_feat.columns) & set(val_feat.columns) & set(test_feat.columns))
print(f"\nCommon feature columns: {len(common_cols)}")
train_feat = train_feat[common_cols]
val_feat = val_feat[common_cols]
test_feat = test_feat[common_cols]

# Scale features
print("\nScaling features with StandardScaler (fit on train)...")
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_feat.values.astype(np.float32))
val_scaled = scaler.transform(val_feat.values.astype(np.float32))
test_scaled = scaler.transform(test_feat.values.astype(np.float32))

# Clip extreme values
train_scaled = np.clip(train_scaled, -10, 10)
val_scaled = np.clip(val_scaled, -10, 10)
test_scaled = np.clip(test_scaled, -10, 10)

print(f"Train scaled shape: {train_scaled.shape}")
print(f"Val scaled shape: {val_scaled.shape}")
print(f"Test scaled shape: {test_scaled.shape}")

# Save scaler
pickle.dump(scaler, open('models/scaler.pkl', 'wb'))
pickle.dump(common_cols, open('models/feature_columns.pkl', 'wb'))

# Save feature engineered data
pd.DataFrame(train_scaled, columns=common_cols).to_csv('scores/train_features.csv', index=False)
print("Feature engineering complete. Saved scaler and feature columns.")


# ============================================================
# SECTION 3.5: SYNTHETIC ANOMALY GENERATION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3.5: SYNTHETIC ANOMALY GENERATION")
print("=" * 60)

def create_synthetic_anomalies(normal_data, normal_df_raw, n_anomalies=None, seed=42):
    """Create synthetic anomalies mimicking pump-and-dump, layering, and quote stuffing."""
    rng = np.random.RandomState(seed)
    if n_anomalies is None:
        n_anomalies = max(int(len(normal_data) * 0.05), 1000)

    anomalies = []
    n_each = n_anomalies // 3

    # Type 1: Pump-and-dump - extreme returns, large sizes
    idx = rng.choice(len(normal_data), n_each, replace=True)
    pump = normal_data[idx].copy()
    # Inflate return columns and size columns
    return_cols_idx = [i for i, c in enumerate(common_cols) if 'Return' in c and 'rmean' not in c and 'rstd' not in c and 'zscore' not in c]
    size_cols_idx = [i for i, c in enumerate(common_cols) if 'Size' in c and 'rmean' not in c and 'rstd' not in c]
    for ci in return_cols_idx:
        pump[:, ci] = pump[:, ci] * rng.uniform(3, 15, n_each) * rng.choice([-1, 1], n_each)
    for ci in size_cols_idx:
        pump[:, ci] = pump[:, ci] * rng.uniform(2, 8, n_each)
    anomalies.append(pump)

    # Type 2: Layering - rapid sign changes, flickering spread
    idx = rng.choice(len(normal_data), n_each, replace=True)
    layer = normal_data[idx].copy()
    signchange_cols_idx = [i for i, c in enumerate(common_cols) if 'SignChange' in c]
    spread_cols_idx = [i for i, c in enumerate(common_cols) if 'Spread' in c and 'rmean' not in c and 'rstd' not in c]
    cancel_cols_idx = [i for i, c in enumerate(common_cols) if 'Cancel' in c or 'Cancelled' in c]
    for ci in signchange_cols_idx:
        layer[:, ci] = layer[:, ci] + rng.uniform(2, 6, n_each)
    for ci in spread_cols_idx:
        layer[:, ci] = layer[:, ci] * rng.uniform(2, 5, n_each)
    for ci in cancel_cols_idx:
        layer[:, ci] = layer[:, ci] * rng.uniform(2, 6, n_each)
    anomalies.append(layer)

    # Type 3: Quote stuffing - extremely high event rates, small time deltas
    idx = rng.choice(len(normal_data), n_each, replace=True)
    stuff = normal_data[idx].copy()
    timedelta_cols_idx = [i for i, c in enumerate(common_cols) if 'TimeDelta' in c and 'rstd' not in c]
    eventrate_cols_idx = [i for i, c in enumerate(common_cols) if 'EventRate' in c]
    for ci in timedelta_cols_idx:
        stuff[:, ci] = stuff[:, ci] * rng.uniform(0.01, 0.2, n_each)
    for ci in eventrate_cols_idx:
        stuff[:, ci] = stuff[:, ci] * rng.uniform(3, 10, n_each)
    # Add noise to returns
    for ci in return_cols_idx[:4]:  # Just the raw return features
        stuff[:, ci] = stuff[:, ci] + rng.normal(0, 2, n_each)
    anomalies.append(stuff)

    anomalies = np.vstack(anomalies)

    # Clip to reasonable range
    anomalies = np.clip(anomalies, -10, 10)

    print(f"  Created {len(anomalies)} synthetic anomalies ({n_each} of each type)")
    return anomalies

print("Creating synthetic anomalies from validation data...")
synth_anomalies = create_synthetic_anomalies(val_scaled, val, n_anomalies=15000)

# Create synthetic validation set
synth_val_X = np.vstack([val_scaled, synth_anomalies])
synth_val_y = np.concatenate([np.zeros(len(val_scaled)), np.ones(len(synth_anomalies))])

# Shuffle
perm = np.random.permutation(len(synth_val_X))
synth_val_X = synth_val_X[perm]
synth_val_y = synth_val_y[perm]

print(f"Synthetic validation set: {len(synth_val_X)} samples, {synth_val_y.sum():.0f} anomalies ({synth_val_y.mean()*100:.1f}%)")


# ============================================================
# SECTION 4: MODEL TRAINING
# ============================================================

experiment_log = []

def evaluate_model(name, val_scores, test_scores, synth_scores=None, synth_labels=None):
    """Evaluate a model and log results."""
    # Synthetic AUC-ROC
    if synth_scores is not None and synth_labels is not None:
        auc = roc_auc_score(synth_labels, synth_scores)
    else:
        auc = -1

    # Val statistics (should be low for good models)
    val_mean = np.mean(val_scores)
    val_std = np.std(val_scores)
    val_p95 = np.percentile(val_scores, 95)

    # Test statistics
    test_mean = np.mean(test_scores)
    test_std = np.std(test_scores)
    test_p95 = np.percentile(test_scores, 95)
    test_p99 = np.percentile(test_scores, 99)

    result = {
        'model': name,
        'synth_auc': auc,
        'val_mean': val_mean, 'val_std': val_std, 'val_p95': val_p95,
        'test_mean': test_mean, 'test_std': test_std, 'test_p95': test_p95, 'test_p99': test_p99
    }
    experiment_log.append(result)

    print(f"\n  {name}:")
    print(f"    Synthetic AUC-ROC: {auc:.4f}")
    print(f"    Val scores  - mean: {val_mean:.4f}, std: {val_std:.4f}, p95: {val_p95:.4f}")
    print(f"    Test scores - mean: {test_mean:.4f}, std: {test_std:.4f}, p95: {test_p95:.4f}, p99: {test_p99:.4f}")

    return auc

# Store all model scores
all_val_scores = {}
all_test_scores = {}
all_synth_scores = {}

# --- Strategy 1: Isolation Forest ---
print("\n" + "=" * 60)
print("SECTION 4A: ISOLATION FOREST")
print("=" * 60)

for n_est in [200, 500]:
    name = f'IsoForest_{n_est}'
    print(f"\nTraining {name}...")
    t0 = time.time()

    # Subsample for speed if needed
    if len(train_scaled) > 200000:
        idx_sub = np.random.choice(len(train_scaled), 200000, replace=False)
        train_sub = train_scaled[idx_sub]
    else:
        train_sub = train_scaled

    iso = IsolationForest(n_estimators=n_est, max_samples=min(10000, len(train_sub)),
                          contamination=0.01, random_state=42, n_jobs=-1)
    iso.fit(train_sub)

    val_scores = -iso.score_samples(val_scaled)  # Higher = more anomalous
    test_scores = -iso.score_samples(test_scaled)
    synth_scores_full = -iso.score_samples(synth_val_X)

    auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
    all_val_scores[name] = val_scores
    all_test_scores[name] = test_scores
    all_synth_scores[name] = synth_scores_full

    print(f"  Time: {time.time()-t0:.1f}s")

    if n_est == 500:
        pickle.dump(iso, open(f'models/iso_forest_{n_est}.pkl', 'wb'))


# --- Strategy 2: PCA Anomaly Detection ---
print("\n" + "=" * 60)
print("SECTION 4B: PCA ANOMALY DETECTION")
print("=" * 60)

for n_comp in [10, 20, 30]:
    name = f'PCA_{n_comp}'
    print(f"\nTraining {name}...")
    t0 = time.time()

    pca = PCA(n_components=n_comp, random_state=42)
    pca.fit(train_scaled[:200000])

    def pca_anomaly_score(X, pca_model):
        X_proj = pca_model.transform(X)
        X_recon = pca_model.inverse_transform(X_proj)
        return np.mean((X - X_recon) ** 2, axis=1)

    val_scores = pca_anomaly_score(val_scaled, pca)
    test_scores = pca_anomaly_score(test_scaled, pca)
    synth_scores_full = pca_anomaly_score(synth_val_X, pca)

    auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
    all_val_scores[name] = val_scores
    all_test_scores[name] = test_scores
    all_synth_scores[name] = synth_scores_full

    print(f"  Time: {time.time()-t0:.1f}s")

pickle.dump(pca, open('models/pca.pkl', 'wb'))


# --- Strategy 3: Gaussian Mixture Model ---
print("\n" + "=" * 60)
print("SECTION 4C: GAUSSIAN MIXTURE MODEL")
print("=" * 60)

# Use PCA-reduced data for GMM (high dim is problematic)
pca_for_gmm = PCA(n_components=15, random_state=42)
train_pca = pca_for_gmm.fit_transform(train_scaled[:200000])
val_pca = pca_for_gmm.transform(val_scaled)
test_pca = pca_for_gmm.transform(test_scaled)
synth_pca = pca_for_gmm.transform(synth_val_X)

for n_comp in [10, 20]:
    name = f'GMM_{n_comp}'
    print(f"\nTraining {name}...")
    t0 = time.time()

    gmm = GaussianMixture(n_components=n_comp, covariance_type='full',
                           random_state=42, max_iter=200)
    gmm.fit(train_pca)

    val_scores = -gmm.score_samples(val_pca)  # Negative log-likelihood
    test_scores = -gmm.score_samples(test_pca)
    synth_scores_full = -gmm.score_samples(synth_pca)

    auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
    all_val_scores[name] = val_scores
    all_test_scores[name] = test_scores
    all_synth_scores[name] = synth_scores_full

    print(f"  Time: {time.time()-t0:.1f}s")

pickle.dump(gmm, open('models/gmm.pkl', 'wb'))


# --- Strategy 4: Local Outlier Factor ---
print("\n" + "=" * 60)
print("SECTION 4D: LOCAL OUTLIER FACTOR")
print("=" * 60)

# Use PCA-reduced data + subsample for LOF (very memory intensive)
for n_neighbors in [30, 50]:
    name = f'LOF_{n_neighbors}'
    print(f"\nTraining {name}...")
    t0 = time.time()

    train_sub_idx = np.random.choice(len(train_pca), min(50000, len(train_pca)), replace=False)

    lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, n_jobs=-1)
    lof.fit(train_pca[train_sub_idx])

    val_scores = -lof.score_samples(val_pca)
    test_scores = -lof.score_samples(test_pca)
    synth_scores_full = -lof.score_samples(synth_pca)

    auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
    all_val_scores[name] = val_scores
    all_test_scores[name] = test_scores
    all_synth_scores[name] = synth_scores_full

    print(f"  Time: {time.time()-t0:.1f}s")


# --- Strategy 5: SGD One-Class SVM ---
print("\n" + "=" * 60)
print("SECTION 4E: SGD ONE-CLASS SVM")
print("=" * 60)

name = 'SGD_OCSVM'
print(f"\nTraining {name}...")
t0 = time.time()

ocsvm = SGDOneClassSVM(nu=0.01, random_state=42, max_iter=1000)
ocsvm.fit(train_scaled[:200000])

val_scores = -ocsvm.score_samples(val_scaled)
test_scores = -ocsvm.score_samples(test_scaled)
synth_scores_full = -ocsvm.score_samples(synth_val_X)

auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
all_val_scores[name] = val_scores
all_test_scores[name] = test_scores
all_synth_scores[name] = synth_scores_full
print(f"  Time: {time.time()-t0:.1f}s")


# --- Strategy 6: XGBoost Pseudo-Classifier ---
print("\n" + "=" * 60)
print("SECTION 4F: XGBOOST PSEUDO-CLASSIFIER")
print("=" * 60)

name = 'XGBoost_pseudo'
print(f"\nTraining {name}...")
t0 = time.time()

# Create training data: normal (from train) + synthetic anomalies
n_normal = min(100000, len(train_scaled))
idx_normal = np.random.choice(len(train_scaled), n_normal, replace=False)
synth_for_xgb = create_synthetic_anomalies(train_scaled, train, n_anomalies=n_normal // 2, seed=123)

xgb_X = np.vstack([train_scaled[idx_normal], synth_for_xgb])
xgb_y = np.concatenate([np.zeros(n_normal), np.ones(len(synth_for_xgb))])

# Shuffle
perm = np.random.permutation(len(xgb_X))
xgb_X = xgb_X[perm]
xgb_y = xgb_y[perm]

xgb_model = xgb.XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric='auc', random_state=42, n_jobs=-1,
    use_label_encoder=False
)
xgb_model.fit(xgb_X, xgb_y, verbose=False)

val_scores = xgb_model.predict_proba(val_scaled)[:, 1]
test_scores = xgb_model.predict_proba(test_scaled)[:, 1]
synth_scores_full = xgb_model.predict_proba(synth_val_X)[:, 1]

auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
all_val_scores[name] = val_scores
all_test_scores[name] = test_scores
all_synth_scores[name] = synth_scores_full
print(f"  Time: {time.time()-t0:.1f}s")

pickle.dump(xgb_model, open('models/xgb_pseudo.pkl', 'wb'))

# Feature importance
fi = pd.Series(xgb_model.feature_importances_, index=common_cols).sort_values(ascending=False)
print(f"\nTop 15 features (XGBoost):")
print(fi.head(15))


# --- Strategy 7: LightGBM Pseudo-Classifier ---
print("\n" + "=" * 60)
print("SECTION 4G: LIGHTGBM PSEUDO-CLASSIFIER")
print("=" * 60)

name = 'LightGBM_pseudo'
print(f"\nTraining {name}...")
t0 = time.time()

lgb_model = lgb.LGBMClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    metric='auc', random_state=42, n_jobs=-1, verbose=-1
)
lgb_model.fit(xgb_X, xgb_y)

val_scores = lgb_model.predict_proba(val_scaled)[:, 1]
test_scores = lgb_model.predict_proba(test_scaled)[:, 1]
synth_scores_full = lgb_model.predict_proba(synth_val_X)[:, 1]

auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
all_val_scores[name] = val_scores
all_test_scores[name] = test_scores
all_synth_scores[name] = synth_scores_full
print(f"  Time: {time.time()-t0:.1f}s")

pickle.dump(lgb_model, open('models/lgb_pseudo.pkl', 'wb'))


# --- Strategy 8: Autoencoder ---
print("\n" + "=" * 60)
print("SECTION 4H: AUTOENCODER")
print("=" * 60)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    class Autoencoder(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.1),
                nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.1),
                nn.Linear(64, 32), nn.ReLU(), nn.BatchNorm1d(32),
                nn.Linear(32, 16)
            )
            self.decoder = nn.Sequential(
                nn.Linear(16, 32), nn.ReLU(), nn.BatchNorm1d(32),
                nn.Linear(32, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.1),
                nn.Linear(64, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.1),
                nn.Linear(128, input_dim)
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    input_dim = train_scaled.shape[1]
    ae = Autoencoder(input_dim).to(device)
    optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.MSELoss()

    # Prepare data
    train_tensor = torch.FloatTensor(train_scaled[:300000]).to(device)
    val_tensor = torch.FloatTensor(val_scaled[:50000]).to(device)

    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=2048, shuffle=True)

    best_val_loss = float('inf')
    patience_counter = 0

    print("Training autoencoder...")
    for epoch in range(50):
        ae.train()
        train_loss = 0
        for (batch,) in train_loader:
            optimizer.zero_grad()
            recon = ae(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        ae.eval()
        with torch.no_grad():
            val_recon = ae(val_tensor)
            val_loss = criterion(val_recon, val_tensor).item()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ae.state_dict(), 'models/autoencoder.pt')
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        if patience_counter >= 8:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # Load best model and compute scores
    ae.load_state_dict(torch.load('models/autoencoder.pt', weights_only=True))
    ae.eval()

    def ae_anomaly_scores(X, model, device, batch_size=4096):
        scores = []
        for i in range(0, len(X), batch_size):
            batch = torch.FloatTensor(X[i:i+batch_size]).to(device)
            with torch.no_grad():
                recon = model(batch)
                mse = torch.mean((batch - recon) ** 2, dim=1)
                scores.append(mse.cpu().numpy())
        return np.concatenate(scores)

    name = 'Autoencoder'
    val_scores = ae_anomaly_scores(val_scaled, ae, device)
    test_scores = ae_anomaly_scores(test_scaled, ae, device)
    synth_scores_full = ae_anomaly_scores(synth_val_X, ae, device)

    auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
    all_val_scores[name] = val_scores
    all_test_scores[name] = test_scores
    all_synth_scores[name] = synth_scores_full

except ImportError:
    print("PyTorch not available, skipping autoencoder.")
except Exception as e:
    print(f"Autoencoder error: {e}")


# ============================================================
# SECTION 5: ENSEMBLE
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: ENSEMBLE METHODS")
print("=" * 60)

# Normalize all scores to [0, 1] using rank-based normalization
def rank_normalize(scores):
    """Convert to percentile ranks [0, 1]."""
    return stats.rankdata(scores) / len(scores)

def minmax_normalize(scores):
    """Min-max normalize to [0, 1]."""
    mn, mx = scores.min(), scores.max()
    if mx - mn < 1e-10:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)

# Get AUC for each model to use as weights
model_aucs = {}
for entry in experiment_log:
    model_aucs[entry['model']] = entry['synth_auc']

print("\nModel AUCs for weighting:")
for m, a in sorted(model_aucs.items(), key=lambda x: -x[1]):
    print(f"  {m}: {a:.4f}")

# Select top models
top_models = [m for m, a in sorted(model_aucs.items(), key=lambda x: -x[1]) if a > 0.6]
print(f"\nTop models (AUC > 0.6): {top_models}")

if len(top_models) < 2:
    top_models = list(all_test_scores.keys())[:5]

# Normalize scores
norm_val_scores = {}
norm_test_scores = {}
norm_synth_scores = {}

for m in top_models:
    # Use rank normalization on the combined val+test for consistency
    combined = np.concatenate([all_val_scores[m], all_test_scores[m]])
    combined_rank = rank_normalize(combined)
    norm_val_scores[m] = combined_rank[:len(all_val_scores[m])]
    norm_test_scores[m] = combined_rank[len(all_val_scores[m]):]

    norm_synth_scores[m] = rank_normalize(all_synth_scores[m])

# Ensemble 1: Simple average
print("\nEnsemble 1: Simple Average")
ens_val = np.mean([norm_val_scores[m] for m in top_models], axis=0)
ens_test = np.mean([norm_test_scores[m] for m in top_models], axis=0)
ens_synth = np.mean([norm_synth_scores[m] for m in top_models], axis=0)
auc1 = evaluate_model('Ensemble_avg', ens_val, ens_test, ens_synth, synth_val_y)

# Ensemble 2: Weighted average
print("\nEnsemble 2: Weighted Average")
weights = np.array([model_aucs[m] for m in top_models])
weights = weights / weights.sum()
ens_val = np.average([norm_val_scores[m] for m in top_models], axis=0, weights=weights)
ens_test = np.average([norm_test_scores[m] for m in top_models], axis=0, weights=weights)
ens_synth = np.average([norm_synth_scores[m] for m in top_models], axis=0, weights=weights)
auc2 = evaluate_model('Ensemble_weighted', ens_val, ens_test, ens_synth, synth_val_y)

# Ensemble 3: Max
print("\nEnsemble 3: Max")
ens_val = np.max([norm_val_scores[m] for m in top_models], axis=0)
ens_test = np.max([norm_test_scores[m] for m in top_models], axis=0)
ens_synth = np.max([norm_synth_scores[m] for m in top_models], axis=0)
auc3 = evaluate_model('Ensemble_max', ens_val, ens_test, ens_synth, synth_val_y)

# Ensemble 4: Stacking with Logistic Regression
print("\nEnsemble 4: Stacking (Logistic Regression)")
stack_synth_X = np.column_stack([norm_synth_scores[m] for m in top_models])
stack_val_X = np.column_stack([norm_val_scores[m] for m in top_models])
stack_test_X = np.column_stack([norm_test_scores[m] for m in top_models])

lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(stack_synth_X, synth_val_y)

ens_val = lr.predict_proba(stack_val_X)[:, 1]
ens_test = lr.predict_proba(stack_test_X)[:, 1]
ens_synth = lr.predict_proba(stack_synth_X)[:, 1]
auc4 = evaluate_model('Ensemble_stacking', ens_val, ens_test, ens_synth, synth_val_y)

pickle.dump(lr, open('models/stacking_lr.pkl', 'wb'))


# ============================================================
# SECTION 6: EXPERIMENTATION LOOP
# ============================================================
print("\n" + "=" * 60)
print("SECTION 6: EXPERIMENTATION LOOP")
print("=" * 60)

best_auc = max([e['synth_auc'] for e in experiment_log])
best_model = [e['model'] for e in experiment_log if e['synth_auc'] == best_auc][0]
print(f"\nCurrent best: {best_model} with AUC={best_auc:.4f}")

# Experiment 1: XGBoost with more estimators and more synthetic data
print("\n--- Experiment 1: XGBoost with 500 trees, more synthetic data ---")
n_normal = min(200000, len(train_scaled))
idx_normal = np.random.choice(len(train_scaled), n_normal, replace=False)
synth_exp = create_synthetic_anomalies(train_scaled, train, n_anomalies=n_normal, seed=456)

xgb_X2 = np.vstack([train_scaled[idx_normal], synth_exp])
xgb_y2 = np.concatenate([np.zeros(n_normal), np.ones(len(synth_exp))])
perm = np.random.permutation(len(xgb_X2))
xgb_X2 = xgb_X2[perm]
xgb_y2 = xgb_y2[perm]

xgb2 = xgb.XGBClassifier(
    n_estimators=500, max_depth=8, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
    eval_metric='auc', random_state=42, n_jobs=-1,
    use_label_encoder=False
)
xgb2.fit(xgb_X2, xgb_y2, verbose=False)

name = 'XGBoost_v2'
val_scores = xgb2.predict_proba(val_scaled)[:, 1]
test_scores = xgb2.predict_proba(test_scaled)[:, 1]
synth_scores_full = xgb2.predict_proba(synth_val_X)[:, 1]
auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
all_val_scores[name] = val_scores
all_test_scores[name] = test_scores
all_synth_scores[name] = synth_scores_full
if auc > best_auc:
    best_auc = auc
    best_model = name
    pickle.dump(xgb2, open('models/xgb_v2.pkl', 'wb'))
    print(f"  NEW BEST: {auc:.4f}")

# Experiment 2: LightGBM with deeper trees
print("\n--- Experiment 2: LightGBM deeper ---")
lgb2 = lgb.LGBMClassifier(
    n_estimators=500, max_depth=10, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.7, min_child_samples=20,
    metric='auc', random_state=42, n_jobs=-1, verbose=-1
)
lgb2.fit(xgb_X2, xgb_y2)

name = 'LightGBM_v2'
val_scores = lgb2.predict_proba(val_scaled)[:, 1]
test_scores = lgb2.predict_proba(test_scaled)[:, 1]
synth_scores_full = lgb2.predict_proba(synth_val_X)[:, 1]
auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
all_val_scores[name] = val_scores
all_test_scores[name] = test_scores
all_synth_scores[name] = synth_scores_full
if auc > best_auc:
    best_auc = auc
    best_model = name
    pickle.dump(lgb2, open('models/lgb_v2.pkl', 'wb'))
    print(f"  NEW BEST: {auc:.4f}")

# Experiment 3: Better synthetic anomalies - more realistic
print("\n--- Experiment 3: Improved synthetic anomalies ---")

def create_improved_synthetic(normal_data, n_anomalies=None, seed=789):
    rng = np.random.RandomState(seed)
    if n_anomalies is None:
        n_anomalies = max(int(len(normal_data) * 0.05), 5000)

    anomalies = []
    n_each = n_anomalies // 4

    # Type 1: Extreme outliers on random feature subsets
    idx = rng.choice(len(normal_data), n_each, replace=True)
    extreme = normal_data[idx].copy()
    n_features = extreme.shape[1]
    for i in range(n_each):
        n_corrupt = rng.randint(3, min(15, n_features))
        cols = rng.choice(n_features, n_corrupt, replace=False)
        extreme[i, cols] *= rng.uniform(3, 10, n_corrupt) * rng.choice([-1, 1], n_corrupt)
    anomalies.append(extreme)

    # Type 2: Shifted distribution (subtle)
    idx = rng.choice(len(normal_data), n_each, replace=True)
    shifted = normal_data[idx].copy()
    shift = rng.normal(0, 2, shifted.shape[1])
    shifted += shift
    anomalies.append(shifted)

    # Type 3: Mixed samples (combine features from different rows)
    idx1 = rng.choice(len(normal_data), n_each, replace=True)
    idx2 = rng.choice(len(normal_data), n_each, replace=True)
    mixed = normal_data[idx1].copy()
    mask = rng.random(mixed.shape) > 0.5
    mixed[mask] = normal_data[idx2][mask]
    # Add some noise
    mixed += rng.normal(0, 0.5, mixed.shape)
    anomalies.append(mixed)

    # Type 4: Gaussian noise (completely random)
    noise = rng.normal(0, 2, (n_each, normal_data.shape[1]))
    anomalies.append(noise)

    result = np.vstack(anomalies)
    result = np.clip(result, -10, 10)
    return result

synth_improved = create_improved_synthetic(train_scaled, n_anomalies=200000, seed=789)
xgb_X3 = np.vstack([train_scaled[:200000], synth_improved])
xgb_y3 = np.concatenate([np.zeros(min(200000, len(train_scaled))), np.ones(len(synth_improved))])
perm = np.random.permutation(len(xgb_X3))
xgb_X3 = xgb_X3[perm]
xgb_y3 = xgb_y3[perm]

xgb3 = xgb.XGBClassifier(
    n_estimators=500, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.7,
    eval_metric='auc', random_state=42, n_jobs=-1,
    use_label_encoder=False
)
xgb3.fit(xgb_X3, xgb_y3, verbose=False)

name = 'XGBoost_v3'
val_scores = xgb3.predict_proba(val_scaled)[:, 1]
test_scores = xgb3.predict_proba(test_scaled)[:, 1]
synth_scores_full = xgb3.predict_proba(synth_val_X)[:, 1]
auc = evaluate_model(name, val_scores, test_scores, synth_scores_full, synth_val_y)
all_val_scores[name] = val_scores
all_test_scores[name] = test_scores
all_synth_scores[name] = synth_scores_full
if auc > best_auc:
    best_auc = auc
    best_model = name
    pickle.dump(xgb3, open('models/xgb_v3.pkl', 'wb'))
    print(f"  NEW BEST: {auc:.4f}")


# Experiment 4: Updated ensemble with all models
print("\n--- Experiment 4: Updated ensemble with all models ---")

# Re-select top models
model_aucs_updated = {}
for entry in experiment_log:
    model_aucs_updated[entry['model']] = entry['synth_auc']

top_models_v2 = [m for m, a in sorted(model_aucs_updated.items(), key=lambda x: -x[1])
                  if a > 0.7 and m in all_test_scores]
print(f"Top models for ensemble v2: {top_models_v2}")

if len(top_models_v2) >= 2:
    # Re-normalize
    for m in top_models_v2:
        if m not in norm_test_scores:
            combined = np.concatenate([all_val_scores[m], all_test_scores[m]])
            combined_rank = rank_normalize(combined)
            norm_val_scores[m] = combined_rank[:len(all_val_scores[m])]
            norm_test_scores[m] = combined_rank[len(all_val_scores[m]):]
            norm_synth_scores[m] = rank_normalize(all_synth_scores[m])

    # Stacking v2
    stack_synth_X2 = np.column_stack([norm_synth_scores[m] for m in top_models_v2])
    stack_val_X2 = np.column_stack([norm_val_scores[m] for m in top_models_v2])
    stack_test_X2 = np.column_stack([norm_test_scores[m] for m in top_models_v2])

    lr2 = LogisticRegression(random_state=42, max_iter=1000, C=1.0)
    lr2.fit(stack_synth_X2, synth_val_y)

    ens_val2 = lr2.predict_proba(stack_val_X2)[:, 1]
    ens_test2 = lr2.predict_proba(stack_test_X2)[:, 1]
    ens_synth2 = lr2.predict_proba(stack_synth_X2)[:, 1]
    auc = evaluate_model('Ensemble_stacking_v2', ens_val2, ens_test2, ens_synth2, synth_val_y)

    if auc > best_auc:
        best_auc = auc
        best_model = 'Ensemble_stacking_v2'
        print(f"  NEW BEST: {auc:.4f}")

    # Weighted average v2
    weights2 = np.array([model_aucs_updated[m] for m in top_models_v2])
    weights2 = weights2 / weights2.sum()
    ens_val_w2 = np.average([norm_val_scores[m] for m in top_models_v2], axis=0, weights=weights2)
    ens_test_w2 = np.average([norm_test_scores[m] for m in top_models_v2], axis=0, weights=weights2)
    ens_synth_w2 = np.average([norm_synth_scores[m] for m in top_models_v2], axis=0, weights=weights2)
    auc = evaluate_model('Ensemble_weighted_v2', ens_val_w2, ens_test_w2, ens_synth_w2, synth_val_y)

    if auc > best_auc:
        best_auc = auc
        best_model = 'Ensemble_weighted_v2'
        print(f"  NEW BEST: {auc:.4f}")


# ============================================================
# SECTION 7: PRINT EXPERIMENT LEADERBOARD
# ============================================================
print("\n" + "=" * 60)
print("SECTION 7: EXPERIMENT LEADERBOARD")
print("=" * 60)

exp_df = pd.DataFrame(experiment_log).sort_values('synth_auc', ascending=False)
print(exp_df[['model', 'synth_auc', 'val_mean', 'test_mean', 'test_p95', 'test_p99']].to_string(index=False))
exp_df.to_csv('experiment_log.csv', index=False)
print("\nSaved experiment_log.csv")

# ============================================================
# SECTION 8: FINAL SUBMISSION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 8: FINAL SUBMISSION GENERATION")
print("=" * 60)

# Determine best approach for final submission
best_entry = exp_df.iloc[0]
print(f"\nBest model: {best_entry['model']} with synthetic AUC={best_entry['synth_auc']:.4f}")

# For final submission, use a smart combination:
# 1. Primary: best single model or ensemble
# 2. Combine with the raw statistical anomaly approach as a safety net

# Use the best performing approach
best_name = best_entry['model']

if 'Ensemble' in best_name and 'stacking_v2' in best_name:
    final_test_scores = ens_test2
elif 'Ensemble' in best_name and 'weighted_v2' in best_name:
    final_test_scores = ens_test_w2
elif best_name in all_test_scores:
    final_test_scores = all_test_scores[best_name]
else:
    # Fallback: weighted average of top 3
    top3 = exp_df.head(3)['model'].values
    top3 = [m for m in top3 if m in all_test_scores]
    if len(top3) > 0:
        final_test_scores = np.mean([minmax_normalize(all_test_scores[m]) for m in top3], axis=0)
    else:
        final_test_scores = all_test_scores[list(all_test_scores.keys())[0]]

# Normalize to [0, 1]
final_test_scores = minmax_normalize(final_test_scores)

# Create submission
submission = pd.DataFrame({
    'ID': test_ids,
    'TARGET': final_test_scores
})
submission.to_csv('submission.csv', index=False)
print(f"\nSubmission saved: submission.csv")
print(f"Shape: {submission.shape}")
print(f"\nScore distribution:")
print(f"  Mean: {final_test_scores.mean():.4f}")
print(f"  Std: {final_test_scores.std():.4f}")
print(f"  Min: {final_test_scores.min():.4f}")
print(f"  Max: {final_test_scores.max():.4f}")
print(f"  Median: {np.median(final_test_scores):.4f}")
print(f"  P95: {np.percentile(final_test_scores, 95):.4f}")
print(f"  P99: {np.percentile(final_test_scores, 99):.4f}")
print(f"  Fraction > 0.5: {(final_test_scores > 0.5).mean():.4f}")
print(f"  Fraction > 0.9: {(final_test_scores > 0.9).mean():.4f}")


# ============================================================
# SECTION 9: SAVE SCORES
# ============================================================
print("\n" + "=" * 60)
print("SECTION 9: SAVING SCORES & MODELS")
print("=" * 60)

for name in all_test_scores:
    pd.DataFrame({
        'test_score': all_test_scores[name]
    }).to_csv(f'scores/{name}_test.csv', index=False)
    pd.DataFrame({
        'val_score': all_val_scores[name]
    }).to_csv(f'scores/{name}_val.csv', index=False)

print(f"Saved scores for {len(all_test_scores)} models")


# ============================================================
# SECTION 10: VISUALIZATION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 10: VISUALIZATION")
print("=" * 60)

# Plot 1: Score distributions per model
fig, axes = plt.subplots(3, 4, figsize=(20, 12))
axes = axes.flatten()
for i, name in enumerate(list(all_test_scores.keys())[:12]):
    ax = axes[i]
    ax.hist(all_test_scores[name], bins=100, alpha=0.7, color='steelblue')
    ax.set_title(f'{name}\nAUC={model_aucs_updated.get(name, -1):.3f}', fontsize=9)
    ax.set_xlabel('Anomaly Score')
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig('plots/score_distributions.png', dpi=100)
plt.close()
print("Saved plots/score_distributions.png")

# Plot 2: Final submission distribution
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(final_test_scores, bins=200, alpha=0.7, color='steelblue')
ax.axvline(0.5, color='red', linestyle='--', label='Threshold 0.5')
ax.set_title('Final Submission Score Distribution')
ax.set_xlabel('Anomaly Probability')
ax.set_ylabel('Count')
ax.legend()
plt.tight_layout()
plt.savefig('plots/final_submission_dist.png', dpi=100)
plt.close()
print("Saved plots/final_submission_dist.png")

# Plot 3: Leaderboard bar chart
fig, ax = plt.subplots(figsize=(12, 6))
exp_sorted = exp_df.head(15)
ax.barh(exp_sorted['model'], exp_sorted['synth_auc'], color='steelblue')
ax.set_xlabel('Synthetic AUC-ROC')
ax.set_title('Model Leaderboard')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('plots/leaderboard.png', dpi=100)
plt.close()
print("Saved plots/leaderboard.png")

# Plot 4: Correlation heatmap of model scores
model_scores_df = pd.DataFrame({name: all_test_scores[name] for name in list(all_test_scores.keys())[:10]})
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(model_scores_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
ax.set_title('Model Score Correlations')
plt.tight_layout()
plt.savefig('plots/model_correlations.png', dpi=100)
plt.close()
print("Saved plots/model_correlations.png")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
print(f"\nBest model: {best_entry['model']}")
print(f"Best synthetic AUC-ROC: {best_entry['synth_auc']:.4f}")
print(f"Submission file: submission.csv ({len(submission)} rows)")
print(f"Output files: models/, plots/, scores/, experiment_log.csv")
