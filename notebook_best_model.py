#!/usr/bin/env python3
"""
Detecting Market Manipulation in LOB Data — Best Model (XGBoost Pseudo-Classifier)
Copy this file into a Jupyter notebook cell-by-cell using the section headers as cell boundaries.
"""

# %% ============================================================
# SECTION 1: IMPORTS & SETUP
# ============================================================
# In Jupyter, add this in the first cell: %matplotlib inline

import os
import warnings
import pickle
import time

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, roc_curve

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
# SECTION 3: FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: FEATURE ENGINEERING (122 features)")
print("=" * 60)

def engineer_features(df):
    """Engineer 122 features for LOB anomaly detection."""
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

    # --- Rolling Features (per symbol, windows 10/50/100) ---
    windows = [10, 50, 100]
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

        # Event rate (inverse of mean time delta)
        td_series = feat.loc[idx, 'TimeDelta']
        for w in windows:
            rolling_td = td_series.rolling(window=w, min_periods=1)
            feat.loc[idx, f'EventRate_{w}'] = 1.0 / (rolling_td.mean().values + 1.0)
            feat.loc[idx, f'TimeDelta_rstd_{w}'] = rolling_td.std().fillna(0).values

        # Sign change count (flickering detection for layering)
        bid_sign = np.sign(df.loc[idx, 'ReturnBid1'])
        ask_sign = np.sign(df.loc[idx, 'ReturnAsk1'])
        bid_change = (bid_sign.diff().abs() > 0).astype(float)
        ask_change = (ask_sign.diff().abs() > 0).astype(float)
        for w in windows:
            feat.loc[idx, f'BidSignChange_{w}'] = bid_change.rolling(w, min_periods=1).sum().values
            feat.loc[idx, f'AskSignChange_{w}'] = ask_change.rolling(w, min_periods=1).sum().values

        # Momentum runs (consecutive same-direction returns)
        bid_dir = np.sign(df.loc[idx, 'ReturnBid1'].values)
        run_length = np.zeros(len(bid_dir))
        for i in range(1, len(bid_dir)):
            if bid_dir[i] == bid_dir[i-1] and bid_dir[i] != 0:
                run_length[i] = run_length[i-1] + 1
        feat.loc[idx, 'BidRunLength'] = run_length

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

# Align columns across datasets
common_cols = sorted(set(train_feat.columns) & set(val_feat.columns) & set(test_feat.columns))
train_feat = train_feat[common_cols]
val_feat = val_feat[common_cols]
test_feat = test_feat[common_cols]
print(f"\nAligned feature columns: {len(common_cols)}")

# Scale features (fit on train only)
print("Scaling with StandardScaler...")
scaler = StandardScaler()
train_scaled = np.clip(scaler.fit_transform(train_feat.values.astype(np.float32)), -10, 10)
val_scaled = np.clip(scaler.transform(val_feat.values.astype(np.float32)), -10, 10)
test_scaled = np.clip(scaler.transform(test_feat.values.astype(np.float32)), -10, 10)
print(f"Train: {train_scaled.shape}, Val: {val_scaled.shape}, Test: {test_scaled.shape}")


# %% ============================================================
# SECTION 4: SYNTHETIC ANOMALY GENERATION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 4: SYNTHETIC ANOMALY GENERATION")
print("=" * 60)

def create_synthetic_anomalies(normal_data, n_anomalies, seed=42):
    """
    Create synthetic anomalies mimicking 3 fraud types:
    - Pump-and-dump: extreme returns and large sizes
    - Layering: rapid sign changes, flickering spread, high cancellations
    - Quote stuffing: very high event rates, tiny time deltas
    """
    rng = np.random.RandomState(seed)
    anomalies = []
    n_each = n_anomalies // 3

    # Column index lookups
    return_cols_idx = [i for i, c in enumerate(common_cols)
                       if 'Return' in c and 'rmean' not in c and 'rstd' not in c and 'zscore' not in c]
    size_cols_idx = [i for i, c in enumerate(common_cols)
                     if 'Size' in c and 'rmean' not in c and 'rstd' not in c]
    signchange_cols_idx = [i for i, c in enumerate(common_cols) if 'SignChange' in c]
    spread_cols_idx = [i for i, c in enumerate(common_cols)
                       if 'Spread' in c and 'rmean' not in c and 'rstd' not in c]
    cancel_cols_idx = [i for i, c in enumerate(common_cols) if 'Cancel' in c or 'Cancelled' in c]
    timedelta_cols_idx = [i for i, c in enumerate(common_cols) if 'TimeDelta' in c and 'rstd' not in c]
    eventrate_cols_idx = [i for i, c in enumerate(common_cols) if 'EventRate' in c]

    # Type 1: Pump-and-dump
    idx = rng.choice(len(normal_data), n_each, replace=True)
    pump = normal_data[idx].copy()
    for ci in return_cols_idx:
        pump[:, ci] = pump[:, ci] * rng.uniform(3, 15, n_each) * rng.choice([-1, 1], n_each)
    for ci in size_cols_idx:
        pump[:, ci] = pump[:, ci] * rng.uniform(2, 8, n_each)
    anomalies.append(pump)

    # Type 2: Layering
    idx = rng.choice(len(normal_data), n_each, replace=True)
    layer = normal_data[idx].copy()
    for ci in signchange_cols_idx:
        layer[:, ci] = layer[:, ci] + rng.uniform(2, 6, n_each)
    for ci in spread_cols_idx:
        layer[:, ci] = layer[:, ci] * rng.uniform(2, 5, n_each)
    for ci in cancel_cols_idx:
        layer[:, ci] = layer[:, ci] * rng.uniform(2, 6, n_each)
    anomalies.append(layer)

    # Type 3: Quote stuffing
    idx = rng.choice(len(normal_data), n_each, replace=True)
    stuff = normal_data[idx].copy()
    for ci in timedelta_cols_idx:
        stuff[:, ci] = stuff[:, ci] * rng.uniform(0.01, 0.2, n_each)
    for ci in eventrate_cols_idx:
        stuff[:, ci] = stuff[:, ci] * rng.uniform(3, 10, n_each)
    for ci in return_cols_idx[:4]:
        stuff[:, ci] = stuff[:, ci] + rng.normal(0, 2, n_each)
    anomalies.append(stuff)

    result = np.vstack(anomalies)
    result = np.clip(result, -10, 10)
    print(f"  Created {len(result)} synthetic anomalies ({n_each} per type)")
    return result


# --- Training data: 100K normal + 50K synthetic ---
print("\nCreating training data for XGBoost...")
n_normal = min(100000, len(train_scaled))
idx_normal = np.random.choice(len(train_scaled), n_normal, replace=False)
synth_train = create_synthetic_anomalies(train_scaled, n_anomalies=n_normal // 2, seed=123)

xgb_X = np.vstack([train_scaled[idx_normal], synth_train])
xgb_y = np.concatenate([np.zeros(n_normal), np.ones(len(synth_train))])
perm = np.random.permutation(len(xgb_X))
xgb_X, xgb_y = xgb_X[perm], xgb_y[perm]
print(f"Training set: {xgb_X.shape[0]} samples ({n_normal} normal + {len(synth_train)} synthetic)")

# --- Synthetic validation set ---
print("\nCreating synthetic validation set...")
synth_val = create_synthetic_anomalies(val_scaled, n_anomalies=15000, seed=42)
synth_val_X = np.vstack([val_scaled, synth_val])
synth_val_y = np.concatenate([np.zeros(len(val_scaled)), np.ones(len(synth_val))])
perm = np.random.permutation(len(synth_val_X))
synth_val_X, synth_val_y = synth_val_X[perm], synth_val_y[perm]
print(f"Validation set: {len(synth_val_X)} samples ({len(val_scaled)} normal + {len(synth_val)} synthetic)")


# %% ============================================================
# SECTION 5: TRAIN XGBOOST PSEUDO-CLASSIFIER
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: TRAIN XGBOOST PSEUDO-CLASSIFIER")
print("=" * 60)

t0 = time.time()
model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='auc',
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False
)
model.fit(xgb_X, xgb_y, verbose=False)
print(f"Training complete in {time.time()-t0:.1f}s")


# %% ============================================================
# SECTION 6: EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 6: EVALUATION")
print("=" * 60)

# Predict on all sets
val_scores = model.predict_proba(val_scaled)[:, 1]
test_scores = model.predict_proba(test_scaled)[:, 1]
synth_scores = model.predict_proba(synth_val_X)[:, 1]

# AUC-ROC on synthetic validation
auc = roc_auc_score(synth_val_y, synth_scores)
print(f"\nSynthetic Validation AUC-ROC: {auc:.4f}")

# Val scores (all normal — should be very low)
print(f"\nVal scores (all normal, should be low):")
print(f"  Mean:   {val_scores.mean():.6f}")
print(f"  Std:    {val_scores.std():.6f}")
print(f"  Median: {np.median(val_scores):.6f}")
print(f"  P95:    {np.percentile(val_scores, 95):.6f}")
print(f"  P99:    {np.percentile(val_scores, 99):.6f}")

# Test scores
print(f"\nTest scores:")
print(f"  Mean:   {test_scores.mean():.4f}")
print(f"  Std:    {test_scores.std():.4f}")
print(f"  Median: {np.median(test_scores):.4f}")
print(f"  P95:    {np.percentile(test_scores, 95):.4f}")
print(f"  P99:    {np.percentile(test_scores, 99):.4f}")
print(f"  Fraction > 0.5:  {(test_scores > 0.5).mean():.4f}")
print(f"  Fraction > 0.9:  {(test_scores > 0.9).mean():.4f}")
print(f"  Fraction < 0.01: {(test_scores < 0.01).mean():.4f}")

# Feature importance
fi = pd.Series(model.feature_importances_, index=common_cols).sort_values(ascending=False)
print(f"\nTop 20 Most Important Features:")
print(fi.head(20).to_string())


# %% ============================================================
# SECTION 7: GENERATE SUBMISSION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 7: GENERATE SUBMISSION")
print("=" * 60)

submission = pd.DataFrame({
    'ID': test_ids,
    'TARGET': test_scores
})
submission.to_csv('submission.csv', index=False)
print(f"Saved submission.csv ({len(submission)} rows)")
print(f"\nFirst 10 rows:\n{submission.head(10)}")


# %% ============================================================
# SECTION 8: VISUALIZATIONS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 8: VISUALIZATIONS")
print("=" * 60)

# --- Plot 1: Feature Importance (Top 20) ---
fig, ax = plt.subplots(figsize=(10, 8))
fi_top = fi.head(20)
ax.barh(range(len(fi_top)), fi_top.values, color='steelblue')
ax.set_yticks(range(len(fi_top)))
ax.set_yticklabels(fi_top.index, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Feature Importance')
ax.set_title('XGBoost — Top 20 Features')
plt.tight_layout()
plt.show()

# --- Plot 2: ROC Curve on Synthetic Validation ---
fpr, tpr, _ = roc_curve(synth_val_y, synth_scores)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color='steelblue', lw=2, label=f'XGBoost (AUC = {auc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve — Synthetic Validation')
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()

# --- Plot 3: Test Score Distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(test_scores, bins=200, alpha=0.7, color='steelblue', edgecolor='none')
ax.axvline(0.5, color='red', linestyle='--', lw=1.5, label='Threshold 0.5')
ax.set_xlabel('Anomaly Probability')
ax.set_ylabel('Count')
ax.set_title('Test Set — Anomaly Score Distribution')
ax.legend()
plt.tight_layout()
plt.show()

# --- Plot 4: Val vs Test Score Comparison ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(val_scores, bins=100, alpha=0.7, color='green', edgecolor='none')
axes[0].set_title(f'Validation Scores (all normal)\nMean={val_scores.mean():.6f}')
axes[0].set_xlabel('Anomaly Probability')
axes[0].set_ylabel('Count')

axes[1].hist(test_scores, bins=100, alpha=0.7, color='steelblue', edgecolor='none')
axes[1].set_title(f'Test Scores (normal + anomalies)\nMean={test_scores.mean():.4f}')
axes[1].set_xlabel('Anomaly Probability')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.show()


# %% ============================================================
# SECTION 9: SAVE MODEL
# ============================================================
print("\n" + "=" * 60)
print("SECTION 9: SAVE MODEL")
print("=" * 60)

pickle.dump(model, open('models/xgb_best.pkl', 'wb'))
pickle.dump(scaler, open('models/scaler.pkl', 'wb'))
pickle.dump(common_cols, open('models/feature_columns.pkl', 'wb'))
print("Saved: models/xgb_best.pkl, models/scaler.pkl, models/feature_columns.pkl")

print("\n" + "=" * 60)
print("DONE — Best model trained and submission generated.")
print("=" * 60)
