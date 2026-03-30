#!/usr/bin/env python3
"""
Detecting Market Manipulation in LOB Data — V5: Self-Training Ensemble
Combines V2 unsupervised ensemble (0.92 AUC) with self-trained XGBoost
that learns real fraud patterns from pseudo-labeled test samples.
Copy into Google Colab / Jupyter cell-by-cell.
"""

# %% ============================================================
# SECTION 1: IMPORTS & SETUP
# ============================================================
# In Colab/Jupyter: %matplotlib inline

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

for col in train.select_dtypes(include=[np.number]).columns:
    if col in test.columns and test[col].isnull().any():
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
# SECTION 3: FEATURE ENGINEERING (174 features)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: FEATURE ENGINEERING")
print("=" * 60)

def engineer_features(df):
    feat = pd.DataFrame(index=df.index)
    raw_cols = ['Time', 'MilliSeconds', 'TimeInMilliSecs',
                'ReturnBid1', 'ReturnAsk1', 'DerivativeReturnBid1', 'DerivativeReturnAsk1',
                'BidSize1', 'AskSize1', 'TradeBidSize', 'TradeAskSize',
                'CancelledBidSize', 'CancelledAskSize', 'TradeBidIndicator',
                'TradeAskIndicator', 'CancelledBidIndicator', 'CancelledAskIndicator',
                'Symbol_encoded']
    for col in raw_cols:
        if col in df.columns: feat[col] = df[col].values

    feat['Spread'] = df['ReturnAsk1'].values - df['ReturnBid1'].values
    feat['Spread_abs'] = np.abs(feat['Spread'].values)
    feat['ReturnBid1_abs'] = np.abs(df['ReturnBid1'].values)
    feat['ReturnAsk1_abs'] = np.abs(df['ReturnAsk1'].values)
    feat['ReturnBid1_sq'] = df['ReturnBid1'].values ** 2
    feat['ReturnAsk1_sq'] = df['ReturnAsk1'].values ** 2
    feat['Return_sum'] = df['ReturnBid1'].values + df['ReturnAsk1'].values
    feat['Return_product'] = df['ReturnBid1'].values * df['ReturnAsk1'].values
    feat['DerivSpread'] = df['DerivativeReturnAsk1'].values - df['DerivativeReturnBid1'].values
    feat['DerivSpread_abs'] = np.abs(feat['DerivSpread'].values)
    feat['DerivBid_abs'] = np.abs(df['DerivativeReturnBid1'].values)
    feat['DerivAsk_abs'] = np.abs(df['DerivativeReturnAsk1'].values)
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
    feat['TimeNorm'] = df['TimeInMilliSecs'].values / df['TimeInMilliSecs'].max()
    feat['TimeDelta'] = 0.0
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym; idx = df.index[mask]
        feat.loc[idx, 'TimeDelta'] = df.loc[mask, 'TimeInMilliSecs'].diff().fillna(0).values
    feat['TimeDelta_inv'] = 1.0 / (feat['TimeDelta'].values + 1.0)
    feat['IsMarketOpen'] = ((df['Time'].values >= 93000) & (df['Time'].values <= 93300)).astype(float)
    feat['IsMarketClose'] = ((df['Time'].values >= 155700) & (df['Time'].values <= 160000)).astype(float)

    windows = [10, 50, 100, 500]
    roll_cols = ['ReturnBid1', 'ReturnAsk1', 'Spread', 'DerivativeReturnBid1',
                 'DerivativeReturnAsk1', 'BidSize1', 'AskSize1', 'TradeBidSize', 'TradeAskSize']
    print("  Computing rolling features...")
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym; idx = df.index[mask]
        for col in roll_cols:
            s = feat.loc[idx, col] if col == 'Spread' else df.loc[idx, col]
            for w in windows:
                r = s.rolling(w, min_periods=1)
                feat.loc[idx, f'{col}_rmean_{w}'] = r.mean().values
                feat.loc[idx, f'{col}_rstd_{w}'] = r.std().fillna(0).values
        td = feat.loc[idx, 'TimeDelta']
        for w in windows:
            rt = td.rolling(w, min_periods=1)
            feat.loc[idx, f'EventRate_{w}'] = 1.0 / (rt.mean().values + 1.0)
            feat.loc[idx, f'TimeDelta_rstd_{w}'] = rt.std().fillna(0).values
        bs = np.sign(df.loc[idx, 'ReturnBid1']); as_ = np.sign(df.loc[idx, 'ReturnAsk1'])
        bc = (bs.diff().abs() > 0).astype(float); ac = (as_.diff().abs() > 0).astype(float)
        for w in windows:
            feat.loc[idx, f'BidSignChange_{w}'] = bc.rolling(w, min_periods=1).sum().values
            feat.loc[idx, f'AskSignChange_{w}'] = ac.rolling(w, min_periods=1).sum().values
        bd = np.sign(df.loc[idx, 'ReturnBid1'].values); rl = np.zeros(len(bd))
        for i in range(1, len(bd)):
            if bd[i] == bd[i-1] and bd[i] != 0: rl[i] = rl[i-1] + 1
        feat.loc[idx, 'BidRunLength'] = rl
        for col in ['ReturnBid1', 'ReturnAsk1', 'Spread']:
            s = feat.loc[idx, col] if col == 'Spread' else df.loc[idx, col]
            for w in [50, 100]:
                feat.loc[idx, f'{col}_rskew_{w}'] = s.rolling(w, min_periods=10).skew().fillna(0).values
                feat.loc[idx, f'{col}_rkurt_{w}'] = s.rolling(w, min_periods=10).kurt().fillna(0).values
        for col in ['ReturnBid1_abs', 'ReturnAsk1_abs', 'Spread_abs']:
            s = feat.loc[idx, col]
            for w in [50, 100]:
                rm = s.rolling(w, min_periods=1).mean()
                feat.loc[idx, f'{col}_ratio_{w}'] = (s / (rm + 1e-10)).values
        for col in ['TradeBidSize', 'TradeAskSize', 'Total_cancel']:
            s = df.loc[idx, col] if col != 'Total_cancel' else feat.loc[idx, col]
            for w in [50, 100]:
                rm = s.rolling(w, min_periods=1).mean()
                feat.loc[idx, f'{col}_ratio_{w}'] = (s / (rm + 1e-10)).values
        for col in ['ReturnBid1', 'ReturnAsk1']:
            s = df.loc[idx, col]
            for w in [50, 100, 500]:
                feat.loc[idx, f'{col}_cumsum_{w}'] = s.rolling(w, min_periods=1).sum().values

    for col in ['ReturnBid1', 'ReturnAsk1', 'Spread']:
        raw = feat[col] if col == 'Spread' else df[col]
        for w in [50, 100]:
            feat[f'{col}_zscore_{w}'] = ((raw.values - feat[f'{col}_rmean_{w}'].values) /
                                         (feat[f'{col}_rstd_{w}'].values + 1e-10))
    feat['Spread_x_EventRate'] = feat['Spread_abs'].values * feat.get('EventRate_50', pd.Series(0)).values
    feat['Return_x_TimeDelta'] = (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values) * feat['TimeDelta_inv'].values
    feat['Size_x_Return'] = feat['Total_size'].values * (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values)
    feat['Cancel_x_Spread'] = feat['Total_cancel'].values * feat['Spread_abs'].values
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
train_feat = train_feat[common_cols]; val_feat = val_feat[common_cols]; test_feat = test_feat[common_cols]
print(f"\nAligned feature columns: {len(common_cols)}")


# %% ============================================================
# SECTION 4: SCALING
# ============================================================
print("\n" + "=" * 60)
print("SECTION 4: SCALING")
print("=" * 60)

scaler = StandardScaler()
train_scaled = np.clip(scaler.fit_transform(train_feat.values.astype(np.float32)), -10, 10)
val_scaled = np.clip(scaler.transform(val_feat.values.astype(np.float32)), -10, 10)
test_scaled = np.clip(scaler.transform(test_feat.values.astype(np.float32)), -10, 10)
print(f"Train: {train_scaled.shape}, Val: {val_scaled.shape}, Test: {test_scaled.shape}")
del train_feat, val_feat, test_feat; gc.collect()


# %% ============================================================
# SECTION 5: STAGE 1 — UNSUPERVISED ENSEMBLE (V2 base)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: STAGE 1 — UNSUPERVISED ENSEMBLE")
print("=" * 60)

train_sub = np.random.choice(len(train_scaled), min(200000, len(train_scaled)), replace=False)
train_mean = train_scaled.mean(axis=0)
train_std = train_scaled.std(axis=0) + 1e-10

# Component 1: Isolation Forest
print("  Training Isolation Forest...")
iso = IsolationForest(n_estimators=500, max_samples=10000,
                       contamination='auto', random_state=42, n_jobs=-1)
iso.fit(train_scaled[train_sub])
if_test = -iso.score_samples(test_scaled)
if_val = -iso.score_samples(val_scaled)

# Component 2: PCA Reconstruction Error
print("  Training PCA...")
pca = PCA(n_components=30, random_state=42)
pca.fit(train_scaled[train_sub])
pca_test = np.mean((test_scaled - pca.inverse_transform(pca.transform(test_scaled)))**2, axis=1)
pca_val = np.mean((val_scaled - pca.inverse_transform(pca.transform(val_scaled)))**2, axis=1)

# Component 3: Mean Absolute Z-Score
z_test = np.mean(np.abs((test_scaled - train_mean) / train_std), axis=1)
z_val = np.mean(np.abs((val_scaled - train_mean) / train_std), axis=1)

# Component 4: Mahalanobis Distance
print("  Computing Mahalanobis...")
tp = pca.transform(train_scaled[train_sub])
center = tp.mean(axis=0)
cov_inv = np.linalg.inv(np.cov(tp.T) + 1e-6 * np.eye(30))
def mahal(X):
    d = pca.transform(X) - center
    return np.sqrt(np.sum(d @ cov_inv * d, axis=1))
mah_test = mahal(test_scaled)
mah_val = mahal(val_scaled)
del tp

# Build V2 ensemble (rank-normalized in combined test+val space)
print("  Building ensemble...")
components = {'IF': (if_test, if_val), 'PCA': (pca_test, pca_val),
              'Z': (z_test, z_val), 'Mah': (mah_test, mah_val)}
combined_ranks = {}
for name, (t_scores, v_scores) in components.items():
    combined = np.concatenate([t_scores, v_scores])
    combined_ranks[name] = stats.rankdata(combined) / len(combined)

n_test = len(test_scaled)
v2_test = sum(combined_ranks[c][:n_test] for c in components) / len(components)
v2_val = sum(combined_ranks[c][n_test:] for c in components) / len(components)

print(f"\n  V2 ensemble: test_mean={v2_test.mean():.4f}, val_mean={v2_val.mean():.4f}")
print(f"  Val p95={np.percentile(v2_val, 95):.4f} (should be low)")


# %% ============================================================
# SECTION 6: STAGE 2 — SELF-TRAINED XGBOOST
# ============================================================
print("\n" + "=" * 60)
print("SECTION 6: STAGE 2 — SELF-TRAINED XGBOOST")
print("=" * 60)
print("Using V2 ensemble scores to identify likely anomalies in test data,")
print("then training XGBoost to learn real fraud patterns.")

# Top 10% of V2-scored test samples = pseudo-anomalies
TOP_PCT = 0.10
threshold = np.percentile(v2_test, 100 * (1 - TOP_PCT))
pseudo_anom_mask = v2_test >= threshold
pseudo_anom = test_scaled[pseudo_anom_mask]
n_anom = len(pseudo_anom)
print(f"\n  Pseudo-anomalies: {n_anom} test samples (top {TOP_PCT*100:.0f}%)")
print(f"  Score threshold: {threshold:.4f}")

# Training data: normal (from training set) + pseudo-anomalies (from test set)
n_norm = min(n_anom * 2, 200000)
idx_norm = np.random.choice(len(train_scaled), n_norm, replace=False)

xgb_X = np.vstack([train_scaled[idx_norm], pseudo_anom])
xgb_y = np.concatenate([np.zeros(n_norm), np.ones(n_anom)])
perm = np.random.permutation(len(xgb_X))
xgb_X, xgb_y = xgb_X[perm], xgb_y[perm]

print(f"  XGBoost training set: {n_norm} normal + {n_anom} pseudo-anomaly")

t0 = time.time()
xgb_model = xgb.XGBClassifier(
    n_estimators=500, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
    eval_metric='auc', random_state=42, n_jobs=-1, use_label_encoder=False
)
xgb_model.fit(xgb_X, xgb_y, verbose=False)
print(f"  Training done in {time.time()-t0:.1f}s")

xgb_test = xgb_model.predict_proba(test_scaled)[:, 1]
xgb_val = xgb_model.predict_proba(val_scaled)[:, 1]

print(f"\n  XGBoost scores:")
print(f"    Test: mean={xgb_test.mean():.4f}, p95={np.percentile(xgb_test, 95):.4f}")
print(f"    Val:  mean={xgb_val.mean():.6f} (should be ~0)")
print(f"    Correlation with V2: {np.corrcoef(xgb_test, v2_test)[0,1]:.3f}")

del xgb_X, xgb_y; gc.collect()


# %% ============================================================
# SECTION 7: STAGE 3 — BLEND V2 + SELF-TRAINED XGBOOST
# ============================================================
print("\n" + "=" * 60)
print("SECTION 7: STAGE 3 — FINAL BLEND")
print("=" * 60)

# Rank-normalize both in combined test+val space, then blend
ALPHA = 0.5  # 50% V2, 50% XGBoost

combined_v2 = np.concatenate([v2_test, v2_val])
combined_xgb = np.concatenate([xgb_test, xgb_val])
r_v2 = stats.rankdata(combined_v2) / len(combined_v2)
r_xgb = stats.rankdata(combined_xgb) / len(combined_xgb)

blend = (1 - ALPHA) * r_v2 + ALPHA * r_xgb
final_test = blend[:n_test]
final_val = blend[n_test:]

print(f"Blend: {(1-ALPHA)*100:.0f}% V2 unsupervised + {ALPHA*100:.0f}% self-trained XGBoost")
print(f"\nFinal scores:")
print(f"  Test: mean={final_test.mean():.4f}, median={np.median(final_test):.4f}, "
      f"p95={np.percentile(final_test, 95):.4f}")
print(f"  Val:  mean={final_val.mean():.4f}, p95={np.percentile(final_val, 95):.4f}")


# %% ============================================================
# SECTION 8: GENERATE SUBMISSION
# ============================================================
print("\n" + "=" * 60)
print("SECTION 8: GENERATE SUBMISSION")
print("=" * 60)

submission = pd.DataFrame({'ID': test_ids, 'TARGET': final_test})
submission.to_csv('submission.csv', index=False, float_format='%.10f')
print(f"Saved submission.csv ({len(submission)} rows)")

print(f"\nScore distribution:")
print(f"  Mean:   {final_test.mean():.4f}")
print(f"  Median: {np.median(final_test):.4f}")
print(f"  P5:     {np.percentile(final_test, 5):.4f}")
print(f"  P95:    {np.percentile(final_test, 95):.4f}")
print(f"  Fraction > 0.5: {(final_test > 0.5).mean():.4f}")
print(f"  Fraction > 0.7: {(final_test > 0.7).mean():.4f}")
print(f"  Fraction < 0.3: {(final_test < 0.3).mean():.4f}")
print(f"\nFirst 10 rows:\n{submission.head(10)}")


# %% ============================================================
# SECTION 9: VISUALIZATIONS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 9: VISUALIZATIONS")
print("=" * 60)

# Plot 1: V2 vs XGBoost vs Blend score distributions
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].hist(v2_test, bins=150, alpha=0.7, color='steelblue', edgecolor='none')
axes[0].set_title(f'V2 Unsupervised\nmean={v2_test.mean():.3f}')
axes[0].set_xlabel('Score')

axes[1].hist(xgb_test, bins=150, alpha=0.7, color='darkorange', edgecolor='none')
axes[1].set_title(f'Self-Trained XGBoost\nmean={xgb_test.mean():.3f}')
axes[1].set_xlabel('Score')

axes[2].hist(final_test, bins=150, alpha=0.7, color='green', edgecolor='none')
axes[2].axvline(0.5, color='red', ls='--')
axes[2].set_title(f'Final Blend ({(1-ALPHA)*100:.0f}/{ALPHA*100:.0f})\nmean={final_test.mean():.3f}')
axes[2].set_xlabel('Score')
plt.tight_layout()
plt.show()

# Plot 2: Test vs Val final scores
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(final_test, bins=200, alpha=0.7, color='steelblue', edgecolor='none')
axes[0].set_title(f'Test Scores (normal + anomalies)')
axes[0].set_xlabel('Anomaly Score')
axes[1].hist(final_val, bins=200, alpha=0.7, color='green', edgecolor='none')
axes[1].set_title(f'Val Scores (all normal)')
axes[1].set_xlabel('Anomaly Score')
plt.tight_layout()
plt.show()

# Plot 3: Feature importance from self-trained XGBoost
fi = pd.Series(xgb_model.feature_importances_, index=common_cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 8))
fi_top = fi.head(20)
ax.barh(range(len(fi_top)), fi_top.values, color='steelblue')
ax.set_yticks(range(len(fi_top)))
ax.set_yticklabels(fi_top.index, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Feature Importance')
ax.set_title('Self-Trained XGBoost — Top 20 Features\n(Features that distinguish real fraud from normal)')
plt.tight_layout()
plt.show()


# %% ============================================================
# SECTION 10: SAVE ARTIFACTS
# ============================================================
print("\n" + "=" * 60)
print("SECTION 10: SAVE ARTIFACTS")
print("=" * 60)

pickle.dump(scaler, open('models/scaler_v5.pkl', 'wb'))
pickle.dump(common_cols, open('models/feature_columns_v5.pkl', 'wb'))
pickle.dump(iso, open('models/iso_forest_v5.pkl', 'wb'))
pickle.dump(pca, open('models/pca_v5.pkl', 'wb'))
pickle.dump(xgb_model, open('models/xgb_selftrain_v5.pkl', 'wb'))

print("Saved to models/")
print("\n" + "=" * 60)
print("DONE — V5 submission generated.")
print("=" * 60)
