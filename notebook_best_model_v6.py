#!/usr/bin/env python3
"""
Detecting Market Manipulation in LOB Data — V6: Deep Autoencoder Ensemble
V2 unsupervised (0.92 AUC) + deep autoencoder for non-linear anomaly detection.
5 components: IsolationForest, PCA, Z-Score, Mahalanobis, Autoencoder(x3 seeds).
Copy into Google Colab / Jupyter cell-by-cell.
"""

# %% ============================================================
# SECTION 1: IMPORTS & SETUP
# ============================================================
# In Colab/Jupyter: %matplotlib inline
# If on Colab, PyTorch is pre-installed. Otherwise: pip install torch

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

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
np.random.seed(42)
torch.manual_seed(42)
os.makedirs('models', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available()
                       else 'mps' if torch.backends.mps.is_available()
                       else 'cpu')
print(f"All imports successful. Device: {device}")


# %% ============================================================
# SECTION 2: DATA LOADING
# ============================================================
print("=" * 60)
print("SECTION 2: DATA LOADING")
print("=" * 60)

train = pd.read_csv("train_data.csv")
val = pd.read_csv("val_data.csv")
test = pd.read_csv("test_data.csv")
print(f"Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")

test_ids = test['index'].values

for col in train.select_dtypes(include=[np.number]).columns:
    if col in test.columns and test[col].isnull().any():
        test[col].fillna(train[col].median(), inplace=True)

le = LabelEncoder()
le.fit(pd.concat([train['ExternalSymbol'], val['ExternalSymbol'],
                   test['ExternalSymbol']]).unique())
for df in [train, val, test]:
    df['Symbol_encoded'] = le.transform(df['ExternalSymbol'])
print(f"Symbols: {list(le.classes_)}")


# %% ============================================================
# SECTION 3: FEATURE ENGINEERING (174 features)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 3: FEATURE ENGINEERING")
print("=" * 60)

def engineer_features(df):
    feat = pd.DataFrame(index=df.index)
    for col in ['Time','MilliSeconds','TimeInMilliSecs','ReturnBid1','ReturnAsk1',
                'DerivativeReturnBid1','DerivativeReturnAsk1','BidSize1','AskSize1',
                'TradeBidSize','TradeAskSize','CancelledBidSize','CancelledAskSize',
                'TradeBidIndicator','TradeAskIndicator','CancelledBidIndicator',
                'CancelledAskIndicator','Symbol_encoded']:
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

    print("  Computing rolling features...")
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym; idx = df.index[mask]
        for col in ['ReturnBid1','ReturnAsk1','Spread','DerivativeReturnBid1','DerivativeReturnAsk1','BidSize1','AskSize1','TradeBidSize','TradeAskSize']:
            s = feat.loc[idx, col] if col == 'Spread' else df.loc[idx, col]
            for w in [10, 50, 100, 500]:
                r = s.rolling(w, min_periods=1)
                feat.loc[idx, f'{col}_rmean_{w}'] = r.mean().values
                feat.loc[idx, f'{col}_rstd_{w}'] = r.std().fillna(0).values
        td = feat.loc[idx, 'TimeDelta']
        for w in [10, 50, 100, 500]:
            rt = td.rolling(w, min_periods=1)
            feat.loc[idx, f'EventRate_{w}'] = 1.0 / (rt.mean().values + 1.0)
            feat.loc[idx, f'TimeDelta_rstd_{w}'] = rt.std().fillna(0).values
        bs = np.sign(df.loc[idx, 'ReturnBid1']); as_ = np.sign(df.loc[idx, 'ReturnAsk1'])
        bc = (bs.diff().abs() > 0).astype(float); ac = (as_.diff().abs() > 0).astype(float)
        for w in [10, 50, 100, 500]:
            feat.loc[idx, f'BidSignChange_{w}'] = bc.rolling(w, min_periods=1).sum().values
            feat.loc[idx, f'AskSignChange_{w}'] = ac.rolling(w, min_periods=1).sum().values
        bd = np.sign(df.loc[idx, 'ReturnBid1'].values); rl = np.zeros(len(bd))
        for i in range(1, len(bd)):
            if bd[i] == bd[i-1] and bd[i] != 0: rl[i] = rl[i-1] + 1
        feat.loc[idx, 'BidRunLength'] = rl
        for col in ['ReturnBid1','ReturnAsk1','Spread']:
            s = feat.loc[idx, col] if col == 'Spread' else df.loc[idx, col]
            for w in [50, 100]:
                feat.loc[idx, f'{col}_rskew_{w}'] = s.rolling(w, min_periods=10).skew().fillna(0).values
                feat.loc[idx, f'{col}_rkurt_{w}'] = s.rolling(w, min_periods=10).kurt().fillna(0).values
        for col in ['ReturnBid1_abs','ReturnAsk1_abs','Spread_abs']:
            s = feat.loc[idx, col]
            for w in [50, 100]:
                rm = s.rolling(w, min_periods=1).mean()
                feat.loc[idx, f'{col}_ratio_{w}'] = (s / (rm + 1e-10)).values
        for col in ['TradeBidSize','TradeAskSize','Total_cancel']:
            s = df.loc[idx, col] if col != 'Total_cancel' else feat.loc[idx, col]
            for w in [50, 100]:
                rm = s.rolling(w, min_periods=1).mean()
                feat.loc[idx, f'{col}_ratio_{w}'] = (s / (rm + 1e-10)).values
        for col in ['ReturnBid1','ReturnAsk1']:
            s = df.loc[idx, col]
            for w in [50, 100, 500]:
                feat.loc[idx, f'{col}_cumsum_{w}'] = s.rolling(w, min_periods=1).sum().values

    for col in ['ReturnBid1','ReturnAsk1','Spread']:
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

for label, df_ref in [("TRAIN", train), ("VAL", val), ("TEST", test)]:
    print(f"\nProcessing {label}...")
    t0 = time.time()
    if label == "TRAIN": train_feat = engineer_features(df_ref)
    elif label == "VAL": val_feat = engineer_features(df_ref)
    else: test_feat = engineer_features(df_ref)
    print(f"  Done in {time.time()-t0:.1f}s")

common_cols = sorted(set(train_feat.columns) & set(val_feat.columns) & set(test_feat.columns))
train_feat = train_feat[common_cols]; val_feat = val_feat[common_cols]; test_feat = test_feat[common_cols]
print(f"\nAligned: {len(common_cols)} features")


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
input_dim = train_scaled.shape[1]


# %% ============================================================
# SECTION 5: UNSUPERVISED COMPONENTS (4 from V2)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 5: UNSUPERVISED COMPONENTS")
print("=" * 60)

train_sub = np.random.choice(len(train_scaled), min(200000, len(train_scaled)), replace=False)
train_mean = train_scaled.mean(axis=0)
train_std = train_scaled.std(axis=0) + 1e-10

# 1. Isolation Forest
print("  Training Isolation Forest...")
iso = IsolationForest(n_estimators=500, max_samples=10000, contamination='auto',
                       random_state=42, n_jobs=-1)
iso.fit(train_scaled[train_sub])
scores_test = {'IF': -iso.score_samples(test_scaled)}
scores_val = {'IF': -iso.score_samples(val_scaled)}

# 2. PCA Reconstruction Error
print("  Training PCA...")
pca = PCA(n_components=30, random_state=42)
pca.fit(train_scaled[train_sub])
scores_test['PCA'] = np.mean((test_scaled - pca.inverse_transform(pca.transform(test_scaled)))**2, axis=1)
scores_val['PCA'] = np.mean((val_scaled - pca.inverse_transform(pca.transform(val_scaled)))**2, axis=1)

# 3. Mean Absolute Z-Score
scores_test['Z'] = np.mean(np.abs((test_scaled - train_mean) / train_std), axis=1)
scores_val['Z'] = np.mean(np.abs((val_scaled - train_mean) / train_std), axis=1)

# 4. Mahalanobis Distance
print("  Computing Mahalanobis...")
tp = pca.transform(train_scaled[train_sub])
center = tp.mean(axis=0)
cov_inv = np.linalg.inv(np.cov(tp.T) + 1e-6 * np.eye(30))
def mahal(X):
    d = pca.transform(X) - center
    return np.sqrt(np.sum(d @ cov_inv * d, axis=1))
scores_test['Mah'] = mahal(test_scaled)
scores_val['Mah'] = mahal(val_scaled)
del tp

for name in scores_test:
    print(f"  {name}: test_mean={scores_test[name].mean():.4f}, val_mean={scores_val[name].mean():.4f}")


# %% ============================================================
# SECTION 6: DEEP AUTOENCODER (3-seed ensemble)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 6: DEEP AUTOENCODER (3-seed ensemble)")
print("=" * 60)

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 16)
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

def train_autoencoder(model, train_data, val_data, epochs=60, lr=1e-3, batch_size=2048, patience=8):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(train_data), batch_size=batch_size, shuffle=True)
    best_val_loss = float('inf'); wait = 0; best_state = None
    for epoch in range(epochs):
        model.train()
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(val_data), val_data).item()
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss; wait = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= patience:
            print(f"    Early stop at epoch {epoch+1}")
            break
    model.load_state_dict(best_state)
    return best_val_loss

def compute_ae_scores(model, X, batch_size=4096):
    model.eval(); all_scores = []
    for i in range(0, len(X), batch_size):
        batch = torch.FloatTensor(X[i:i+batch_size]).to(device)
        with torch.no_grad():
            recon = model(batch)
            mse = torch.mean((batch - recon)**2, dim=1)
            all_scores.append(mse.cpu().numpy())
    return np.concatenate(all_scores)

# Train 3 AEs with different seeds and average (more stable)
train_tensor = torch.FloatTensor(train_scaled[:500000]).to(device)
val_tensor = torch.FloatTensor(val_scaled[:50000]).to(device)

ae_test_all = []
ae_val_all = []
for seed in [42, 123, 456]:
    print(f"\n  Training AE (seed={seed})...")
    t0 = time.time()
    torch.manual_seed(seed)
    ae = Autoencoder(input_dim).to(device)
    vloss = train_autoencoder(ae, train_tensor, val_tensor)
    t_scores = compute_ae_scores(ae, test_scaled)
    v_scores = compute_ae_scores(ae, val_scaled)
    ae_test_all.append(t_scores)
    ae_val_all.append(v_scores)
    print(f"    vloss={vloss:.6f}, test_mean={t_scores.mean():.4f}, time={time.time()-t0:.1f}s")

# Average across seeds
scores_test['AE'] = np.mean(ae_test_all, axis=0)
scores_val['AE'] = np.mean(ae_val_all, axis=0)
print(f"\n  AE ensemble: test_mean={scores_test['AE'].mean():.4f}, val_mean={scores_val['AE'].mean():.4f}")
print(f"  Correlation AE vs PCA: {np.corrcoef(scores_test['AE'], scores_test['PCA'])[0,1]:.3f}")

del train_tensor, val_tensor; gc.collect()


# %% ============================================================
# SECTION 7: RANK-BASED ENSEMBLE (5 components)
# ============================================================
print("\n" + "=" * 60)
print("SECTION 7: RANK-BASED ENSEMBLE")
print("=" * 60)

components = ['IF', 'PCA', 'Z', 'Mah', 'AE']
n_test = len(test_scaled)

# Rank-normalize in combined test+val space
combined_ranks = {}
for name in components:
    combined = np.concatenate([scores_test[name], scores_val[name]])
    combined_ranks[name] = stats.rankdata(combined) / len(combined)

# Equal-weight ensemble
final_test = sum(combined_ranks[c][:n_test] for c in components) / len(components)
final_val = sum(combined_ranks[c][n_test:] for c in components) / len(components)

print(f"Components: {components}")
print(f"Test: mean={final_test.mean():.4f}, median={np.median(final_test):.4f}, p95={np.percentile(final_test, 95):.4f}")
print(f"Val:  mean={final_val.mean():.4f}, p95={np.percentile(final_val, 95):.4f}")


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

# Plot 1: Component distributions
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for i, name in enumerate(components):
    axes[i].hist(scores_test[name], bins=100, alpha=0.6, color='steelblue', density=True, edgecolor='none', label='Test')
    axes[i].hist(scores_val[name], bins=100, alpha=0.5, color='green', density=True, edgecolor='none', label='Val')
    axes[i].set_title(name); axes[i].legend(fontsize=8)
axes[5].hist(final_test, bins=100, alpha=0.7, color='darkorange', edgecolor='none')
axes[5].axvline(0.5, color='red', ls='--')
axes[5].set_title('ENSEMBLE')
plt.tight_layout(); plt.show()

# Plot 2: Correlation heatmap
fig, ax = plt.subplots(figsize=(7, 5))
rank_df = pd.DataFrame({n: stats.rankdata(np.concatenate([scores_test[n], scores_val[n]])) for n in components})
sns.heatmap(rank_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax, vmin=0.5, vmax=1)
ax.set_title('Component Correlations'); plt.tight_layout(); plt.show()

# Plot 3: Val vs Test
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(final_test, bins=200, alpha=0.7, color='steelblue', edgecolor='none')
axes[0].set_title(f'Test ({(final_test>0.5).mean()*100:.0f}% > 0.5)')
axes[1].hist(final_val, bins=200, alpha=0.7, color='green', edgecolor='none')
axes[1].set_title(f'Val (all normal, mean={final_val.mean():.3f})')
plt.tight_layout(); plt.show()

print("\n" + "=" * 60)
print("DONE — V6 submission generated.")
print("=" * 60)
