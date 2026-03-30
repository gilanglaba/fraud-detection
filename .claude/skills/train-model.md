# Skill: Train Model

## When to Use
When training any anomaly detection model for this LOB fraud detection project.

## Data Splitting Convention
```python
# NEVER fit anything on val or test
scaler = StandardScaler()
train_scaled = np.clip(scaler.fit_transform(train_feat.values.astype(np.float32)), -10, 10)
val_scaled = np.clip(scaler.transform(val_feat.values.astype(np.float32)), -10, 10)
test_scaled = np.clip(scaler.transform(test_feat.values.astype(np.float32)), -10, 10)
```

## Random Seeds
- Global: `np.random.seed(42)` at script top
- PyTorch: `torch.manual_seed(42)` if using AE
- All sklearn models: `random_state=42`
- Synthetic data generation: explicit seeds per function call (e.g., `seed=123`)
- Multi-seed AE ensemble: `[42, 123, 456]`

## Subsample Convention
- Isolation Forest: `train_sub = np.random.choice(len(train_scaled), min(200000, len(train_scaled)), replace=False)`
- PCA: fit on same `train_sub`
- Per-symbol models: `min(50000, len(sym_train))` per symbol

## Proven Model Configurations

### Isolation Forest (best config)
```python
IsolationForest(n_estimators=500, max_samples=10000, contamination='auto', random_state=42, n_jobs=-1)
```

### PCA Reconstruction Error
```python
PCA(n_components=30, random_state=42)
# Score = np.mean((X - pca.inverse_transform(pca.transform(X)))**2, axis=1)
```

### Mahalanobis Distance
```python
# In PCA-projected space (30 dims)
# Regularize covariance: np.cov(tp.T) + 1e-6 * np.eye(30)
```

### XGBoost (if using pseudo-classifier)
```python
xgb.XGBClassifier(
    n_estimators=500, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
    eval_metric='auc', random_state=42, n_jobs=-1, use_label_encoder=False
)
```

### Autoencoder (if using)
```python
# Architecture: input_dim → 128 → 64 → 32 → 16 (bottleneck) → mirror
# BatchNorm1d after each linear layer (before activation)
# Adam optimizer, lr=1e-3, weight_decay=1e-5
# ReduceLROnPlateau scheduler, patience=3, factor=0.5
# Early stopping patience=8
# Batch size: 2048
# Train on up to 500K samples
```

## Ensemble Assembly
```python
# ALWAYS rank-normalize in COMBINED test+val space
combined = np.concatenate([test_scores, val_scores])
ranks = stats.rankdata(combined) / len(combined)

# Equal-weight average (proven best — weighted schemes don't help)
final = sum(ranks_component[:n_test] for component) / n_components
```

## Anti-Patterns (DO NOT)
- Do NOT add more than 4 ensemble components — every attempt scored worse than V2's 4
- Do NOT use synthetic anomalies as sole training signal (V1: 0.79)
- Do NOT train on raw features without rolling/temporal engineering (V4: 0.58)
- Do NOT use weighted ensemble schemes — equal weights are more robust
- Do NOT trust synthetic validation AUC as proxy for real performance (1.0 synthetic → 0.79 real)

## Metrics to Print After Training
```python
print(f"Val scores (should be low): mean={v.mean():.6f}, p95={np.percentile(v,95):.6f}")
print(f"Test scores: mean={t.mean():.4f}, p95={np.percentile(t,95):.4f}")
print(f"Fraction > 0.5: {(t>0.5).mean():.4f}")
```

## Save Artifacts
```python
pickle.dump(scaler, open(f'models/scaler_v{N}.pkl', 'wb'))
pickle.dump(common_cols, open(f'models/feature_columns_v{N}.pkl', 'wb'))
pickle.dump(iso, open(f'models/iso_forest_v{N}.pkl', 'wb'))
pickle.dump(pca, open(f'models/pca_v{N}.pkl', 'wb'))
```
