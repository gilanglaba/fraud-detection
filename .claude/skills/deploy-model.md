# Skill: Deploy Model

## When to Use
When preparing a model for deployment — generating Kaggle submission, saving artifacts, or packaging for production.

## Submission Generation

### File Format
```python
submission = pd.DataFrame({
    'ID': test_ids,           # From test['index'].values
    'TARGET': final_scores    # Float [0, 1], higher = more anomalous
})
submission.to_csv('submission.csv', index=False, float_format='%.10f')
```
- Use `float_format='%.10f'` to avoid scientific notation truncation
- TARGET should be probabilities/scores in [0, 1], not binary labels
- Must have exactly 289,101 rows matching test data

### Pre-Submission Checks
```python
# Row count
assert len(submission) == 289101, f"Wrong row count: {len(submission)}"

# ID coverage
assert submission['ID'].min() == 0
assert submission['ID'].max() == 289100
assert submission['ID'].nunique() == 289101

# No NaN
assert submission['TARGET'].isna().sum() == 0

# Score range
assert submission['TARGET'].min() >= 0
assert submission['TARGET'].max() <= 1

# Sanity: not all same value
assert submission['TARGET'].std() > 0.01

# Distribution check
print(f"Mean: {submission['TARGET'].mean():.4f}")
print(f"Fraction > 0.5: {(submission['TARGET'] > 0.5).mean():.4f}")
print(f"Fraction < 0.01: {(submission['TARGET'] < 0.01).mean():.4f}")
```

## Model Artifacts to Save

### Required Artifacts (per version)
```python
import pickle

# Scaler (needed to transform new data)
pickle.dump(scaler, open(f'models/scaler_v{N}.pkl', 'wb'))

# Feature column list (needed to align features)
pickle.dump(common_cols, open(f'models/feature_columns_v{N}.pkl', 'wb'))

# Isolation Forest model
pickle.dump(iso, open(f'models/iso_forest_v{N}.pkl', 'wb'))

# PCA model
pickle.dump(pca, open(f'models/pca_v{N}.pkl', 'wb'))

# Training statistics (for Z-score and Mahalanobis)
pickle.dump({
    'train_mean': train_mean,
    'train_std': train_std,
    'pca_center': pca_center,
    'pca_cov_inv': pca_cov_inv,
}, open(f'models/stats_v{N}.pkl', 'wb'))
```

### Optional Artifacts
```python
# XGBoost model (if using pseudo-classifier)
pickle.dump(xgb_model, open(f'models/xgb_v{N}.pkl', 'wb'))

# Autoencoder (if using)
torch.save(ae.state_dict(), f'models/autoencoder_v{N}.pt')
```

## Inference Pipeline (for new data)

### Loading a Saved Model
```python
scaler = pickle.load(open(f'models/scaler_v{N}.pkl', 'rb'))
common_cols = pickle.load(open(f'models/feature_columns_v{N}.pkl', 'rb'))
iso = pickle.load(open(f'models/iso_forest_v{N}.pkl', 'rb'))
pca = pickle.load(open(f'models/pca_v{N}.pkl', 'rb'))
stats_dict = pickle.load(open(f'models/stats_v{N}.pkl', 'rb'))
```

### Scoring New Data
```python
# 1. Engineer features (same function as training)
new_feat = engineer_features(new_data)
new_feat = new_feat[common_cols]

# 2. Scale (using saved scaler)
new_scaled = np.clip(scaler.transform(new_feat.values.astype(np.float32)), -10, 10)

# 3. Score with each component
scores = {}
scores['IF'] = -iso.score_samples(new_scaled)
scores['PCA'] = np.mean((new_scaled - pca.inverse_transform(pca.transform(new_scaled)))**2, axis=1)
scores['Z'] = np.mean(np.abs((new_scaled - stats_dict['train_mean']) / stats_dict['train_std']), axis=1)
d = pca.transform(new_scaled) - stats_dict['pca_center']
scores['Mah'] = np.sqrt(np.sum(d @ stats_dict['pca_cov_inv'] * d, axis=1))

# 4. Ensemble (rank within the new data)
from scipy import stats as sp_stats
final = sum(sp_stats.rankdata(scores[c]) / len(new_scaled) for c in scores) / len(scores)
```

## Colab Deployment Notes
- Each notebook file is self-contained and runnable on Google Colab
- Upload train_data.csv, val_data.csv, test_data.csv to Colab
- Run all cells top to bottom
- Download submission.csv from Colab
- Upload to Kaggle

## Version Naming Convention
```
notebook_best_model.py      # V1 (original, no suffix)
notebook_best_model_v2.py   # V2
notebook_best_model_v{N}.py # VN
submission.csv              # Latest submission (overwritten)
submission_v{N}_*.csv       # Archived submissions
```
