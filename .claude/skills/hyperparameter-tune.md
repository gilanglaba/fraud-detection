# Skill: Hyperparameter Tuning

## When to Use
When optimizing model hyperparameters. Use Optuna for structured search.

## Setup
```python
pip install optuna
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
```

## Search Spaces by Model

### Isolation Forest
```python
def objective_if(trial):
    n_estimators = trial.suggest_int('n_estimators', 200, 1000, step=100)
    max_samples = trial.suggest_int('max_samples', 5000, 50000, step=5000)
    # contamination is tricky — 'auto' is generally best

    iso = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                          contamination='auto', random_state=42, n_jobs=-1)
    iso.fit(train_scaled[train_sub])
    scores = -iso.score_samples(test_scaled)
    # Return proxy metric (val score should be low)
    val_scores = -iso.score_samples(val_scaled)
    return val_scores.mean()  # Minimize val anomaly scores

# Proven best: n_estimators=500, max_samples=10000
```

### PCA
```python
def objective_pca(trial):
    n_components = trial.suggest_int('n_components', 10, 60, step=5)

    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(train_scaled[train_sub])
    test_err = np.mean((test_scaled - pca.inverse_transform(pca.transform(test_scaled)))**2, axis=1)
    val_err = np.mean((val_scaled - pca.inverse_transform(pca.transform(val_scaled)))**2, axis=1)

    # Want: high test error, low val error
    return -(test_err.mean() / (val_err.mean() + 1e-10))  # Maximize ratio

# Proven best: n_components=30
```

### XGBoost (if using pseudo-classifier)
```python
def objective_xgb(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 800, step=100),
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'eval_metric': 'auc',
        'random_state': 42,
        'n_jobs': -1,
        'use_label_encoder': False,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(xgb_X, xgb_y, verbose=False)
    val_scores = model.predict_proba(val_scaled)[:, 1]
    return val_scores.mean()  # Minimize false positives on val

# Proven best: n_est=500, depth=7, lr=0.05, subsample=0.8, colsample=0.7, min_child=5
```

### Autoencoder
```python
def objective_ae(trial):
    bottleneck = trial.suggest_int('bottleneck', 8, 32, step=4)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [1024, 2048, 4096])

    dims = [input_dim, 128, 64, bottleneck]
    model = AE(dims).to(device)
    vloss = train_ae(model, train_tensor, val_tensor,
                     epochs=40, lr=lr, bs=batch_size, patience=5)
    return vloss  # Minimize validation reconstruction loss

# Proven best: bottleneck=16, lr=1e-3, weight_decay=1e-5, batch_size=2048
```

### Ensemble Weights
```python
def objective_weights(trial):
    w_if = trial.suggest_float('w_if', 0.1, 0.5)
    w_pca = trial.suggest_float('w_pca', 0.1, 0.5)
    w_z = trial.suggest_float('w_z', 0.1, 0.5)
    w_mah = trial.suggest_float('w_mah', 0.1, 0.5)
    total = w_if + w_pca + w_z + w_mah
    weights = [w_if/total, w_pca/total, w_z/total, w_mah/total]

    ens = sum(w * ranks[c] for c, w in zip(components, weights))
    val_ens = ens[n_test:]
    return val_ens.mean()  # Minimize val ensemble scores

# Proven best: equal weights (0.25 each). Tuned weights haven't helped.
```

## Running a Study
```python
study = optuna.create_study(direction='minimize')  # or 'maximize'
study.optimize(objective, n_trials=50, timeout=300)  # 5 min max

print(f"Best: {study.best_value:.6f}")
print(f"Params: {study.best_params}")
```

## Caveats
- All local metrics are proxies — Kaggle AUC is the real test
- Overfitting to proxy metrics is a real risk (V4: optimized KS → 0.58 AUC)
- The best hyperparameters we've found were from manual experimentation, not Optuna
- Consider: if V2's default params score 0.923, how much can tuning really add?
- Use Optuna for exploring new model families, not micro-optimizing proven configs
