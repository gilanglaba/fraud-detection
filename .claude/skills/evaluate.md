# Skill: Model Evaluation

## When to Use
After training a model, before generating submission. Also when comparing model versions.

## Primary Metric
**Kaggle AUC-ROC** — the only metric that matters. All local metrics are proxies.

## Local Evaluation Procedure

### Step 1: Score Statistics
Print for both val (all normal) and test (mixed):
```python
for name, scores in [("Val", val_scores), ("Test", test_scores)]:
    print(f"{name}:")
    print(f"  Mean:   {scores.mean():.6f}")
    print(f"  Std:    {scores.std():.6f}")
    print(f"  Median: {np.median(scores):.6f}")
    print(f"  P5:     {np.percentile(scores, 5):.6f}")
    print(f"  P95:    {np.percentile(scores, 95):.4f}")
    print(f"  P99:    {np.percentile(scores, 99):.4f}")
```

### Step 2: Sanity Checks
```python
# Val scores MUST be low (all normal samples)
assert val_scores.mean() < 0.5, "Val scores too high — model is broken"

# Test should have some high scores (anomalies)
print(f"Fraction > 0.5: {(test_scores > 0.5).mean():.4f}")
print(f"Fraction > 0.7: {(test_scores > 0.7).mean():.4f}")
print(f"Fraction < 0.3: {(test_scores < 0.3).mean():.4f}")
```

### Step 3: Component Correlation Check (ensembles)
```python
# Components with >0.95 correlation add no value
rank_df = pd.DataFrame({n: stats.rankdata(np.concatenate([st[n], sv[n]])) for n in components})
print(rank_df.corr().round(3))
```

### Step 4: Compare Against V2 Baseline
```python
# Load V2 submission for comparison
v2 = pd.read_csv('submission_v2_exact.csv')
corr = np.corrcoef(new_scores, v2['TARGET'].values)[0,1]
print(f"Correlation with V2 (0.923): {corr:.4f}")
# If >0.99 corr, new model is essentially identical — won't improve
# If <0.8 corr, new model is very different — could be better OR worse
```

## Visualization Checklist

### Required Plots (every version)
1. **Score distribution histogram** — test scores with 0.5 threshold line
2. **Val vs Test comparison** — side-by-side histograms
3. **Component distributions** — per-component test vs val overlay (ensembles only)

### Optional Plots
4. **Component correlation heatmap** — seaborn heatmap on rank-normalized scores
5. **Feature importance** — top 20 bar chart (XGBoost only)
6. **Per-symbol score breakdown** — check if one symbol dominates

### Plot Template
```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(test_scores, bins=200, alpha=0.7, color='steelblue', edgecolor='none')
axes[0].axvline(0.5, color='red', ls='--', label='0.5')
axes[0].set_title(f'Test (mean={test_scores.mean():.3f})')
axes[0].legend()

axes[1].hist(val_scores, bins=200, alpha=0.7, color='green', edgecolor='none')
axes[1].set_title(f'Val (mean={val_scores.mean():.3f})')
plt.tight_layout()
plt.show()
```

## Proxy Metrics — Trust Level

| Metric | Reliability | Notes |
|--------|------------|-------|
| Kaggle AUC-ROC | Ground truth | Only real metric |
| Val score mean | High | Must be low; if high, model is definitely bad |
| Component correlation | Medium | >0.95 means redundant; helpful for filtering |
| KS(test, val) | **UNRELIABLE** | Led to V4 catastrophe (KS=0.979 → AUC=0.58) |
| Synthetic AUC-ROC | **UNRELIABLE** | V1 got 1.0 synthetic → 0.79 real |
| p90 gap (test - val) | Low | Doesn't reliably predict Kaggle score |

## Score Progression Reference
| Version | Components | Kaggle AUC |
|---------|-----------|-----------|
| V2 | 4 (IF+PCA+Z+Mah) | **0.923** |
| V5 | 5 (V2+XGBoost) | 0.915 |
| V6 | 5 (V2+AE) | 0.908 |
| V3 | 9 (everything) | 0.864 |
| V1 | 1 (XGBoost) | 0.79 |
| V4 | 1 (raw OOD) | 0.58 |
