# Skill: New Experiment

## When to Use
When starting a new model iteration (V7, V8, etc.).

## Workflow

### Step 1: Create New File
```bash
cp notebook_best_model_v{PREV}.py notebook_best_model_v{NEW}.py
```
NEVER modify existing version files. Always create a new `v{N+1}`.

### Step 2: Document Hypothesis
At the top of the file, add a docstring:
```python
"""
V{N}: {Short description}
Hypothesis: {What we're testing and why we think it'll work}
Baseline: V2 (0.923 AUC)
"""
```

### Step 3: Implement Changes
- Start from V2 as the base (not the previous failed version)
- V2's 4 components (IF+PCA+Z+Mah) with 174 features is the proven baseline
- Make ONE change at a time — don't combine multiple untested ideas

### Step 4: Experiment Locally First
Run internal experiments before producing the clean notebook:
```python
# Test the hypothesis
# Compare correlation with V2 scores
corr = np.corrcoef(new_scores, v2_scores)[0,1]
# If corr > 0.99: change is negligible, probably won't help
# If corr < 0.7: change is very different, could be breakthrough or disaster
```

### Step 5: Evaluate
Follow the `evaluate` skill checklist. Key checks:
- Val scores must be low
- Compare against V2 baseline correlation
- Check component correlations if ensemble

### Step 6: Generate Submission
```python
submission = pd.DataFrame({'ID': test_ids, 'TARGET': final_scores})
submission.to_csv('submission.csv', index=False, float_format='%.10f')
```

### Step 7: Upload & Log
After Kaggle result:
1. Update `docs/model-iterations.md` with result and lessons
2. Update the summary table at the top
3. Update `CLAUDE.md` status table if new best

## Decision Framework

### When to Try Additive Changes (low risk)
- New feature that captures a known fraud pattern
- Different hyperparameter for existing component
- New rolling window size

### When to Try Structural Changes (high risk)
- Only after 3+ additive changes fail to improve
- New model family (e.g., sequence model, graph model)
- Fundamentally different feature representation

### What Has Already Failed (don't repeat)
- Adding 5th+ ensemble component to V2 (V3: 0.864, V5: 0.915, V6: 0.908)
- Synthetic anomaly pseudo-classification (V1: 0.79)
- Raw features without temporal engineering (V4: 0.58)
- Deep autoencoder (0.93 corr with PCA, V6: 0.908)
- Self-training with V2 pseudo-labels (V5: 0.915)
- KS-weighted optimization (led to V4 disaster)

### Ideas Not Yet Tried
- Sequence models (LSTM/Transformer autoencoder on event windows)
- Graph-based features (order flow networks)
- Frequency domain features (FFT of return series)
- Removing a V2 component to see if 3 beats 4
- Per-symbol ensemble weights (maybe some symbols need different component mix)
- Different PCA component counts (currently 30 — try 15 or 50)
