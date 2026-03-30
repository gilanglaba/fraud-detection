# ML Rules & Conventions

## Data Handling
- Always fit scalers, encoders, and statistical baselines on TRAIN data only, then transform val and test
- Fill test NaNs with train medians, never the other way around
- Preserve unscaled data if needed for specific scoring methods, but primary pipeline uses StandardScaler + clip to [-10, 10]

## Versioning
- Never overwrite previous version files — always create `notebook_best_model_v{N+1}.py`
- Each version file must be self-contained and runnable on Google Colab
- Keep all submission CSVs (submission_v*.csv) for comparison

## Experiment Tracking
- Log every Kaggle submission score in `docs/model-iterations.md` immediately after receiving results
- Document goal, approach, key changes, result, and lessons for each version
- Update the summary table at the top of model-iterations.md

## Ensemble Design
- Use rank normalization in combined test+val space (not separate normalization per dataset)
- Equal-weight averaging is the default — weighted schemes haven't proven better
- 4 components is the sweet spot (IF + PCA + Z-Score + Mahalanobis). Adding more dilutes signal
- Always check component correlations — highly correlated components (>0.95) add no value

## What Works
- Feature engineering with rolling windows (10, 50, 100, 500) captures temporal fraud patterns
- Per-symbol processing for rolling features (each stock has different normal behavior)
- Isolation Forest + PCA reconstruction error + Z-Score + Mahalanobis as core ensemble

## What Doesn't Work
- Synthetic anomaly generation for pseudo-classification — synthetic patterns don't match real fraud (V1: 0.79)
- Per-symbol raw OOD as sole signal — captures market shifts, not fraud (V4: 0.58)
- KS(test, val) as proxy metric — measures distributional shift, not fraud detection (led to V4 disaster)
- Adding >4 ensemble components — dilutes strongest signals (V3: 0.864, V5: 0.915 both worse than V2: 0.923)
- Deep autoencoder — 0.93 correlation with PCA, captures mostly same signal (V6: 0.908, worse than V2: 0.923)
- Adding ANY 5th component to V2's 4 — every attempt has scored worse (V5: 0.915, V6: 0.908, V3 with 9: 0.864)
- Non-linear models over linear — if PCA captures the signal, AE just adds noise. Don't assume non-linear is better

## Development Process
- Experiment on Claude's side first with multiple iterations, only deliver final clean code to user
- Each notebook file should have clear section headers with `# %%` cell markers for Colab
- Use `float_format='%.10f'` when saving submission CSVs to avoid scientific notation
- Print progress at each major step so user can track execution in Colab
