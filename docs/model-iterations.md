# Model Iterations Log

## Summary

| Ver | File | Approach | Features | Components | Kaggle AUC | Verdict |
|-----|------|----------|----------|------------|-----------|---------|
| V1 | notebook_best_model.py | XGBoost pseudo-classifier | 122 | 1 (XGBoost) | 0.79 | Baseline |
| **V2** | **notebook_best_model_v2.py** | **Unsupervised ensemble** | **174** | **4 (IF+PCA+Z+Mah)** | **0.923** | **Best** |
| V3 | notebook_best_model_v3.py | Extended ensemble + iteration loop | 190 | 9 | 0.864 | Over-ensembled |
| V4 | notebook_best_model_v4.py | Per-symbol raw OOD | 14 | 1 (OOD) | 0.58 | Failed |
| V5 | notebook_best_model_v5.py | V2 + self-trained XGBoost | 174 | 4 + XGBoost | 0.915 | Second best |
| V6 | notebook_best_model_v6.py | V2 + deep autoencoder (3 seeds) | 174 | 5 (V2 + AE) | 0.908 | AE hurt score |

---

## V1 — XGBoost Pseudo-Classifier

**Goal**: Establish baseline using supervised learning with synthetic anomalies.

**Approach**: Generate synthetic anomalies mimicking pump-and-dump, layering, and quote stuffing by perturbing normal training data. Train XGBoost to classify normal vs synthetic. Use `predict_proba` as anomaly score.

**Details**:
- 122 engineered features (rolling mean/std at windows 10/50/100, sign changes, run lengths, z-scores, interactions)
- Training: 100K normal + 50K synthetic anomalies
- XGBoost: n_estimators=300, max_depth=6, lr=0.1

**Result**: 0.79 AUC-ROC

**Problem**: Synthetic anomalies are too "obvious" — the model learned what makes synthetic data look synthetic, not what makes real fraud look fraudulent. Achieved 1.0 AUC on synthetic validation but only 0.79 on real test.

**Lesson**: Pseudo-classifier quality depends entirely on synthetic anomaly quality. If the synthetic patterns don't match real fraud, the model fails.

---

## V2 — Unsupervised Ensemble (BEST: 0.923)

**Goal**: Remove dependency on synthetic anomalies by using purely unsupervised methods.

**Approach**: Learn what "normal" looks like, flag deviations. Ensemble of 4 methods that each model normality differently.

**Key Changes from V1**:
- Removed all synthetic anomaly generation
- Added window=500 to rolling features (captures longer manipulation episodes)
- Added rolling skewness/kurtosis, ratio features (current/rolling_mean), cumulative return sums
- 4 unsupervised components instead of 1 supervised model
- Rank normalization in combined test+val space

**Components**:
1. Isolation Forest (500 trees, max_samples=10K)
2. PCA Reconstruction Error (30 components)
3. Mean Absolute Z-Score (per-feature, relative to training mean/std)
4. Mahalanobis Distance (in PCA-projected space)

**Result**: **0.923 AUC-ROC**

**Why It Worked**: Each component captures a different aspect of "abnormal" — density (IF), linear structure (PCA), marginal deviation (Z), multivariate distance (Mahalanobis). The rank ensemble combines them robustly.

---

## V3 — Extended Ensemble with Iteration Loop (0.864)

**Goal**: Improve on V2 by adding more components and optimizing automatically.

**Key Changes from V2**:
- Expanded to 9 components: V2's 4 + Per-Symbol OOD, Per-Symbol IF, KS-Weighted Z-Score, XGBoost, Per-Symbol PCA
- 190 features (added rolling max, ask run length, bid-ask correlation, more interactions)
- Built-in 5-step optimization loop (weight tuning, power transforms, component selection, blending)
- Used KS(test, val) as proxy metric for optimization

**Result**: 0.864 AUC-ROC (worse than V2)

**Problems**:
1. Too many components diluted the strongest signals — equal-weight averaging of 9 components gave weak components too much influence
2. KS(test, val) proxy metric was misleading — it measures distributional difference, not fraud detection quality
3. The optimization loop optimized for the wrong proxy metric

**Lesson**: More components is NOT better. Less is more — 4 strong components beat 9 mixed-quality ones. Never optimize against an unreliable proxy metric.

---

## V4 — Per-Symbol Raw OOD (0.58)

**Goal**: Radically simplify — use only the strongest single signal discovered in V3 experiments.

**Approach**: For each stock symbol, compute [p0.2, p99.8] range from training data on 14 raw features (no time). Score = how far each test sample falls outside its symbol's range. No ensemble, no ML models.

**Key Changes from V3**:
- Stripped all feature engineering (only 14 raw features)
- Removed all ML models (IF, PCA, AE)
- Single method: per-symbol percentile-based OOD

**Result**: 0.58 AUC-ROC (catastrophic failure)

**Problems**:
1. Raw OOD detects ANY distributional difference, not just fraud — INTC test data was massively OOD due to market regime shift, drowning out real fraud signal
2. Min-max normalization made all INTC scores ~0.97 and everything else ~0
3. The KS proxy metric showed 0.979 (excellent) but real AUC was 0.58 — confirming KS is completely unreliable

**Lesson**: Per-symbol raw OOD captures market shifts, not fraud. Feature engineering (rolling stats, temporal patterns) is essential — fraud is defined by temporal structure, not single-point extremes. NEVER trust KS(test, val) alone.

---

## V5 — Self-Training with Pseudo-Labels (0.915)

**Goal**: Break V2's ceiling by learning from real fraud patterns in the test set.

**Approach**: Two-stage hybrid:
1. Stage 1: Run V2 unsupervised ensemble to identify top 10% test samples as pseudo-anomalies
2. Stage 2: Train XGBoost on train data (normal) vs pseudo-anomalies (real fraud patterns)
3. Stage 3: Blend V2 + XGBoost scores (50/50 rank-normalized)

**Key Changes from V2**:
- Same 174 features and 4 unsupervised components as V2
- Added self-trained XGBoost using V2's top scores as pseudo-labels
- XGBoost correlation with V2: 0.749 (genuinely different signal)
- XGBoost val scores near zero (correctly identifies normals)

**Result**: 0.915 AUC-ROC (slightly worse than V2)

**Problems**:
1. V2 is only 92% accurate, so ~8% of pseudo-anomalies are actually normal — this poisons XGBoost training
2. The XGBoost learned a noisier version of V2's signal rather than genuinely new patterns
3. Blending diluted V2's strong signal with XGBoost's noisier one

**Lesson**: Self-training requires high-quality pseudo-labels. At 0.92 AUC, V2 isn't accurate enough for clean pseudo-labeling. The 0.749 correlation shows XGBoost captured partially different signal, but the noise outweighed the benefit.

---

## V6 — Deep Autoencoder Ensemble (0.908)

**Goal**: Add non-linear anomaly detection via deep autoencoder to complement V2's linear methods.

**Approach**: V2's 4 components + deep autoencoder (3-seed ensemble for stability).

**Key Changes from V2**:
- Added deep autoencoder: 174 → 128 → 64 → 32 → 16 (bottleneck) → reconstruct
- Trained with MSE loss, Adam optimizer, BatchNorm, early stopping
- 3 different random seeds averaged for stable scores
- PyTorch with GPU/MPS auto-detection

**Architecture**: AE reconstruction error as 5th ensemble component, equal-weight rank average.

**Result**: 0.908 AUC-ROC (worse than V2's 0.923)

**Problems**:
1. AE had 0.93 correlation with PCA — almost identical signal, no new information
2. Adding AE as a 5th equal-weight component effectively diluted IF, Z-Score, and Mahalanobis contributions (each went from 25% to 20% weight)
3. AE reconstruction error on these features is essentially a non-linear version of PCA reconstruction — but the anomalies in this dataset are captured well enough by linear reconstruction
4. The 3-seed ensemble added stability but not diversity

**Lesson**: Non-linear models don't automatically beat linear ones. If PCA already captures the anomaly signal well, an autoencoder just adds noise. The V2 4-component ensemble is not just good — it may be near-optimal for this feature set. Every attempt to add a 5th component (V3: +5 components, V5: +XGBoost, V6: +AE) has scored worse than the original 4.

---

## Key Insights Across All Iterations

1. **V2's 4-component ensemble is the sweet spot** — every attempt to add a 5th+ component has scored worse (V3: 0.864, V5: 0.915, V6: 0.908 vs V2: 0.923)
2. **Feature engineering matters more than model choice** — 174 rolling/temporal features capture fraud patterns; raw features fail (V4: 0.58)
3. **Proxy metrics are unreliable** — KS(test, val) led to V4's catastrophe (0.979 KS → 0.58 AUC); local p90 gap doesn't predict Kaggle score well
4. **The 0.92 ceiling is real** — AE, self-training, extra components, more features all fail to break through. Likely requires fundamentally different approach (sequence models, graph features, or labeled data)
5. **Equal-weight rank averaging is robust** — weighted schemes and power transforms don't consistently help
6. **Less is more for ensembles** — 4 high-quality components > 9 mixed-quality ones. Adding a component that's >0.9 correlated with existing ones just dilutes the ensemble
7. **Non-linear does not beat linear here** — AE (0.93 corr with PCA) added no new signal. PCA's linear reconstruction already captures anomalies effectively on these features
8. **Score degradation pattern**: V2 (4 comp) 0.923 → V5 (5 comp) 0.915 → V6 (5 comp) 0.908 → V3 (9 comp) 0.864. More components = worse. The relationship is nearly monotonic.

## Next Steps to Try
- Sequence models (LSTM autoencoder on event sequences)
- Graph-based features (order flow networks)
- Frequency domain features (FFT of return series)
- External data (market microstructure features)
- Accept 0.923 as near-ceiling for this feature set and approach
