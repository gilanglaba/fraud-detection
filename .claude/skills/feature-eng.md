# Skill: Feature Engineering

## When to Use
When building or modifying the feature engineering pipeline for LOB anomaly detection.

## Proven Feature Count
- **174 features** is the sweet spot (V2, V5, V6 all use this)
- 122 features (V1) was too few — missing window=500 and higher-order stats
- 190 features (V3) was too many — added noise without new signal

## Feature Groups

### Group 1: Raw Features (18)
Pass through directly from CSV. Include `Symbol_encoded` (LabelEncoder).

### Group 2: Spread & Return Features (8)
```python
Spread, Spread_abs, ReturnBid1_abs, ReturnAsk1_abs,
ReturnBid1_sq, ReturnAsk1_sq, Return_sum, Return_product
```

### Group 3: Derivative Features (4)
```python
DerivSpread, DerivSpread_abs, DerivBid_abs, DerivAsk_abs
```

### Group 4: Size Imbalances (6)
```python
BidAskSize_diff, BidAskSize_ratio, TradeBidAsk_diff,
CancelBidAsk_diff, TradeIndicator_diff, CancelIndicator_diff
```
Division safety: always use `/ (denominator + 1e-10)`.

### Group 5: Total Activity (4)
```python
Total_size, Total_trade, Total_cancel, Total_indicator
```

### Group 6: Temporal Features (5)
```python
TimeNorm, TimeDelta (per-symbol diff), TimeDelta_inv,
IsMarketOpen (93000-93300), IsMarketClose (155700-160000)
```
TimeDelta MUST be computed per-symbol (group by ExternalSymbol).

### Group 7: Rolling Statistics (~90 features — the core)
**Windows**: `[10, 50, 100, 500]`
**Columns**: ReturnBid1, ReturnAsk1, Spread, DerivativeReturnBid1, DerivativeReturnAsk1, BidSize1, AskSize1, TradeBidSize, TradeAskSize
**Stats**: rolling mean + rolling std for each column × each window

MUST be computed per-symbol:
```python
for sym in df['ExternalSymbol'].unique():
    mask = df['ExternalSymbol'] == sym
    idx = df.index[mask]
    series.rolling(window=w, min_periods=1)  # min_periods=1 handles start
```

### Group 8: Event Rate Features (~8)
```python
EventRate_{w} = 1.0 / (rolling_mean_of_TimeDelta + 1.0)
TimeDelta_rstd_{w} = rolling_std_of_TimeDelta
```

### Group 9: Sign Change Detection (~8)
Captures flickering (layering fraud signature):
```python
bid_change = (np.sign(ReturnBid1).diff().abs() > 0).astype(float)
BidSignChange_{w} = bid_change.rolling(w).sum()
```

### Group 10: Momentum Runs (1)
```python
BidRunLength  # consecutive same-direction returns
```

### Group 11: Higher-Order Rolling Stats (~12)
**Skewness & Kurtosis** for ReturnBid1, ReturnAsk1, Spread at windows [50, 100]:
```python
series.rolling(w, min_periods=10).skew().fillna(0)
series.rolling(w, min_periods=10).kurt().fillna(0)
```

### Group 12: Ratio Features (~12)
Current value / rolling mean — captures "how abnormal relative to recent":
```python
feat[f'{col}_ratio_{w}'] = series / (rolling_mean + 1e-10)
```
Applied to: ReturnBid1_abs, ReturnAsk1_abs, Spread_abs, TradeBidSize, TradeAskSize, Total_cancel.

### Group 13: Cumulative Return Sums (6)
Directional pressure (pump signal):
```python
feat[f'{col}_cumsum_{w}'] = series.rolling(w, min_periods=1).sum()
```
For ReturnBid1, ReturnAsk1 at windows [50, 100, 500].

### Group 14: Z-Scores (6)
```python
feat[f'{col}_zscore_{w}'] = (raw - rolling_mean) / (rolling_std + 1e-10)
```
For ReturnBid1, ReturnAsk1, Spread at windows [50, 100].

### Group 15: Interaction Features (4)
```python
Spread_x_EventRate = Spread_abs * EventRate_50
Return_x_TimeDelta = (ReturnBid1_abs + ReturnAsk1_abs) * TimeDelta_inv
Size_x_Return = Total_size * (ReturnBid1_abs + ReturnAsk1_abs)
Cancel_x_Spread = Total_cancel * Spread_abs
```

## Cleanup (ALWAYS at the end)
```python
feat.replace([np.inf, -np.inf], np.nan, inplace=True)
feat.fillna(0, inplace=True)
```

## Anti-Patterns
- Do NOT use only raw features (V4: 0.58 AUC — temporal patterns are essential)
- Do NOT add features with >0.95 correlation to existing ones (dilutes ensemble)
- Do NOT use window=500 without also having 10/50/100 (need multi-scale)
- V3 extras that didn't help: rolling max, AskRunLength, BidAskCorr, Trade_x_EventRate
