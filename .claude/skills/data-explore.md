# Skill: Data Exploration

## When to Use
When doing initial EDA, investigating data quality issues, or understanding a new dataset split.

## EDA Workflow

### Step 1: Basic Shape & Structure
```python
for name, df in [("TRAIN", train), ("VAL", val), ("TEST", test)]:
    print(f"{name}: shape={df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Dtypes:\n{df.dtypes}")
    print(f"  Missing:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"  Unique symbols: {df['ExternalSymbol'].nunique()}")
```

### Step 2: Target/Label Check
```python
# Train/Val should be all normal
print(f"Train TARGET unique: {train['TARGET'].unique()}")  # Should be [0.0]
print(f"Val TARGET unique: {val['TARGET'].unique()}")       # Should be [0.0]
# Test has no TARGET column — that's what we predict

# Check ID column naming (test uses 'index', train/val use 'ID')
print(f"Test ID column: {'index' in test.columns}")
```

### Step 3: Feature Distributions
```python
# Compare train vs test distributions — anomalies show as distributional shifts
numeric_cols = train.select_dtypes(include=[np.number]).columns
for col in key_numeric_cols:
    print(f"\n{col}:")
    print(f"  Train: [{train[col].min():.4f}, {train[col].max():.4f}], mean={train[col].mean():.4f}")
    print(f"  Test:  [{test[col].min():.4f}, {test[col].max():.4f}], mean={test[col].mean():.4f}")
```

Key finding from this dataset:
- Test ReturnBid1 range: [-300, 300] vs Train: [-25, 25]
- Test TradeBidSize max: 158 vs Train: 58
- These extremes ARE the fraud signal

### Step 4: Per-Symbol Analysis
```python
for sym in symbols:
    tr = train[train['ExternalSymbol'] == sym]
    te = test[test['ExternalSymbol'] == sym]
    print(f"{sym}: train={len(tr)}, test={len(te)}")
```
Stocks in this dataset: AAPL (~190K train), AMZN (~213K), GOOG (~216K), INTC (~226K), MSFT (~225K).

### Step 5: Temporal Structure
```python
# Check if rows are sorted by time per symbol
# Check for time gaps
# Count trading days
print(f"Date samples: {train['Date'].unique()[:5]}")
print(f"Time range: {train['Time'].min()} to {train['Time'].max()}")
```

### Step 6: Missing Values
```python
# Test has minor NaNs (2-45 rows) — fill with train medians
for col in numeric_cols:
    if test[col].isnull().any():
        n_missing = test[col].isnull().sum()
        print(f"  {col}: {n_missing} NaN in test")
```

## Data Quality Report Template
```
DATASET: {name}
Shape: {rows} x {cols}
Missing: {list of cols with NaN and counts}
Symbols: {list} ({count})
Time range: {start} to {end}
Key stats:
  ReturnBid1: [{min}, {max}], mean={mean}
  ReturnAsk1: [{min}, {max}], mean={mean}
  TradeBidSize: [{min}, {max}], mean={mean}
Known issues:
  - ClusterNo is entirely NaN in train/val (drop it)
  - Test uses 'index' as ID column (not 'ID')
  - Date format differs: train='20120621.0-100', test='20120621-0'
```

## Visualization Checklist
1. Feature histograms (train vs test overlay)
2. Correlation heatmap of numeric features
3. Per-symbol feature distribution comparison
4. Time series of key features (check for regime changes)
