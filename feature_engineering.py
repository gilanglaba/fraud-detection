"""
Feature Engineering Module for LOB Anomaly Detection
Reusable pipeline for train/val/test feature generation.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


def engineer_features(df):
    """
    Engineer features for LOB anomaly detection.

    Args:
        df: DataFrame with columns: Time, MilliSeconds, TimeInMilliSecs,
            ExternalSymbol, ReturnBid1, ReturnAsk1, DerivativeReturnBid1,
            DerivativeReturnAsk1, BidSize1, AskSize1, TradeBidSize, TradeAskSize,
            CancelledBidSize, CancelledAskSize, TradeBidIndicator, TradeAskIndicator,
            CancelledBidIndicator, CancelledAskIndicator, Symbol_encoded

    Returns:
        DataFrame with engineered features
    """
    feat = pd.DataFrame(index=df.index)

    # Raw features
    raw_cols = ['Time', 'MilliSeconds', 'TimeInMilliSecs',
                'ReturnBid1', 'ReturnAsk1', 'DerivativeReturnBid1', 'DerivativeReturnAsk1',
                'BidSize1', 'AskSize1', 'TradeBidSize', 'TradeAskSize',
                'CancelledBidSize', 'CancelledAskSize',
                'TradeBidIndicator', 'TradeAskIndicator',
                'CancelledBidIndicator', 'CancelledAskIndicator',
                'Symbol_encoded']
    for col in raw_cols:
        if col in df.columns:
            feat[col] = df[col].values

    # Spread features
    feat['Spread'] = df['ReturnAsk1'].values - df['ReturnBid1'].values
    feat['Spread_abs'] = np.abs(feat['Spread'].values)
    feat['ReturnBid1_abs'] = np.abs(df['ReturnBid1'].values)
    feat['ReturnAsk1_abs'] = np.abs(df['ReturnAsk1'].values)
    feat['ReturnBid1_sq'] = df['ReturnBid1'].values ** 2
    feat['ReturnAsk1_sq'] = df['ReturnAsk1'].values ** 2
    feat['Return_sum'] = df['ReturnBid1'].values + df['ReturnAsk1'].values
    feat['Return_product'] = df['ReturnBid1'].values * df['ReturnAsk1'].values

    # Derivative features
    feat['DerivSpread'] = df['DerivativeReturnAsk1'].values - df['DerivativeReturnBid1'].values
    feat['DerivSpread_abs'] = np.abs(feat['DerivSpread'].values)
    feat['DerivBid_abs'] = np.abs(df['DerivativeReturnBid1'].values)
    feat['DerivAsk_abs'] = np.abs(df['DerivativeReturnAsk1'].values)

    # Size imbalances
    feat['BidAskSize_diff'] = df['BidSize1'].values - df['AskSize1'].values
    feat['BidAskSize_ratio'] = df['BidSize1'].values / (df['AskSize1'].values + 1e-10)
    feat['TradeBidAsk_diff'] = df['TradeBidSize'].values - df['TradeAskSize'].values
    feat['CancelBidAsk_diff'] = df['CancelledBidSize'].values - df['CancelledAskSize'].values
    feat['TradeIndicator_diff'] = df['TradeBidIndicator'].values - df['TradeAskIndicator'].values
    feat['CancelIndicator_diff'] = df['CancelledBidIndicator'].values - df['CancelledAskIndicator'].values

    # Totals
    feat['Total_size'] = df['BidSize1'].values + df['AskSize1'].values
    feat['Total_trade'] = df['TradeBidSize'].values + df['TradeAskSize'].values
    feat['Total_cancel'] = df['CancelledBidSize'].values + df['CancelledAskSize'].values
    feat['Total_indicator'] = (df['TradeBidIndicator'].values + df['TradeAskIndicator'].values +
                               df['CancelledBidIndicator'].values + df['CancelledAskIndicator'].values)

    # Temporal features
    feat['TimeNorm'] = df['TimeInMilliSecs'].values / df['TimeInMilliSecs'].max()
    feat['TimeDelta'] = 0.0
    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym
        idx = df.index[mask]
        feat.loc[idx, 'TimeDelta'] = df.loc[mask, 'TimeInMilliSecs'].diff().fillna(0).values
    feat['TimeDelta_inv'] = 1.0 / (feat['TimeDelta'].values + 1.0)

    time_vals = df['Time'].values
    feat['IsMarketOpen'] = ((time_vals >= 93000) & (time_vals <= 93300)).astype(float)
    feat['IsMarketClose'] = ((time_vals >= 155700) & (time_vals <= 160000)).astype(float)

    # Rolling features per symbol
    windows = [10, 50, 100]
    roll_cols = ['ReturnBid1', 'ReturnAsk1', 'Spread', 'DerivativeReturnBid1', 'DerivativeReturnAsk1',
                 'BidSize1', 'AskSize1', 'TradeBidSize', 'TradeAskSize']

    for sym in df['ExternalSymbol'].unique():
        mask = df['ExternalSymbol'] == sym
        idx = df.index[mask]

        for col in roll_cols:
            series = feat.loc[idx, col] if col == 'Spread' else df.loc[idx, col]
            for w in windows:
                rolling = series.rolling(window=w, min_periods=1)
                feat.loc[idx, f'{col}_rmean_{w}'] = rolling.mean().values
                feat.loc[idx, f'{col}_rstd_{w}'] = rolling.std().fillna(0).values

        td_series = feat.loc[idx, 'TimeDelta']
        for w in windows:
            rolling_td = td_series.rolling(window=w, min_periods=1)
            feat.loc[idx, f'EventRate_{w}'] = 1.0 / (rolling_td.mean().values + 1.0)
            feat.loc[idx, f'TimeDelta_rstd_{w}'] = rolling_td.std().fillna(0).values

        bid_sign = np.sign(df.loc[idx, 'ReturnBid1'])
        ask_sign = np.sign(df.loc[idx, 'ReturnAsk1'])
        bid_change = (bid_sign.diff().abs() > 0).astype(float)
        ask_change = (ask_sign.diff().abs() > 0).astype(float)
        for w in windows:
            feat.loc[idx, f'BidSignChange_{w}'] = bid_change.rolling(w, min_periods=1).sum().values
            feat.loc[idx, f'AskSignChange_{w}'] = ask_change.rolling(w, min_periods=1).sum().values

        bid_dir = np.sign(df.loc[idx, 'ReturnBid1'].values)
        run_length = np.zeros(len(bid_dir))
        for i in range(1, len(bid_dir)):
            if bid_dir[i] == bid_dir[i-1] and bid_dir[i] != 0:
                run_length[i] = run_length[i-1] + 1
        feat.loc[idx, 'BidRunLength'] = run_length

    # Z-scores
    for col in ['ReturnBid1', 'ReturnAsk1', 'Spread']:
        raw = feat[col] if col == 'Spread' else df[col]
        for w in [50, 100]:
            feat[f'{col}_zscore_{w}'] = (raw.values - feat[f'{col}_rmean_{w}'].values) / (feat[f'{col}_rstd_{w}'].values + 1e-10)

    # Interaction features
    feat['Spread_x_EventRate'] = feat['Spread_abs'].values * feat.get('EventRate_50', pd.Series(0)).values
    feat['Return_x_TimeDelta'] = (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values) * feat['TimeDelta_inv'].values
    feat['Size_x_Return'] = feat['Total_size'].values * (feat['ReturnBid1_abs'].values + feat['ReturnAsk1_abs'].values)
    feat['Cancel_x_Spread'] = feat['Total_cancel'].values * feat['Spread_abs'].values

    feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    feat.fillna(0, inplace=True)
    return feat


def prepare_data(train_path, val_path, test_path):
    """Load data and prepare features."""
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)

    # Encode symbols
    le = LabelEncoder()
    all_symbols = pd.concat([train['ExternalSymbol'], val['ExternalSymbol'], test['ExternalSymbol']]).unique()
    le.fit(all_symbols)
    for df in [train, val, test]:
        df['Symbol_encoded'] = le.transform(df['ExternalSymbol'])

    # Fill test NaNs with train medians
    numeric_cols = train.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if test[col].isnull().any():
            test[col].fillna(train[col].median(), inplace=True)

    # Engineer features
    train_feat = engineer_features(train)
    val_feat = engineer_features(val)
    test_feat = engineer_features(test)

    # Align columns
    common = sorted(set(train_feat.columns) & set(val_feat.columns) & set(test_feat.columns))
    train_feat = train_feat[common]
    val_feat = val_feat[common]
    test_feat = test_feat[common]

    # Scale
    scaler = StandardScaler()
    train_scaled = np.clip(scaler.fit_transform(train_feat.values.astype(np.float32)), -10, 10)
    val_scaled = np.clip(scaler.transform(val_feat.values.astype(np.float32)), -10, 10)
    test_scaled = np.clip(scaler.transform(test_feat.values.astype(np.float32)), -10, 10)

    return train_scaled, val_scaled, test_scaled, common, scaler, test


if __name__ == '__main__':
    train_s, val_s, test_s, cols, scaler, test_df = prepare_data(
        'train_data.csv', 'val_data.csv', 'test_data.csv'
    )
    print(f"Train: {train_s.shape}, Val: {val_s.shape}, Test: {test_s.shape}")
    print(f"Features: {len(cols)}")
