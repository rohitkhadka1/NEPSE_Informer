import pandas as pd
import numpy as np
import os
import ta  # Technical Analysis library


def prepare_nepse_data(input_file='data/nepse_data.csv', 
                       output_file='data/nepse_processed.csv',
                       symbol='all'):
    """
    Prepare NEPSE data for Informer model training.
    
    Args:
        input_file: Path to raw NEPSE CSV file
        output_file: Path to save processed data
        symbol: Specific stock symbol to filter (None = use all data aggregated) if 'all' then use all data aggregated
    """
    print(f"Loading data from {input_file}...")
    df_raw = pd.read_csv(input_file)
    
    # Drop the unnamed index column if it exists
    if 'Unnamed: 0' in df_raw.columns or df_raw.columns[0].startswith('Unnamed'):
        df_raw = df_raw.drop(df_raw.columns[0], axis=1)
    
    print(f"Original data shape: {df_raw.shape}")
    print(f"Columns: {df_raw.columns.tolist()}")
    print(f"Unique symbols: {df_raw['Symbol'].nunique()}")
    
    # Filter by symbol if specified
    if symbol != 'all':
        print(f"Filtering for symbol: {symbol}")
        df_raw = df_raw[df_raw['Symbol'] == symbol].copy()
        if len(df_raw) == 0:
            raise ValueError(f"No data found for symbol: {symbol}")
    else:
        # Use all the data aggregated
        df = df_raw.copy()
        df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Turn Over', 'Percent Change']]

    # Convert Date to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Handle missing values in Volume and Turn Over
    # Replace '-' with NaN, then forward fill
    df['Volume'] = df['Volume'].replace('-', np.nan)
    df['Turn Over'] = df['Turn Over'].replace('-', np.nan)
    
    # Convert to numeric
    df['Volume'] = pd.to_numeric(df['Volume'].astype(str).str.replace(',', ''), errors='coerce')
    df['Turn Over'] = pd.to_numeric(df['Turn Over'].astype(str).str.replace(',', ''), errors='coerce')
    
    # Forward fill missing values
    df['Volume'] = df['Volume'].ffill().fillna(0)
    df['Turn Over'] = df['Turn Over'].ffill().fillna(0)
    
    
    # Clean Percent Change column (remove '%' sign)
    df['Percent Change'] = df['Percent Change'].str.replace('%', '').str.strip()
    df['Percent Change'] = pd.to_numeric(df['Percent Change'], errors='coerce').fillna(0)
    
    # Remove any remaining NaN values before calculating indicators
    df = df.dropna().reset_index(drop=True)

    # --- Feature Engineering: Technical Indicators ---
    print("Calculating technical indicators...")
    
    # 1. Moving Averages
    df['SMA_10'] = ta.trend.sma_indicator(df['Close'], window=10)
    df['SMA_30'] = ta.trend.sma_indicator(df['Close'], window=30)
    df['EMA_10'] = ta.trend.ema_indicator(df['Close'], window=10)
    
    # 2. Momentum Indicators
    df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
    df['MACD'] = ta.trend.macd_diff(df['Close'])
    
    # 3. Volatility Indicators
    # Bollinger Bands
    indicator_bb = ta.volatility.BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BB_High'] = indicator_bb.bollinger_hband()
    df['BB_Low'] = indicator_bb.bollinger_lband()
    
    # Average True Range (ATR)
    df['ATR'] = ta.volatility.average_true_range(high=df['High'], low=df['Low'], close=df['Close'])

    # 4. Volume Indicators
    # On-Balance Volume (OBV)
    df['OBV'] = ta.volume.on_balance_volume(close=df['Close'], volume=df['Volume'])

    # Drop NaNs created by indicators (e.g., first 30 rows for SMA_30)
    df = df.dropna().reset_index(drop=True)

    # Select and rename columns for the model
    # Format: date, feature1, feature2, ..., target
    # We want target (Close) to be the last column for convenience
    df_processed = pd.DataFrame({
        'date': df['Date'],
        'open': df['Open'],
        'high': df['High'],
        'low': df['Low'],
        'volume': df['Volume'],
        'sma10': df['SMA_10'],
        'sma30': df['SMA_30'],
        'ema10': df['EMA_10'],
        'rsi': df['RSI'],
        'macd': df['MACD'],
        'bb_high': df['BB_High'],
        'bb_low': df['BB_Low'],
        'atr': df['ATR'],
        'obv': df['OBV'],
        'close': df['Close']  # Target variable (last column)
    })
    
    # Remove any remaining NaN values
    df_processed = df_processed.dropna()
    
    print(f"\nProcessed data shape: {df_processed.shape}")
    print(f"Date range: {df_processed['date'].min()} to {df_processed['date'].max()}")
    print(f"\nFirst few rows:")
    print(df_processed.head())
    print(f"\nLast few rows:")
    print(df_processed.tail())
    print(f"\nData statistics:")
    print(df_processed.describe())
    
    # Save processed data
    df_processed.to_csv(output_file, index=False)
    print(f"\nProcessed data saved to {output_file}")
    
    return df_processed

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare NEPSE data for Informer')
    parser.add_argument('--symbol', type=str, default='all', 
                        help='Stock symbol to filter (default: all)')
    parser.add_argument('--input', type=str, default='data/nepse_data.csv',
                        help='Input CSV file path')
    parser.add_argument('--output', type=str, default='data/nepse_processed.csv',
                        help='Output CSV file path')
    
    args = parser.parse_args()
    
    prepare_nepse_data(
        input_file=args.input,
        output_file=args.output,
        symbol=args.symbol
    )
