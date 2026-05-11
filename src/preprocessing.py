import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def calculate_rsi(data, window=14):
    """Calculate Relative Strength Index."""
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(data, short_window=12, long_window=26, signal_window=9):
    """Calculate MACD, Signal Line, and Histogram."""
    short_ema = data['Close'].ewm(span=short_window, adjust=False).mean()
    long_ema = data['Close'].ewm(span=long_window, adjust=False).mean()
    
    macd = short_ema - long_ema
    signal = macd.ewm(span=signal_window, adjust=False).mean()
    
    return macd, signal

def add_technical_indicators(df):
    """
    Add technical indicators to the dataframe.
    """
    df = df.copy()
    # SMA
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # RSI
    df['RSI'] = calculate_rsi(df)
    
    # MACD
    df['MACD'], df['MACD_Signal'] = calculate_macd(df)
    
    return df

def preprocess_data(df, look_back=60, target_col='Close', feature_cols=None):
    """
    Normalize data and create sequences for LSTM/GRU.
    """
    if feature_cols is None:
        feature_cols = ['Close', 'SMA_20', 'SMA_50', 'RSI', 'MACD', 'MACD_Signal']
        
    # Drop NaNs created by indicators
    df = df.dropna().reset_index(drop=True)
    
    # Feature selection
    data = df[feature_cols].values
    
    # Scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    
    # Create sequences
    # Predicting 'target_col' which is usually the first column if feature_cols[0] == 'Close'
    target_idx = feature_cols.index(target_col)
    
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i])
        y.append(scaled_data[i, target_idx])
        
    return np.array(X), np.array(y), scaler, df['Date'].iloc[look_back:].values

if __name__ == "__main__":
    # Test
    # Create dummy data
    dates = pd.date_range(start='2023-01-01', periods=100)
    data = {
        'Date': dates,
        'Close': np.random.rand(100) * 100 + 100, # Random prices
    }
    df = pd.DataFrame(data)
    
    df_tech = add_technical_indicators(df)
    print("Technical Indicators added:")
    print(df_tech.tail())
    
    X, y, scaler, dates = preprocess_data(df_tech, look_back=10)
    print(f"X shape: {X.shape}, y shape: {y.shape}")
