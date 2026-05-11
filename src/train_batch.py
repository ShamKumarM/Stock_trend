import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import pandas as pd
import numpy as np
from data_loader import fetch_stock_data, fetch_news_data
from preprocessing import add_technical_indicators, preprocess_data
from sentiment_analysis import load_finbert_model, analyze_sentiment
from model import build_lstm_model
import tensorflow as tf
from sklearn.metrics import mean_squared_error

def train_pipeline(ticker='AAPL', epochs=5):
    print(f"\n{'='*60}")
    print(f"Starting training pipeline for {ticker}...")
    print(f"{'='*60}\n")
    
    # 1. Load Data
    df_stock = fetch_stock_data(ticker)
    if df_stock is None or len(df_stock) < 100:
        print(f"Insufficient data for {ticker}. Skipping...")
        return None
        
    df_news = fetch_news_data(ticker)
    
    # 2. Sentiment Analysis
    try:
        nlp = load_finbert_model()
        df_news, daily_sentiment = analyze_sentiment(df_news, nlp)
        
        # Merge Sentiment with Stock Data
        df_stock['Date'] = pd.to_datetime(df_stock['Date'])
        daily_sentiment['Date'] = pd.to_datetime(daily_sentiment['Date'])
        
        df = pd.merge(df_stock, daily_sentiment, on='Date', how='left')
        df['Sentiment_Score'] = df['Sentiment_Score'].fillna(0)
    except Exception as e:
        print(f"Sentiment analysis failed/skipped ({e}). Using numeric data only.")
        df = df_stock
        df['Sentiment_Score'] = 0
        
    # 3. Preprocessing
    df = add_technical_indicators(df)
    
    features = ['Close', 'Sentiment_Score', 'SMA_20', 'SMA_50', 'RSI', 'MACD']
    
    X, y, scaler, dates = preprocess_data(df, feature_cols=features)
    
    if len(X) < 50:
        print(f"Not enough processed data for {ticker}. Skipping...")
        return None
    
    # Split Train/Test
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # 4. Build & Train Model
    try:
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = build_lstm_model(input_shape)
        
        print("Training LSTM model...")
        history = model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_test, y_test), verbose=1)
        model.save(f'models/{ticker}_model.h5')
        print(f"✓ Model saved to models/{ticker}_model.h5")
        
    except Exception as e:
        print(f"Deep Learning training failed ({e}). Falling back to Random Forest.")
        from sklearn.ensemble import RandomForestRegressor
        import joblib
        
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train_flat, y_train)
        
        mse = mean_squared_error(y_test, model.predict(X_test_flat))
        print(f"Random Forest Test MSE: {mse}")
        
        joblib.dump(model, f'models/{ticker}_model.pkl')
        print(f"✓ Fallback model saved to models/{ticker}_model.pkl")
        return None, model, scaler, df

    # 5. Evaluate
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    print(f"✓ Test MSE: {mse:.6f}")
    
    return history, model, scaler, df

if __name__ == "__main__":
    # Indian Stock Tickers (NSE - National Stock Exchange)
    indian_tickers = [
        '^NSEBANK',     # BankNifty50 - Banking Sector Index
        'RELIANCE.NS',  # Reliance Industries
        'TCS.NS',       # Tata Consultancy Services
        'INFY.NS',      # Infosys
        'HDFCBANK.NS',  # HDFC Bank
        'ICICIBANK.NS', # ICICI Bank
        'SBIN.NS',      # State Bank of India
        'BHARTIARTL.NS',# Bharti Airtel
        'ITC.NS',       # ITC Limited
        'WIPRO.NS',     # Wipro
        'LT.NS'         # Larsen & Toubro
    ]
    
    # US Tickers (for comparison)
    us_tickers = ['AAPL', 'GOOGL', 'MSFT', 'TSLA']
    
    # Combine all tickers
    all_tickers = indian_tickers + us_tickers
    
    print("\n" + "="*60)
    print("BATCH TRAINING FOR INDIAN AND US STOCKS")
    print("="*60)
    print(f"Total tickers to train: {len(all_tickers)}")
    print(f"Indian stocks: {len(indian_tickers)}")
    print(f"US stocks: {len(us_tickers)}")
    print("="*60 + "\n")
    
    successful = []
    failed = []
    
    for ticker in all_tickers:
        try:
            result = train_pipeline(ticker, epochs=5)
            if result is not None:
                successful.append(ticker)
            else:
                failed.append(ticker)
        except Exception as e:
            print(f"✗ Failed to train {ticker}: {e}")
            failed.append(ticker)
    
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"✓ Successfully trained: {len(successful)} models")
    print(f"  {', '.join(successful)}")
    print(f"\n✗ Failed: {len(failed)} models")
    if failed:
        print(f"  {', '.join(failed)}")
    print("="*60 + "\n")
