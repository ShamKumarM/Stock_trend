# AI-Based Multimodal Stock Trend & Price Detection System

## Overview
This project predicts stock trends using a multimodal approach combining:
- **Numerical Data**: Historical OHLCV data (via `yfinance`).
- **Textual Data**: Financial news sentiment (via `FinBERT`).
- **Deep Learning**: LSTM/GRU models for time-series forecasting.

## Features
- **User Authentication**: Secure login/signup system with password hashing.
- **Real-time Dashboard**: Interactive Streamlit app.
- **Sentiment Analysis**: Analyzes latest news headlines for sentiment (Positive/Negative/Neutral).
- **Price Prediction**: Forecasts next-day closing price.
- **Technical Indicators**: Visualizes SMA, RSI, MACD.

## Setup
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run Training**:
   ```bash
   python src/train.py
   ```
   *Note: This trains the LSTM model on AAPL by default.*

3. **Launch Dashboard**:
   ```bash
   streamlit run src/app.py
   ```
4. **First Time Use**:
   - Create an account using the "Sign Up" tab
   - Login with your credentials
   - Start analyzing stocks!

## Project Structure
- `src/auth.py`: User authentication and session management.
- `src/data_loader.py`: Data fetching (Stock + News).
- `src/preprocessing.py`: Feature engineering.
- `src/sentiment_analysis.py`: NLP model integration.
- `src/model.py`: LSTM/GRU architecture.
- `src/train.py`: Training pipeline.
- `src/app.py`: Web application.
- `data/users.json`: User credentials (auto-created).

## Troubleshooting
- If you encounter `WinError 1114` (DLL failed) for PyTorch: The app will gracefully disable sentiment analysis and run in "Numerical Only" mode.
- If Deep Learning training fails, the system attempts to fall back to a Random Forest model.

## Supported Stock Tickers
### Indian Stocks (NSE)
Use `.NS` suffix for NSE stocks:
- `RELIANCE.NS` - Reliance Industries
- `TCS.NS` - Tata Consultancy Services
- `INFY.NS` - Infosys
- `HDFCBANK.NS` - HDFC Bank
- `ICICIBANK.NS` - ICICI Bank
- `SBIN.NS` - State Bank of India
- `BHARTIARTL.NS` - Bharti Airtel
- `ITC.NS` - ITC Limited
- `WIPRO.NS` - Wipro
- `LT.NS` - Larsen & Toubro

### US Stocks
- `AAPL` - Apple
- `GOOGL` - Google
- `MSFT` - Microsoft
- `TSLA` - Tesla

**Note**: Pre-trained models are available for all tickers listed above. You can analyze any other stock by entering its ticker - the app will offer to train a model if needed.
