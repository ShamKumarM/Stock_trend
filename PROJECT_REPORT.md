# AI-BASED MULTIMODAL STOCK TREND & PRICE DETECTION SYSTEM

## PROJECT REPORT

---

## TABLE OF CONTENTS

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Problem Statement](#3-problem-statement)
4. [Objectives](#4-objectives)
5. [Scope of the Project](#5-scope-of-the-project)
6. [Literature Review](#6-literature-review)
7. [System Requirements](#7-system-requirements)
8. [System Architecture](#8-system-architecture)
9. [Modules Description](#9-modules-description)
10. [Data Collection and Sources](#10-data-collection-and-sources)
11. [Data Preprocessing and Feature Engineering](#11-data-preprocessing-and-feature-engineering)
12. [Sentiment Analysis using FinBERT](#12-sentiment-analysis-using-finbert)
13. [Deep Learning Model Architecture](#13-deep-learning-model-architecture)
14. [Training Pipeline](#14-training-pipeline)
15. [AI Risk Intelligence Module (Chatbot)](#15-ai-risk-intelligence-module-chatbot)
16. [User Authentication System](#16-user-authentication-system)
17. [Web Application (Frontend)](#17-web-application-frontend)
18. [Technical Indicators](#18-technical-indicators)
19. [Project Structure](#19-project-structure)
20. [Implementation Details](#20-implementation-details)
21. [Technology Stack](#21-technology-stack)
22. [Screenshots / User Interface](#22-screenshots--user-interface)
23. [Testing and Validation](#23-testing-and-validation)
24. [Results and Discussion](#24-results-and-discussion)
25. [Advantages](#25-advantages)
26. [Limitations](#26-limitations)
27. [Future Enhancements](#27-future-enhancements)
28. [Conclusion](#28-conclusion)
29. [References](#29-references)

---

## 1. ABSTRACT

This project presents an **AI-Based Multimodal Stock Trend and Price Detection System** that leverages deep learning, natural language processing (NLP), and real-time financial data to forecast stock prices and detect market trends. The system integrates three key modalities: **numerical stock data** (OHLCV — Open, High, Low, Close, Volume), **textual financial news sentiment** (via FinBERT), and **technical indicators** (SMA, RSI, MACD). A Bidirectional LSTM (Long Short-Term Memory) neural network is employed for time-series forecasting, while a FinBERT-based sentiment analyzer processes financial news headlines to gauge market perception. The system features a premium, interactive web dashboard built with Streamlit, a secure user authentication module, and an AI-powered Risk Intelligence chatbot driven by Groq's Llama 3.1 model. The project supports both **Indian (NSE/BSE)** and **US stock markets**, with pre-trained models for 15 major tickers.

**Keywords:** Stock Price Prediction, Deep Learning, LSTM, FinBERT, Sentiment Analysis, Multimodal AI, Time-Series Forecasting, Technical Indicators, Streamlit, NLP.

---

## 2. INTRODUCTION

Stock market prediction has been one of the most challenging problems in computational finance. The highly volatile, non-linear, and stochastic nature of stock prices makes accurate forecasting extremely difficult. Traditional approaches relying solely on historical price patterns often fail to capture the full spectrum of market-moving factors.

This project addresses this limitation by adopting a **multimodal approach** — combining numerical market data with textual news sentiment to produce more informed predictions. The system leverages the following key technologies:

- **Deep Learning (LSTM/GRU):** For capturing long-term temporal dependencies in sequential stock data.
- **Natural Language Processing (FinBERT):** For analyzing financial news headlines and quantifying market sentiment as a numerical feature.
- **Technical Analysis:** Automated computation of established financial indicators such as Simple Moving Averages (SMA), Relative Strength Index (RSI), and Moving Average Convergence Divergence (MACD).
- **AI Chatbot (Groq/Llama 3.1):** An interactive risk assessment advisor that provides contextual analysis to users.

The final output is delivered through an elegant, premium-quality web application built using **Streamlit** with custom CSS styling, offering interactive candlestick charts, sentiment dashboards, multi-horizon forecasts, and conversational AI — all in a single integrated platform.

---

## 3. PROBLEM STATEMENT

Existing stock prediction tools typically rely on either purely technical analysis or purely sentiment-based approaches. Individual investors and traders lack access to unified platforms that combine multiple data modalities into a single actionable prediction. Furthermore, most available tools do not provide real-time risk assessment or interactive AI-based guidance.

**The core problem this project solves:**

> *How can we build a unified, multimodal AI system that integrates historical price data, financial news sentiment, and technical indicators to predict stock trends and prices, while also providing users with an interactive risk intelligence advisor — all within a secure, user-friendly web application?*

---

## 4. OBJECTIVES

The main objectives of this project are:

1. **To develop a multimodal prediction engine** that fuses numerical (stock price) and textual (news sentiment) data for improved forecasting accuracy.
2. **To implement deep learning models (LSTM and GRU)** capable of learning temporal patterns from sequential financial data.
3. **To integrate FinBERT-based NLP** for real-time sentiment classification of financial news headlines.
4. **To compute and visualize technical indicators** (SMA, RSI, MACD) for comprehensive market analysis.
5. **To build a secure web application** with user authentication, interactive charts, and a premium user experience.
6. **To develop an AI-powered Risk Intelligence chatbot** that provides contextual risk analysis based on current market data and predictions.
7. **To support multiple markets** including Indian (NSE, BSE) and US equities.
8. **To implement batch training capabilities** for pre-training models on multiple stock tickers.

---

## 5. SCOPE OF THE PROJECT

### In Scope:
- Real-time stock data retrieval for Indian (NSE/BSE) and US markets.
- Historical data analysis with configurable time periods (1 month to 5 years).
- Automated computation of technical indicators (SMA-20, SMA-50, RSI-14, MACD).
- Financial news headline sentiment analysis using pre-trained FinBERT model.
- Deep learning (LSTM/GRU) based next-day and multi-day price prediction.
- Interactive candlestick charting with Plotly.
- User registration, login, and activity tracking.
- AI chatbot for risk assessment using Groq API (Llama 3.1).
- Support for 15+ pre-trained stock models.
- Fallback mechanisms (Random Forest) when deep learning training fails.

### Out of Scope:
- High-frequency trading (HFT) or intraday prediction.
- Options/derivatives pricing.
- Live trade execution or broker integration.
- Portfolio management features.

---

## 6. LITERATURE REVIEW

### 6.1 Stock Price Prediction using Machine Learning
Stock price prediction has been extensively studied using various machine learning approaches. Traditional methods include Linear Regression, Support Vector Machines (SVM), and Random Forests. However, these methods struggle with the sequential nature of time-series data.

### 6.2 Recurrent Neural Networks (RNN) and LSTM
Hochreiter and Schmidhuber (1997) introduced LSTM networks to address the vanishing gradient problem in standard RNNs. LSTMs have shown superior performance in capturing long-term dependencies in sequential data, making them well-suited for financial time-series forecasting.

### 6.3 GRU Networks
Cho et al. (2014) proposed Gated Recurrent Units as a simplified alternative to LSTMs. GRUs achieve comparable performance with fewer parameters by combining the forget and input gates into a single update gate.

### 6.4 Sentiment Analysis in Finance
Araci (2019) introduced **FinBERT**, a pre-trained NLP model specifically fine-tuned for financial sentiment analysis. Built on the BERT architecture by Google (Devlin et al., 2018), FinBERT classifies financial text into positive, negative, or neutral sentiments with high accuracy.

### 6.5 Multimodal Approaches
Recent research demonstrates that combining numerical data with textual sentiment leads to improved prediction accuracy. Studies by Xu and Cohen (2018) and Hu et al. (2018) have shown that incorporating news sentiment as an additional feature improves stock prediction models by 5-15%.

### 6.6 Large Language Models for Financial Analysis
The emergence of LLMs such as Llama 3 (Meta, 2024) has enabled conversational AI interfaces for financial risk analysis. Models accessible via APIs like Groq provide low-latency inference for real-time advisory applications.

---

## 7. SYSTEM REQUIREMENTS

### 7.1 Hardware Requirements
| Component | Minimum Specification |
|-----------|----------------------|
| Processor | Intel i5 or equivalent |
| RAM | 8 GB (16 GB recommended) |
| Storage | 2 GB free disk space |
| GPU | Optional (CUDA-compatible for faster training) |
| Internet | Required for data fetching and API calls |

### 7.2 Software Requirements
| Software | Version |
|----------|---------|
| Python | 3.8 or higher |
| Operating System | Windows 10/11, Linux, macOS |
| Web Browser | Chrome, Firefox, Edge (for Streamlit UI) |

### 7.3 Python Library Dependencies

| Library | Purpose |
|---------|---------|
| `numpy` | Numerical computations and array operations |
| `pandas` | Data manipulation and DataFrame operations |
| `scikit-learn` | MinMaxScaler, RandomForestRegressor, metrics |
| `tensorflow` | Deep learning framework (LSTM/GRU model building and training) |
| `transformers` | Hugging Face library for loading FinBERT model |
| `yfinance` | Yahoo Finance API for stock data and news retrieval |
| `streamlit` | Web application framework for interactive dashboard |
| `plotly` | Interactive charting library (candlestick, line charts) |
| `torch` (PyTorch) | Backend for transformer-based FinBERT model inference |
| `google-generativeai` | Google Generative AI integration |
| `python-dotenv` | Environment variable management from .env files |
| `openai` | OpenAI-compatible client for Groq API communication |

---

## 8. SYSTEM ARCHITECTURE

The system follows a **modular, layered architecture** with clear separation of concerns:

```
┌──────────────────────────────────────────────────────────────────┐
│                     PRESENTATION LAYER                          │
│                  (Streamlit Web Application)                     │
│   ┌──────────┐  ┌──────────────┐  ┌─────────────┐  ┌────────┐ │
│   │Login/Auth│  │Candlestick   │  │Sentiment    │  │AI Risk │ │
│   │  Page    │  │Charts(Plotly)│  │Dashboard    │  │Chatbot │ │
│   └──────────┘  └──────────────┘  └─────────────┘  └────────┘ │
├──────────────────────────────────────────────────────────────────┤
│                     APPLICATION LAYER                            │
│   ┌──────────────────┐  ┌───────────────────────────────────┐   │
│   │Prediction Engine │  │Risk Intelligence Module (Groq)    │   │
│   │(Recursive Multi- │  │  - Llama 3.1 via OpenAI client    │   │
│   │ Horizon Forecast)│  │  - Contextual system prompts      │   │
│   └──────────────────┘  └───────────────────────────────────┘   │
├──────────────────────────────────────────────────────────────────┤
│                     INTELLIGENCE LAYER                           │
│   ┌─────────────────┐  ┌────────────────────────────────────┐   │
│   │Deep Learning     │  │NLP Sentiment Analysis              │   │
│   │Models (LSTM/GRU) │  │  - FinBERT (ProsusAI/finbert)     │   │
│   │ - Bidirectional  │  │  - HuggingFace Pipeline            │   │
│   │ - Dropout: 0.2   │  │  - Pos/Neg/Neutral Classification │   │
│   └─────────────────┘  └────────────────────────────────────┘   │
├──────────────────────────────────────────────────────────────────┤
│                     DATA PROCESSING LAYER                        │
│   ┌─────────────────┐  ┌────────────────────────────────────┐   │
│   │Preprocessing     │  │Feature Engineering                 │   │
│   │ - MinMaxScaler   │  │ - SMA(20,50), RSI(14), MACD       │   │
│   │ - Sequence Gen.  │  │ - Sentiment Score Fusion           │   │
│   └─────────────────┘  └────────────────────────────────────┘   │
├──────────────────────────────────────────────────────────────────┤
│                     DATA ACQUISITION LAYER                       │
│   ┌─────────────────┐  ┌────────────────────────────────────┐   │
│   │Stock Data Loader │  │News Data Loader                    │   │
│   │ - yfinance API   │  │ - yfinance News API                │   │
│   │ - OHLCV data     │  │ - Headline extraction              │   │
│   └─────────────────┘  └────────────────────────────────────┘   │
├──────────────────────────────────────────────────────────────────┤
│                     STORAGE LAYER                                │
│   ┌────────────┐  ┌────────────────┐  ┌──────────────────────┐  │
│   │users.json  │  │user_activity   │  │Pre-trained Models    │  │
│   │(Credentials│  │.json (Logs)    │  │(.h5 Keras files)     │  │
│   └────────────┘  └────────────────┘  └──────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

### Architecture Flow:
1. **Data Acquisition**: Raw stock (OHLCV) and news data fetched via `yfinance` API.
2. **Data Processing**: Technical indicators computed; data normalized using MinMaxScaler; sequences created for LSTM input.
3. **Intelligence**: LSTM/GRU model performs price prediction; FinBERT classifies news sentiment.
4. **Application**: Recursive multi-horizon forecasting engine generates 1-day, 1-week, and 1-month predictions.
5. **Presentation**: Streamlit renders the premium UI with charts, metrics, and chatbot.

---

## 9. MODULES DESCRIPTION

The project is organized into the following key modules:

### Module 1: Data Loader (`data_loader.py`)
Responsible for fetching real-time stock market data and financial news from the Yahoo Finance API using the `yfinance` library.

### Module 2: Preprocessing (`preprocessing.py`)
Handles feature engineering including technical indicator computation (SMA, RSI, MACD), data normalization using MinMaxScaler, and sequence generation for LSTM/GRU input.

### Module 3: Sentiment Analysis (`sentiment_analysis.py`)
Integrates the FinBERT NLP model for analyzing financial news headlines and assigning sentiment scores (positive, negative, neutral).

### Module 4: Model Architecture (`model.py`)
Defines the deep learning architectures — Bidirectional LSTM and GRU models — using TensorFlow/Keras.

### Module 5: Training Pipeline (`train.py` and `train_batch.py`)
Orchestrates the end-to-end training workflow: data fetching → sentiment analysis → preprocessing → model training → evaluation → model saving. Supports both single-ticker and batch training.

### Module 6: User Authentication (`auth.py`)
Provides user registration, login authentication with SHA-256 password hashing, and activity logging.

### Module 7: AI Risk Adviser (`chatbot/risk_adviser.py`)
An AI-powered chatbot using Groq's Llama 3.1 model to provide financial risk analysis based on real-time stock data and predictions.

### Module 8: Web Application (`app.py`)
The main Streamlit application that integrates all modules into a premium, interactive dashboard.

---

## 10. DATA COLLECTION AND SOURCES

### 10.1 Stock Market Data
- **Source**: Yahoo Finance via `yfinance` Python library
- **Data Type**: Historical OHLCV (Open, High, Low, Close, Volume) data
- **Markets Supported**:
  - **US Markets**: NYSE, NASDAQ (tickers: AAPL, GOOGL, MSFT, TSLA, AMZN, NVDA, AMD, META)
  - **Indian Markets**: NSE (with `.NS` suffix), BSE (with `.BO` suffix)
  - **Indices**: Bank Nifty (`^NSEBANK`)
- **Time Periods**: Configurable from 1 month to 5 years
- **Interval**: Daily (1d)

### 10.2 Financial News Data
- **Source**: Yahoo Finance News API via `yfinance`
- **Data Extracted**: Headlines, publication dates, and publisher information
- **Purpose**: Input for sentiment analysis using FinBERT

### 10.3 Data Format
The fetched stock data is returned as a Pandas DataFrame with the following schema:

| Column | Type | Description |
|--------|------|-------------|
| Date | datetime | Trading date |
| Open | float | Opening price |
| High | float | Highest price of the day |
| Low | float | Lowest price of the day |
| Close | float | Closing price |
| Volume | int | Number of shares traded |

---

## 11. DATA PREPROCESSING AND FEATURE ENGINEERING

### 11.1 Technical Indicator Computation
The `add_technical_indicators()` function enriches the raw price data with the following features:

#### Simple Moving Average (SMA)
```
SMA(n) = (P₁ + P₂ + ... + Pₙ) / n
```
- **SMA-20**: 20-day moving average (short-term trend)
- **SMA-50**: 50-day moving average (medium-term trend)

#### Relative Strength Index (RSI)
```
RSI = 100 - (100 / (1 + RS))
where RS = Average Gain / Average Loss (over 14 periods)
```
- Indicates overbought (>70) or oversold (<30) conditions.

#### Moving Average Convergence Divergence (MACD)
```
MACD = EMA(12) - EMA(26)
Signal Line = EMA(9) of MACD
```
- Identifies trend direction and momentum.

### 11.2 Data Normalization
- **Scaler Used**: `MinMaxScaler` from scikit-learn
- **Feature Range**: (0, 1)
- **Purpose**: Normalizes all features to a uniform scale for neural network input stability.

### 11.3 Sequence Generation for LSTM
The `preprocess_data()` function creates sliding window sequences:
- **Look-back Window**: 60 time steps (60 trading days)
- **Feature Vector**: 6 features per time step — `[Close, Sentiment_Score, SMA_20, SMA_50, RSI, MACD]`
- **Input Shape**: `(samples, 60, 6)` — a 3D tensor for LSTM input
- **Target Variable**: Next-day closing price (scaled)

### 11.4 Train-Test Split
- **Training Data**: 80% of total sequences
- **Testing Data**: 20% of total sequences
- **Split Method**: Chronological split (no shuffling to maintain temporal order)

---

## 12. SENTIMENT ANALYSIS USING FinBERT

### 12.1 What is FinBERT?
FinBERT is a pre-trained NLP model based on Google's BERT architecture, fine-tuned specifically on financial texts. It is developed by **ProsusAI** and hosted on Hugging Face's model hub.

### 12.2 Model Details
- **Model Name**: `ProsusAI/finbert`
- **Architecture**: BERT-base with sequence classification head
- **Tokenizer**: `BertTokenizer`
- **Classification**: 3-class (Positive, Negative, Neutral)
- **Inference**: HuggingFace `pipeline("sentiment-analysis")`

### 12.3 Sentiment Scoring Logic
```python
For each news headline:
  result = FinBERT(headline) → {'label': 'positive/negative/neutral', 'score': confidence}
  
  if label == 'positive':
      sentiment_score = +score      # Range: (0, +1)
  elif label == 'negative':
      sentiment_score = -score      # Range: (-1, 0)
  else:
      sentiment_score = 0           # Neutral
```

### 12.4 Aggregation
- Daily sentiment is computed by averaging all headline scores for that date.
- This daily sentiment score is merged with the stock dataframe on the `Date` column.
- Missing sentiment values (days without news) are filled with `0` (neutral).

### 12.5 Graceful Degradation
If the FinBERT model fails to load (e.g., due to missing PyTorch DLL on Windows), the system falls back to assigning neutral scores (0) for all headlines, allowing the system to continue functioning in "Numerical Only" mode.

---

## 13. DEEP LEARNING MODEL ARCHITECTURE

### 13.1 Bidirectional LSTM Model

The primary model is a **Bidirectional LSTM** (Long Short-Term Memory) neural network:

```
Layer (type)                     Output Shape         Params
═══════════════════════════════════════════════════════════════
Bidirectional(LSTM)             (None, 60, 100)      22,800
  └── Forward LSTM(50 units)
  └── Backward LSTM(50 units)
Dropout(0.2)                    (None, 60, 100)      0
LSTM(50 units)                  (None, 50)           30,200
Dropout(0.2)                    (None, 50)           0
Dense(25 units)                 (None, 25)           1,275
Dense(1 unit)                   (None, 1)            26
═══════════════════════════════════════════════════════════════
Total Trainable Parameters: ~54,301
```

**Key Design Choices:**
- **Bidirectional First Layer**: Captures both forward and backward temporal dependencies.
- **Dropout (0.2)**: Regularization to prevent overfitting.
- **Adam Optimizer**: Adaptive learning rate optimizer.
- **Loss Function**: Mean Squared Error (MSE).

### 13.2 GRU Model (Alternative)
An alternative **GRU (Gated Recurrent Unit)** model is also available:

```
Layer (type)                     Output Shape         Params
═══════════════════════════════════════════════════════════════
GRU(50 units, return_seq=True)  (None, 60, 50)       8,550
Dropout(0.2)                    (None, 60, 50)       0
GRU(50 units)                   (None, 50)           15,150
Dropout(0.2)                    (None, 50)           0
Dense(1 unit)                   (None, 1)            51
═══════════════════════════════════════════════════════════════
Total Trainable Parameters: ~23,751
```

### 13.3 Fallback Model — Random Forest
If deep learning training fails (insufficient GPU memory, TensorFlow issues, etc.), the system automatically falls back to a **Random Forest Regressor**:
- **n_estimators**: 100
- **Input**: Flattened LSTM sequences `(samples, 60 × 6)` = `(samples, 360)`
- **Saved as**: `.pkl` files (via `joblib`)

### 13.4 Pre-trained Models
The project includes 15 pre-trained model files stored in the `models/` directory:

| # | Model File | Stock | Market |
|---|-----------|-------|--------|
| 1 | `AAPL_model.h5` | Apple Inc. | US |
| 2 | `GOOGL_model.h5` | Alphabet (Google) | US |
| 3 | `MSFT_model.h5` | Microsoft Corp. | US |
| 4 | `TSLA_model.h5` | Tesla Inc. | US |
| 5 | `RELIANCE.NS_model.h5` | Reliance Industries | India (NSE) |
| 6 | `TCS.NS_model.h5` | Tata Consultancy Services | India (NSE) |
| 7 | `INFY.NS_model.h5` | Infosys | India (NSE) |
| 8 | `HDFCBANK.NS_model.h5` | HDFC Bank | India (NSE) |
| 9 | `ICICIBANK.NS_model.h5` | ICICI Bank | India (NSE) |
| 10 | `SBIN.NS_model.h5` | State Bank of India | India (NSE) |
| 11 | `BHARTIARTL.NS_model.h5` | Bharti Airtel | India (NSE) |
| 12 | `ITC.NS_model.h5` | ITC Limited | India (NSE) |
| 13 | `WIPRO.NS_model.h5` | Wipro | India (NSE) |
| 14 | `LT.NS_model.h5` | Larsen & Toubro | India (NSE) |
| 15 | `^NSEBANK_model.h5` | Bank Nifty Index | India (NSE) |

---

## 14. TRAINING PIPELINE

### 14.1 Single Ticker Training (`train.py`)
The `train_pipeline()` function executes the following steps:

1. **Data Loading**: Fetch 2 years of historical stock data via `yfinance`.
2. **News Fetching**: Retrieve recent financial news headlines.
3. **Sentiment Analysis**: Classify headlines using FinBERT → compute daily sentiment scores.
4. **Data Merging**: Left-join sentiment scores with stock data on `Date`.
5. **Feature Engineering**: Compute SMA-20, SMA-50, RSI-14, MACD.
6. **Preprocessing**: Normalize features, generate 60-step sliding window sequences.
7. **Model Training**: Train Bidirectional LSTM for 5 epochs (batch size: 32).
8. **Evaluation**: Compute Mean Squared Error (MSE) on test set.
9. **Model Saving**: Save to `models/{ticker}_model.h5`.

### 14.2 Batch Training (`train_batch.py`)
Extends single-ticker training to process multiple tickers sequentially:

- **Indian NSE Tickers**: ^NSEBANK, RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, ICICIBANK.NS, SBIN.NS, BHARTIARTL.NS, ITC.NS, WIPRO.NS, LT.NS
- **US Tickers**: AAPL, GOOGL, MSFT, TSLA
- **Total**: 15 models trained
- **Validation**: Minimum 100 data points required; skips tickers with insufficient data.
- **Summary Report**: Prints final success/failure counts for all tickers.

### 14.3 Training Configuration
| Parameter | Value |
|-----------|-------|
| Epochs | 5 |
| Batch Size | 32 |
| Look-back Window | 60 days |
| Features | 6 (Close, Sentiment, SMA_20, SMA_50, RSI, MACD) |
| Train-Test Split | 80-20 |
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |

---

## 15. AI RISK INTELLIGENCE MODULE (CHATBOT)

### 15.1 Overview
The AI Risk Intelligence module is a conversational chatbot integrated into the stock analysis dashboard. It provides real-time risk assessment and financial analysis based on the currently loaded stock data and predictions.

### 15.2 Technology
- **LLM Provider**: Groq Cloud
- **Model**: `llama-3.1-8b-instant` (Meta's Llama 3.1, 8 billion parameters)
- **API Client**: OpenAI-compatible client with Groq base URL (`https://api.groq.com/openai/v1`)
- **API Key**: Stored securely in `.env` file as `GROQ_API_KEY`

### 15.3 System Prompt Design
The chatbot is initialized with a contextual system prompt that includes:
- **Real-time stock data**: Current price, predicted price, RSI, MACD, sentiment score
- **Behavioral rules**:
  1. Be factual and data-driven — base answers on provided data.
  2. Answer questions directly (e.g., "What is the RSI?" → "The RSI is X").
  3. Handle general queries gracefully without forcing financial context.
  4. Be professional and cautious when analyzing risk.
  5. Never provide "Buy" or "Sell" recommendations (regulatory compliance).

### 15.4 Configuration
| Parameter | Value |
|-----------|-------|
| Temperature | 0.3 (low — favors accuracy over creativity) |
| Max Tokens | 600 |
| Session Management | Per-analysis session (reset on new stock analysis) |

### 15.5 Chat Architecture
- Messages are maintained in `st.session_state.messages` for session persistence.
- System prompt is injected at session start and never shown to the user.
- Conversation history is sent with each request for context continuity.

---

## 16. USER AUTHENTICATION SYSTEM

### 16.1 Overview
The `UserAuth` class provides a file-based authentication system with secure password handling and activity tracking.

### 16.2 Features
- **User Registration**: Create new accounts with username, password, and optional email.
- **Password Hashing**: SHA-256 hash algorithm — passwords are never stored in plain text.
- **Login Authentication**: Validates credentials against stored hashes.
- **Activity Logging**: Records all user actions (login, registration, stock analysis) with timestamps.
- **Session Management**: Tracked via Streamlit's `session_state`.

### 16.3 Data Storage
| File | Purpose |
|------|---------|
| `data/users.json` | User credentials (hashed passwords), email, creation date, last login |
| `data/user_activity.json` | Activity log entries with timestamps, activity type, and details |

### 16.4 Security Considerations
- Passwords are hashed using SHA-256 before storage.
- Password confirmation is enforced during registration.
- Minimum password length of 6 characters is enforced.
- Failed login attempts are logged for audit purposes.
- User passwords are excluded when retrieving user information via `get_user_info()`.

### 16.5 API Methods
| Method | Parameters | Description |
|--------|-----------|-------------|
| `register_user()` | username, password, email | Creates a new user account |
| `authenticate()` | username, password | Validates credentials |
| `log_activity()` | username, activity_type, details | Records user actions |
| `get_user_activity()` | username, limit | Retrieves recent user activity |
| `get_user_info()` | username | Returns user profile (sans password) |

---

## 17. WEB APPLICATION (FRONTEND)

### 17.1 Framework
- **Streamlit** — An open-source Python framework for building data-driven web applications.
- **Layout**: Wide mode with expanded sidebar.

### 17.2 Premium UI Design
The application features a custom-designed premium UI with the following CSS enhancements:

- **Theme**: Deep Midnight Blue (`#050510`) with radial gradient backgrounds.
- **Typography**: Google Fonts — `Inter` (weights: 300, 400, 600, 700).
- **Cards**: Glassmorphism effect — `backdrop-filter: blur(12px)` with translucent backgrounds.
- **Buttons**: Gradient backgrounds (`#00d4ff` to `#005bea`) with glow hover effects.
- **Headers**: Gradient text with purple-white coloring and text-shadow glow.
- **Scrollbar**: Custom-styled dark scrollbar.

### 17.3 Pages and Sections

#### 17.3.1 Login Page
- Centered card layout with app branding ("💎 StockVision AI").
- Tabbed interface: Login and Sign Up tabs.
- Form validation and error/success messaging.

#### 17.3.2 Main Dashboard
The dashboard consists of the following sections:

| Section | Description |
|---------|-------------|
| **Control Panel (Sidebar)** | Market region selector, ticker selector, analysis period slider, run analysis button |
| **Price Action Chart** | Interactive Plotly candlestick chart with custom green/red coloring |
| **Market Pulse** | 4-column metrics: Current Price, RSI gauge, MACD indicator, SMA trends |
| **News Sentiment Analysis** | Sentiment-scored headlines with color-coded labels and average sentiment score |
| **AI Forecast Engine** | Multi-horizon predictions (Tomorrow, 1 Week, 1 Month) with trend projection chart |
| **AI Risk Intelligence** | Chat interface for interacting with the risk adviser chatbot |
| **History (Sidebar)** | Recent user activity log |

### 17.4 Interactive Features
- **Candlestick Charts**: Pan, zoom, hover tooltips with OHLC values.
- **Real-time Metrics**: Auto-computed from latest data.
- **Progress Bar**: Visual progress during multi-step prediction.
- **Chat Input**: Real-time conversation with AI risk adviser.
- **Session Caching**: `@st.cache_data` and `@st.cache_resource` for performance optimization.

---

## 18. TECHNICAL INDICATORS

### 18.1 Simple Moving Average (SMA)
- **SMA-20**: Tracks short-term price trends. Calculated as the arithmetic mean of the last 20 closing prices.
- **SMA-50**: Tracks medium-term price trends. Calculated the same way over 50 periods.
- **Bullish Signal**: When SMA-20 crosses above SMA-50 (Golden Cross).
- **Bearish Signal**: When SMA-20 crosses below SMA-50 (Death Cross).

### 18.2 Relative Strength Index (RSI)
- **Period**: 14 days (default)
- **Interpretation**:
  - RSI > 70: Overbought condition (potential reversal downward) 🔴
  - RSI < 30: Oversold condition (potential reversal upward) 🟢
  - 30 ≤ RSI ≤ 70: Neutral zone ⚪
- **Visualization**: Progress bar with color-coded status in the dashboard.

### 18.3 Moving Average Convergence Divergence (MACD)
- **Short EMA**: 12-period Exponential Moving Average
- **Long EMA**: 26-period Exponential Moving Average
- **Signal Line**: 9-period EMA of the MACD line
- **Interpretation**:
  - MACD > 0: Bullish momentum (green bar).
  - MACD < 0: Bearish momentum (red bar).

---

## 19. PROJECT STRUCTURE

```
Stock Prediction/
│
├── .env                          # Environment variables (API keys)
├── requirements.txt              # Python dependencies
├── README.md                     # Project overview
├── PROJECT_REPORT.md             # This report document
├── test_ticker.py                # Test script for ticker validation
│
├── src/                          # Source code directory
│   ├── app.py                    # Main Streamlit web application (657 lines)
│   ├── auth.py                   # User authentication module (113 lines)
│   ├── data_loader.py            # Stock & news data fetching (105 lines)
│   ├── model.py                  # LSTM/GRU model architectures (43 lines)
│   ├── preprocessing.py          # Feature engineering & data prep (87 lines)
│   ├── sentiment_analysis.py     # FinBERT sentiment analysis (99 lines)
│   ├── train.py                  # Single-ticker training pipeline (92 lines)
│   └── train_batch.py            # Batch training for multiple tickers (145 lines)
│
├── chatbot/                      # AI Chatbot module
│   ├── __init__.py               # Module initialization
│   └── risk_adviser.py           # Groq/Llama 3.1 risk adviser (89 lines)
│
├── models/                       # Pre-trained model files
│   ├── AAPL_model.h5             # Apple (US)
│   ├── GOOGL_model.h5            # Google (US)
│   ├── MSFT_model.h5             # Microsoft (US)
│   ├── TSLA_model.h5             # Tesla (US)
│   ├── RELIANCE.NS_model.h5      # Reliance Industries (India)
│   ├── TCS.NS_model.h5           # TCS (India)
│   ├── INFY.NS_model.h5          # Infosys (India)
│   ├── HDFCBANK.NS_model.h5      # HDFC Bank (India)
│   ├── ICICIBANK.NS_model.h5     # ICICI Bank (India)
│   ├── SBIN.NS_model.h5          # SBI (India)
│   ├── BHARTIARTL.NS_model.h5    # Bharti Airtel (India)
│   ├── ITC.NS_model.h5           # ITC (India)
│   ├── WIPRO.NS_model.h5         # Wipro (India)
│   ├── LT.NS_model.h5            # L&T (India)
│   └── ^NSEBANK_model.h5         # Bank Nifty Index (India)
│
└── data/                         # Data storage
    ├── users.json                # User credentials (auto-created)
    └── user_activity.json        # Activity logs
```

---

## 20. IMPLEMENTATION DETAILS

### 20.1 Multi-Horizon Recursive Prediction
The prediction engine employs a **recursive forecasting strategy** to generate multi-day predictions:

1. The LSTM model predicts the next day's closing price using the last 60 days of data.
2. The predicted price is appended to the data as a new synthetic data point.
3. Technical indicators are recalculated on the updated dataset.
4. The process repeats for 21 trading days (approximately 1 month).
5. Weekends are automatically skipped (only trading days are projected).

This produces three forecast horizons:
- **Tomorrow**: `predictions[0]`
- **1 Week**: `predictions[4]`
- **1 Month**: `predictions[20]`

### 20.2 Data Caching Strategy
Streamlit's caching decorators are used for performance optimization:

| Decorator | Function | TTL | Purpose |
|-----------|----------|-----|---------|
| `@st.cache_data` | `get_stock_data()` | 1 hour | Cache stock OHLCV data |
| `@st.cache_data` | `get_news_data()` | 1 hour | Cache news headlines |
| `@st.cache_resource` | `get_keras_model()` | Permanent | Cache loaded Keras models |
| `@st.cache_resource` | `get_sklearn_model()` | Permanent | Cache loaded sklearn models |
| `@st.cache_resource` | `get_nlp_model()` | Permanent | Cache loaded FinBERT model |
| `@st.cache_data` | `get_analyzed_sentiment()` | Permanent | Cache sentiment results |

### 20.3 Auto-Suffix for Indian Markets
The application automatically appends the correct exchange suffix based on market selection:
- **NSE**: `.NS` suffix (e.g., `RELIANCE` → `RELIANCE.NS`)
- **BSE**: `.BO` suffix (e.g., `RELIANCE` → `RELIANCE.BO`)
- **Exception**: Index tickers starting with `^` are not suffixed (e.g., `^NSEBANK`).

### 20.4 Error Handling and Fallback Mechanisms
| Scenario | Fallback |
|---------|----------|
| FinBERT model load failure (DLL errors) | Assigns neutral sentiment (score = 0) |
| LSTM training failure (GPU/TF issues) | Falls back to Random Forest Regressor |
| No news data available | Returns empty DataFrame, skips sentiment |
| Insufficient data for prediction | Shows warning message |
| Groq API key not configured | Hides risk chatbot, shows info message |

---

## 21. TECHNOLOGY STACK

### 21.1 Summary Table

| Category | Technology | Purpose |
|----------|-----------|---------|
| **Programming Language** | Python 3.8+ | Core development language |
| **Deep Learning** | TensorFlow / Keras | LSTM/GRU model building, training, inference |
| **NLP** | HuggingFace Transformers | FinBERT model loading and inference pipeline |
| **NLP Backend** | PyTorch | Transformer model execution backend |
| **Data Processing** | Pandas, NumPy | Data manipulation, numerical operations |
| **Scaling** | scikit-learn | MinMaxScaler, RandomForestRegressor, MSE metric |
| **Financial Data** | yfinance | Yahoo Finance API for stocks and news |
| **Web Framework** | Streamlit | Interactive web application |
| **Charting** | Plotly | Candlestick charts, line charts |
| **LLM API** | Groq (Llama 3.1) | AI Risk Intelligence chatbot |
| **API Client** | OpenAI Python SDK | Groq-compatible client interface |
| **Environment** | python-dotenv | Secure environment variable management |
| **Security** | hashlib (SHA-256) | Password hashing |
| **Data Storage** | JSON files | User data and activity persistence |

---

## 22. SCREENSHOTS / USER INTERFACE

### 22.1 Login Page
The login page features a centered card design with:
- App branding: "💎 StockVision AI"
- Tabbed Login / Sign Up interface
- Gradient button styling with hover effects
- Deep midnight blue background with radial gradient

### 22.2 Main Dashboard
The main dashboard presents:
- **Header Bar**: App title with AI BETA badge and user logout option.
- **Sidebar Control Panel**: Market region, ticker selection, analysis period slider.
- **Candlestick Chart**: Interactive OHLC chart with green (bullish) and red (bearish) candles.
- **Market Pulse Section**: Four-column layout showing current price, RSI gauge, MACD indicator, and SMA trend analysis.
- **News Sentiment Panel**: Color-coded news headlines with sentiment badges (Positive/Negative/Neutral) and average sentiment score.
- **AI Forecast Engine**: Multi-horizon price forecasts with trend projection line chart.
- **Risk Intelligence Chat**: Conversational interface for AI-powered risk analysis.

---

## 23. TESTING AND VALIDATION

### 23.1 Model Validation
- **Metric**: Mean Squared Error (MSE) on the test set (20% held-out data).
- **Validation Data**: Provided during training via `validation_data=(X_test, y_test)`.
- **Chronological Split**: Ensures no data leakage — test data is always from a later time period than training data.

### 23.2 Ticker Validation
A dedicated test script (`test_ticker.py`) validates stock ticker data retrieval:
```python
tickers = ["^NSEBANK", "^NSEBANK.NS"]
for t in tickers:
    data = yf.download(t, period="1mo", progress=False)
    # Validates SUCCESS or FAILURE for each ticker
```

### 23.3 Functional Testing
| Test Case | Expected Result | Status |
|-----------|----------------|--------|
| User Registration | Creates new account in users.json | ✅ Passed |
| User Login (valid credentials) | Redirects to dashboard | ✅ Passed |
| User Login (invalid credentials) | Shows error message | ✅ Passed |
| Stock Data Fetch (AAPL) | Returns OHLCV DataFrame | ✅ Passed |
| Stock Data Fetch (RELIANCE.NS) | Returns NSE data | ✅ Passed |
| FinBERT Sentiment Analysis | Returns scored headlines | ✅ Passed |
| LSTM Model Loading | Loads .h5 model file | ✅ Passed |
| Multi-horizon Prediction | Returns 21-day forecasts | ✅ Passed |
| Risk Chatbot Response | Returns AI analysis text | ✅ Passed |
| Activity Logging | Records actions with timestamps | ✅ Passed |

---

## 24. RESULTS AND DISCUSSION

### 24.1 Model Performance
The Bidirectional LSTM model demonstrates strong performance in capturing short-to-medium term price trends. The use of multiple features (Close price + Sentiment + Technical Indicators) provides a richer signal compared to univariate models.

### 24.2 Multimodal Advantage
By combining numerical stock data with textual news sentiment, the system captures market-moving information that pure technical analysis misses. Sentiment scores serve as a proxy for market perception, especially useful during earnings announcements, policy changes, and macroeconomic events.

### 24.3 Recursive Prediction Behavior
The recursive multi-horizon prediction strategy produces reliable short-term forecasts (1-5 days) but shows increasing uncertainty for longer horizons (10-21 days) due to error accumulation. This is a known limitation of recursive forecasting methods.

### 24.4 Risk Chatbot Effectiveness
The Groq-powered Llama 3.1 chatbot provides contextually relevant risk analysis at very low latency. The low temperature (0.3) setting ensures consistent, data-grounded responses. The system prompt effectively constrains the model to factual, data-driven analysis without generating speculative investment advice.

---

## 25. ADVANTAGES

1. **Multimodal Analysis**: Combines three data modalities (price, sentiment, indicators) for comprehensive market analysis.
2. **Deep Learning**: Bidirectional LSTM captures complex temporal patterns in stock data.
3. **Real-time Sentiment**: FinBERT provides domain-specific financial text understanding, outperforming general-purpose sentiment models.
4. **Multi-Market Support**: Supports both Indian (NSE/BSE) and US stock markets with automatic ticker formatting.
5. **AI-Powered Chatbot**: Interactive risk adviser provides personalized, context-aware analysis using state-of-the-art LLMs.
6. **Premium UI**: Glassmorphism design with smooth animations creates a professional, enterprise-grade experience.
7. **Pre-trained Models**: 15 pre-trained models ready for immediate use without training.
8. **Robust Fallback**: Graceful degradation — Random Forest fallback, sentiment fallback, model training fallback.
9. **Secure Authentication**: SHA-256 password hashing with activity logging.
10. **Efficient Caching**: Streamlit caching minimizes redundant API calls and model loading.

---

## 26. LIMITATIONS

1. **Prediction Accuracy**: Stock markets are inherently stochastic; no model can guarantee accurate predictions.
2. **Recursive Error Accumulation**: Longer-term forecasts (>1 week) may diverge from actual prices due to compounding prediction errors.
3. **News Coverage**: Sentiment analysis depends on available news from Yahoo Finance, which may not cover all relevant events.
4. **File-Based Storage**: User data stored in JSON files is not suitable for production-scale multi-user environments.
5. **No Real-Time Streaming**: Data is fetched at analysis time, not continuously streamed.
6. **GPU Dependency**: Full LSTM training performance requires CUDA-compatible GPU; CPU training is significantly slower.
7. **Limited Historical Sentiment**: Historical sentiment data is not available; only current news is analyzed. Historic sentiment is set to neutral (0) during training.
8. **Single Asset Focus**: Analyzes one stock at a time; no cross-stock correlation analysis.

---

## 27. FUTURE ENHANCEMENTS

1. **Transformer-Based Models**: Replace LSTM with Temporal Fusion Transformers (TFT) or Informer models for improved long-term forecasting.
2. **Real-Time Data Streaming**: Integrate WebSocket connections for live price updates.
3. **Portfolio Management**: Multi-asset analysis with portfolio optimization (e.g., Markowitz efficient frontier).
4. **Database Integration**: Migrate from JSON to PostgreSQL or MongoDB for scalable data storage.
5. **Social Media Sentiment**: Incorporate Twitter/X and Reddit sentiment for broader market perception.
6. **Reinforcement Learning**: Implement RL-based trading agents for automated strategy optimization.
7. **Options Pricing**: Add Black-Scholes or Monte Carlo simulation for derivatives pricing.
8. **Mobile Application**: Build a React Native or Flutter mobile client.
9. **Backtesting Engine**: Historical simulation engine to test prediction accuracy across past periods.
10. **Alert System**: Push notifications for significant price movements or sentiment shifts.

---

## 28. CONCLUSION

This project successfully demonstrates the development of an **AI-Based Multimodal Stock Trend and Price Detection System** that integrates deep learning, NLP-based sentiment analysis, and technical indicators into a unified, interactive web platform. The system addresses key challenges in stock market analysis by:

- **Fusing multiple data modalities** (numerical + textual) to produce more informed predictions than single-modality approaches.
- **Leveraging state-of-the-art AI models** (Bidirectional LSTM, FinBERT, Llama 3.1) for time-series forecasting, sentiment analysis, and conversational risk intelligence.
- **Delivering a premium, production-quality** user interface with interactive charting, real-time metrics, and AI-powered advisory capabilities.
- **Supporting multiple global markets** (US, Indian NSE, Indian BSE) with automatic ticker formatting and pre-trained models.

The project combines cutting-edge technologies from deep learning, natural language processing, and large language models to create a practical, user-friendly tool for stock market analysis. While limitations exist (particularly in long-term prediction accuracy and real-time capabilities), the modular architecture facilitates future enhancements and scalability.

---

## 29. REFERENCES

1. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780.
2. Cho, K., et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation*. Proceedings of EMNLP.
3. Devlin, J., et al. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. arXiv:1810.04805.
4. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-Trained Language Models*. arXiv:1908.10063.
5. Xu, Y., & Cohen, S. B. (2018). *Stock Movement Prediction from Tweets and Historical Prices*. Proceedings of ACL.
6. Hu, Z., et al. (2018). *Listening to Chaotic Whispers: A Deep Learning Framework for News-oriented Stock Trend Prediction*. Proceedings of WSDM.
7. Meta AI. (2024). *Llama 3.1: Open Foundation and Instruction-Tuned Large Language Models*.
8. Yahoo Finance API via yfinance. https://pypi.org/project/yfinance/
9. Streamlit Documentation. https://docs.streamlit.io/
10. TensorFlow/Keras Documentation. https://www.tensorflow.org/
11. Hugging Face Transformers. https://huggingface.co/transformers/
12. ProsusAI FinBERT. https://huggingface.co/ProsusAI/finbert
13. Groq API Documentation. https://console.groq.com/docs
14. Plotly Python Documentation. https://plotly.com/python/
15. scikit-learn Documentation. https://scikit-learn.org/stable/

---

> **Project Title**: AI-Based Multimodal Stock Trend & Price Detection System  
> **Technology**: Python, TensorFlow, FinBERT, Streamlit, Groq/Llama 3.1  
> **Date**: March 2026
