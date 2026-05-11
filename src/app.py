
import streamlit as st
import pandas as pd
import numpy as np
from datetime import timedelta
import plotly.graph_objects as go
from data_loader import fetch_stock_data, fetch_news_data
from preprocessing import add_technical_indicators, preprocess_data
import sys
import os
import subprocess

# Add parent directory to path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from auth import UserAuth
from chatbot import RiskAdviser
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION & PAGE SETUP ---
st.set_page_config(
    page_title="Stock Trend Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📈"
)

# --- CUSTOM CSS FOR HIGH-FIDELITY PREMIUM UI ---
CUSTOM_CSS = """
<style>
    /* IMPORT FONTS */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* GLOBAL THEME */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* BACKGROUNDS */
    .stApp {
        background-color: #050510; /* Deep Midnight Blue */
        background-image: radial-gradient(circle at 50% 0%, #1e1e3f 0%, #050510 60%);
    }
    
    /* SIDEBAR */
    section[data-testid="stSidebar"] {
        background-color: #0a0b1e;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* HEADERS */
    h1, h2, h3 {
        color: #ffffff;
        font-weight: 700;
        letter-spacing: -0.02em;
        text-shadow: 0 0 20px rgba(0, 212, 255, 0.3);
    }
    
    h1 {
        background: linear-gradient(90deg, #ffffff 0%, #9d4edd 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* CARDS */
    .css-1r6slb0, .stDataFrame, .stPlotlyChart {
        background: rgba(20, 25, 40, 0.6);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    .stMetricCard {
        background: linear-gradient(135deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.01) 100%);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 15px;
    }

    /* BUTTONS */
    .stButton button {
        background: linear-gradient(90deg, #00d4ff 0%, #005bea 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.4);
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 212, 255, 0.6);
    }

    /* TABLE STYLING */
    table {
        color: #e0e6ed !important;
    }
    thead tr th {
        background-color: rgba(255,255,255,0.05) !important;
        color: #00d4ff !important;
    }
    tbody tr:hover {
        background-color: rgba(255,255,255,0.02) !important;
    }

    /* INPUTS */
    .stTextInput input, .stSelectbox div[data-baseweb="select"] {
        background-color: rgba(255, 255, 255, 0.05);
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
    }

    /* AI BADGE */
    .ai-badge {
        display: inline-block;
        padding: 4px 8px;
        border-radius: 4px;
        background: rgba(157, 78, 221, 0.2);
        color: #9d4edd;
        font-size: 0.7em;
        font-weight: 700;
        border: 1px solid rgba(157, 78, 221, 0.5);
        margin-left: 8px;
        vertical-align: middle;
    }
    
    /* SCROLLBAR */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #050510; 
    }
    ::-webkit-scrollbar-thumb {
        background: #333; 
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #555; 
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --- INITIALIZATION ---
auth = UserAuth()

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = None

# --- AUTH FUNCTIONS ---
def login_page():
    # Centered Login Card
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div style='text-align: center; margin-bottom: 20px;'><h1>💎 StockVision AI</h1><p style='color: #888;'>AI-Based Multimodal Stock Trend & Price Prediction</p></div>", unsafe_allow_html=True)
        
        tab1, tab2 = st.tabs(["Login", "Sign Up"])
        
        with tab1:
            st.markdown("### Welcome Back")
            login_username = st.text_input("Username", key="login_user")
            login_password = st.text_input("Password", type="password", key="login_pass")
            
            if st.button("Access Dashboard", type="primary", use_container_width=True):
                if login_username and login_password:
                    success, message = auth.authenticate(login_username, login_password)
                    if success:
                        st.session_state.logged_in = True
                        st.session_state.username = login_username
                        st.success("Authenticated.")
                        st.rerun()
                    else:
                        st.error(message)
                else:
                    st.warning("Please enter credentials.")
        
        with tab2:
            st.markdown("### Create Account")
            signup_username = st.text_input("Username", key="signup_user")
            signup_email = st.text_input("Email", key="signup_email")
            signup_password = st.text_input("Password", type="password", key="signup_pass")
            signup_confirm = st.text_input("Confirm Password", type="password", key="signup_confirm")
            
            if st.button("Register Account", type="primary", use_container_width=True):
                if signup_username and signup_password:
                    if signup_password != signup_confirm:
                        st.error("Passwords do not match.")
                    elif len(signup_password) < 6:
                        st.error("Password too short.")
                    else:
                        success, message = auth.register_user(signup_username, signup_password, signup_email)
                        if success:
                            st.success("Account created. Please login.")
                        else:
                            st.error(message)

# --- DATA FETCHING ---
@st.cache_data(ttl=3600)
def get_stock_data(ticker, period):
    return fetch_stock_data(ticker, period=period)

@st.cache_data(ttl=3600)
def get_news_data(ticker):
    return fetch_news_data(ticker)

@st.cache_resource
def get_keras_model(model_path):
    from tensorflow.keras.models import load_model
    return load_model(model_path)

@st.cache_resource
def get_sklearn_model(model_path):
    import joblib
    return joblib.load(model_path)

@st.cache_resource
def get_nlp_model():
    from sentiment_analysis import load_finbert_model
    return load_finbert_model()

@st.cache_data(show_spinner=False)
def get_analyzed_sentiment(news_df):
    nlp = get_nlp_model()
    from sentiment_analysis import analyze_sentiment
    return analyze_sentiment(news_df, nlp)

# --- MAIN APP ---
def main_app():
    # TOP BAR
    col_header, col_user = st.columns([8, 1.5])
    with col_header:
        st.markdown("<h1>AI-Based Multimodal Stock System <span class='ai-badge'>BETA</span></h1>", unsafe_allow_html=True)
    with col_user:
        if st.button("Log Out", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.username = None
            st.rerun()
        st.markdown(f"<div style='text-align: center; margin-top: 5px; font-size: 0.8em; color: #ccc;'>Logged in as <b>{st.session_state.username}</b></div>", unsafe_allow_html=True)

    st.markdown("---")

    # SIDEBAR
    st.sidebar.markdown("### 🎛 Control Panel")
    
    market = st.sidebar.selectbox("Market Region", ["USA", "India (NSE)", "India (BSE)"])
    
    tickers_usa = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN', 'NVDA', 'AMD', 'META']
    tickers_nse = ['^NSEBANK', 'RELIANCE', 'TCS', 'INFY', 'HDFCBANK', 'ICICIBANK', 'SBIN', 'BHARTIARTL', 'ITC', 'WIPRO', 'LT']
    tickers_bse = ['RELIANCE', 'TCS', 'INFY', 'HDFCBANK', 'ICICIBANK', 'SBIN', 'BHARTIARTL', 'ITC', 'WIPRO', 'LT']
    
    if market == "USA":
        ticker_options = tickers_usa
        currency_symbol = "$"
    elif market == "India (NSE)":
        ticker_options = tickers_nse
        currency_symbol = "₹"
    else:
        ticker_options = tickers_bse
        currency_symbol = "₹"
        
    ticker_options = ticker_options + ["Custom"]
    selected_ticker = st.sidebar.selectbox("Select Asset", ticker_options)
    
    if selected_ticker == "Custom":
        ticker_input = st.sidebar.text_input("Enter Ticker Symbol", "AAPL")
    else:
        ticker_input = selected_ticker
    
    ticker = ticker_input
    # Auto-suffix for India
    if market == "India (NSE)" and not ticker.endswith(".NS") and not ticker.startswith("^"):
        ticker = f"{ticker}.NS"
    elif market == "India (BSE)" and not ticker.endswith(".BO") and not ticker.startswith("^"):
        ticker = f"{ticker}.BO"

    period = st.sidebar.select_slider("Analysis Period", options=["1mo", "3mo", "6mo", "1y", "2y", "5y"], value="1y")

    if st.sidebar.button("Run Analysis", type="primary"):
        st.session_state['active_analysis'] = True
        st.session_state['current_ticker'] = ticker
        st.session_state['current_period'] = period
        if 'messages' in st.session_state:
            del st.session_state['messages']
        auth.log_activity(st.session_state.username, 'stock_analysis', {'ticker': ticker, 'period': period})

    # Recent Activity
    with st.sidebar.expander("🕒 History"):
        recent_activity = auth.get_user_activity(st.session_state.username, limit=5)
        for act in reversed(recent_activity):
            st.markdown(f"<div style='font-size: 0.8em; color: #888;'>{act['timestamp'][:10]} - {act['details']}</div>", unsafe_allow_html=True)

    # ANALYSIS CONTENT
    if st.session_state.get('active_analysis'):
        ticker = st.session_state['current_ticker']
        period = st.session_state['current_period']
        
        # Spacer
        st.write("")
        
        with st.spinner(f"⚡ Processing Multimodal Data for {ticker}..."):
            # Fetch Data
            fetch_period = "1y" if period in ["1mo", "3mo", "6mo"] else period
            df = get_stock_data(ticker, fetch_period)
            
            if df is None or df.empty:
                st.error("No data found. Check ticker.")
            else:
                df = add_technical_indicators(df)
                
                # --- LAYOUT GRID ---
                # Row 1: Chart (Full Width)
                st.markdown(f"### 🕯 {ticker} Price Action")
                
                # Filtering for display
                days_map = {"1mo": 30, "3mo": 90, "6mo": 180}
                if period in days_map:
                    display_df = df[df['Date'] > (df['Date'].max() - timedelta(days=days_map[period]))]
                else:
                    display_df = df
                    
                # Custom Plotly Theme
                fig = go.Figure()
                fig.add_trace(go.Candlestick(
                    x=display_df['Date'],
                    open=display_df['Open'],
                    high=display_df['High'],
                    low=display_df['Low'],
                    close=display_df['Close'],
                    name='OHLC',
                    increasing_line_color='#00fa9a',
                    decreasing_line_color='#ff4d4d'
                ))
                
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=500,
                    margin=dict(t=30, b=20, l=50, r=20),
                    xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)'),
                    yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)')
                )
                st.plotly_chart(fig, use_container_width=True)

                # Row 2: Market Pulse (Horizontal below chart)
                st.markdown("### 📊 Market Pulse")
                mp1, mp2, mp3, mp4 = st.columns(4)
                
                last_close = df['Close'].iloc[-1]
                prev_close = df['Close'].iloc[-2]
                change = last_close - prev_close
                pct_change = (change / prev_close) * 100
                
                rsi = df['RSI'].iloc[-1]
                macd = df['MACD'].iloc[-1]
                sma_20 = df['SMA_20'].iloc[-1]
                sma_50 = df['SMA_50'].iloc[-1]

                with mp1:
                    st.metric("Current Price", f"{currency_symbol}{last_close:.2f}", f"{change:.2f} ({pct_change:.2f}%)")
                
                with mp2:
                    st.write(f"**RSI (Relative Strength Index)**")
                    st.write(f"Value: **{rsi:.2f}**")
                    if rsi > 70: 
                        st.caption("Status: Overbought 🔴")
                        st.progress(1.0)
                    elif rsi < 30: 
                        st.caption("Status: Oversold 🟢")
                        st.progress(0.0)
                    else: 
                        st.caption("Status: Neutral ⚪")
                        st.progress(rsi/100)

                with mp3:
                    st.write(f"**MACD (Trend Indicator)**")
                    st.write(f"Value: **{macd:.4f}**")
                    st.caption("Moving Average Convergence Divergence")
                    # Visual placeholder for macd
                    st.markdown(f"<div style='height: 8px; width: 100%; background: {'#00fa9a' if macd > 0 else '#ff4d4d'}; border-radius: 4px;'></div>", unsafe_allow_html=True)
                
                with mp4:
                    st.write(f"**SMA (Moving Averages)**")
                    st.write(f"SMA 20: **{currency_symbol}{sma_20:.2f}**")
                    st.write(f"SMA 50: **{currency_symbol}{sma_50:.2f}**")
                    # Trend indication
                    if sma_20 > sma_50:
                        st.caption("Trend: Bullish 🟢")
                    else:
                        st.caption("Trend: Bearish 🔴")
                    
                # Row 3: News Sentiment Analysis
                st.markdown("### 📰 News Sentiment Analysis")
                try:
                    news_df = get_news_data(ticker)
                    if not news_df.empty:
                        scored_news, _ = get_analyzed_sentiment(news_df)
                        
                        avg_score = scored_news['Sentiment_Score'].mean()
                        if avg_score > 0.1: sent_color = "#00fa9a"
                        elif avg_score < -0.1: sent_color = "#ff4d4d"
                        else: sent_color = "#ffffff"
                        
                        # 1. Headlines List (Full Width)
                        for i, row in scored_news.head(5).iterrows():
                            s_score = row['Sentiment_Score']
                            s_color = "#00fa9a" if s_score > 0.1 else ("#ff4d4d" if s_score < -0.1 else "#888")
                            
                            # Determine sentiment label
                            if s_score > 0.1:
                                sentiment_label = "Positive"
                                badge_bg = "#00fa9a"
                            elif s_score < -0.1:
                                sentiment_label = "Negative"
                                badge_bg = "#ff4d4d"
                            else:
                                sentiment_label = "Neutral"
                                badge_bg = "#888"
                            
                            st.markdown(f"""
                            <div style="background: rgba(255,255,255,0.03); padding: 10px; border-radius: 8px; margin-bottom: 8px; border-left: 3px solid {s_color};">
                                <div style="font-weight: 600; font-size: 0.9em;">{row['Headline'][:100]}...</div>
                                <div style="font-size: 0.7em; color: #aaa;">
                                    {row['Date']} • Score: {s_score:.2f} • 
                                    <span style="background: {badge_bg}; color: white; padding: 2px 6px; border-radius: 4px; font-weight: 600;">{sentiment_label}</span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # 2. Average Score (Bottom)
                        st.write("")
                        c_score_1, c_score_2 = st.columns([1, 6])
                        with c_score_1:
                             st.markdown(f"<div style='font-size: 3em; color: {sent_color}; font-weight: bold;'>{avg_score:.2f}</div>", unsafe_allow_html=True)
                        with c_score_2:
                             st.markdown("##### Average Sentiment Score")
                             st.caption("Scale: -1 (Negative) to +1 (Positive)")
                             st.write("Market perception based on latest headlines.")
                            
                except Exception as e:
                    st.error(f"News Error: {e}")

                st.markdown("---")
                    
                # Row 4: AI Multi-Horizon Forecast Engine
                st.markdown("### 🧠 AI Multi-Horizon Forecast Engine")
                
                # ... Prediction Logic ...
                features = ['Close', 'Sentiment_Score', 'SMA_20', 'SMA_50', 'RSI', 'MACD']
                look_back = 60
                
                # Mock sentiment for history
                df['Sentiment_Score'] = 0 
                
                # Data Prep
                df_features = df[features].copy().ffill().bfill()
                
                prediction_price = 0
                
                if len(df_features) > look_back:
                    from sklearn.preprocessing import MinMaxScaler
                    scaler = MinMaxScaler(feature_range=(0,1))
                    scaler.fit(df_features.values)
                    
                    # Recursive Prediction Logic
                    future_predictions = []
                    current_df_sim = df.copy()
                    
                    # Progress
                    progress_bar = st.progress(0)
                    
                    # Model Paths
                    model_path_h5 = f'models/{ticker}_model.h5'
                    model_path_pkl = f'models/{ticker}_model.pkl'
                    
                    model = None
                    model_type = None
                    try:
                        if os.path.exists(model_path_h5):
                            model = get_keras_model(model_path_h5)
                            model_type = 'keras'
                        elif os.path.exists(model_path_pkl):
                            model = get_sklearn_model(model_path_pkl)
                            model_type = 'sklearn'
                    except:
                        pass
                        
                    if model:
                        for step in range(21): # predicts 21 days
                            # Re-calc indicators on last window
                            calc_window = current_df_sim.tail(100).copy()
                            calc_window = add_technical_indicators(calc_window)
                            
                            # Prepare input
                            if model_type == 'keras':
                                # LSTM Input
                                buffer = 100
                                start_idx = max(0, len(current_df_sim) - (look_back + buffer))
                                seq_window = current_df_sim.iloc[start_idx:].copy()
                                seq_window = add_technical_indicators(seq_window)
                                seq_df = seq_window.tail(look_back).ffill().fillna(0)
                                
                                seq_data = seq_df[features].values
                                if len(seq_data) == look_back:
                                    seq_scaled = scaler.transform(seq_data)
                                    X_input = seq_scaled.reshape(1, look_back, len(features))
                                    pred_scaled = model.predict(X_input, verbose=0)[0, 0]
                            else:
                                # RF Input
                                last_row = calc_window.iloc[-1][features].values.reshape(1, -1)
                                try:
                                    last_row = last_row.astype(float)
                                except:
                                    last_row = np.nan_to_num(pd.to_numeric(last_row.flatten(), errors='coerce').reshape(1,-1))
                                last_scaled = scaler.transform(last_row)
                                pred_scaled = model.predict(last_scaled)[0]
                                
                            # Inverse
                            dummy = np.zeros((1, len(features)))
                            dummy[0, 0] = pred_scaled
                            price_pred = scaler.inverse_transform(dummy)[0, 0]
                            future_predictions.append(price_pred)
                            
                            # Append 'future' row
                            next_date = current_df_sim['Date'].iloc[-1] + timedelta(days=1)
                            while next_date.weekday() >= 5: next_date += timedelta(days=1)
                            
                            new_row = {col: 0 for col in current_df_sim.columns}
                            new_row['Date'] = next_date
                            new_row['Open'] = price_pred
                            new_row['High'] = price_pred
                            new_row['Low'] = price_pred
                            new_row['Close'] = price_pred
                            # Assuming 0 sentiment for future
                            
                            current_df_sim = pd.concat([current_df_sim, pd.DataFrame([new_row])], ignore_index=True)
                            progress_bar.progress((step + 1) / 21)
                            
                        progress_bar.empty()
                        
                        # Display Predictions
                        p1, p2, p3 = st.columns(3)
                        current_p = df['Close'].iloc[-1]
                        
                        pred_day = future_predictions[0]
                        color_d = "off"
                        
                        def get_color_delta(curr, pred):
                            delta = pred - curr
                            pct = (delta/curr)*100
                            color = "normal" # handled by st.metric
                            return f"{currency_symbol}{pred:.2f}", f"{delta:.2f} ({pct:.2f}%)"

                        with p1:
                            v, d = get_color_delta(current_p, future_predictions[0])
                            st.metric("Tomorrow Forecast", v, d)
                        with p2:
                            v, d = get_color_delta(current_p, future_predictions[4] if len(future_predictions)>4 else 0)
                            st.metric("1 Week Forecast", v, d)
                        with p3:
                            v, d = get_color_delta(current_p, future_predictions[-1] if len(future_predictions)>20 else 0)
                            st.metric("1 Month Forecast", v, d)
                            
                        # Forecast Chart
                        st.markdown("##### Trend Projection")
                        future_dates = current_df_sim['Date'].iloc[-21:]
                        fig_pred = go.Figure()
                        fig_pred.add_trace(go.Scatter(x=df['Date'].tail(60), y=df['Close'].tail(60), 
                                                    name='Historical', line=dict(color='rgba(255,255,255,0.5)', width=2)))
                        fig_pred.add_trace(go.Scatter(x=future_dates, y=future_predictions, 
                                                    name='AI Forecast', line=dict(color='#00d4ff', width=3, dash='dash')))
                        
                        # Add Glow Effect (Simulation via multiple lines or just bright color)
                        # Plotly doesn't do CSS glow easily, but we used a bright cyan.
                        
                        fig_pred.update_layout(
                            template="plotly_dark",
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            height=350,
                            xaxis=dict(showgrid=False),
                            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)'),
                            hovermode="x unified"
                        )
                        st.plotly_chart(fig_pred, use_container_width=True)
                        
                        prediction_price = future_predictions[4] # For risk adviser
                    else:
                        st.warning("Prediction Model needs training. Please train using the sidebar or wait for auto-retrain.")
                        if st.button("Train Model Now"):
                            with st.spinner("Training..."):
                                subprocess.run([sys.executable, "src/train.py"])
                                st.success("Done! Click Analyze.")
                        
                else:
                    st.warning("Not enough data for prediction.")

                st.markdown("---")

                # Row 5: Risk (Full Width)
                st.markdown("### 🛡 AI Risk Intelligence Module")
                api_key = os.getenv('GROQ_API_KEY')
                
                if api_key:
                    if 'risk_adviser' not in st.session_state:
                        st.session_state.risk_adviser = RiskAdviser(api_key)
                    
                    # Check context update
                    current_context = {
                        'ticker': ticker,
                        'current_price': df['Close'].iloc[-1],
                        'rsi': df['RSI'].iloc[-1] if 'RSI' in df else 0,
                        'predicted_price': locals().get('prediction_price', 0)
                    }
                    
                    if "messages" not in st.session_state:
                        st.session_state.messages = []
                        st.session_state.risk_adviser.start_new_session(current_context)
                        st.session_state.messages.append({"role": "assistant", "content": f"Risk analysis ready for {ticker}. Ask me about market exposure or volatility."})

                    # Chat Container
                    chat_container = st.container(height=500)
                    with chat_container:
                        for msg in st.session_state.messages:
                            if msg["role"] != "system":
                                with st.chat_message(msg["role"]):
                                    st.write(msg["content"])
                    
                    if prompt := st.chat_input("Ask AI Risk Adviser..."):
                        st.session_state.messages.append({"role": "user", "content": prompt})
                        with chat_container:
                            st.chat_message("user").write(prompt)
                            with st.spinner("AI thinking..."):
                                response = st.session_state.risk_adviser.get_analysis(prompt)
                                st.session_state.messages.append({"role": "assistant", "content": response})
                                st.chat_message("assistant").write(response)
                else:
                    st.info("Configure GROQ_API_KEY in .env to enable Risk Intelligence.")

if st.session_state.logged_in:
    main_app()
else:
    login_page()
