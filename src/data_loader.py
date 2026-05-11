import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def fetch_stock_data(ticker, period='2y', interval='1d'):
    """
    Fetch historical stock data using yfinance.
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL', 'GOOGL').
        period (str): Data period to download (default '2y').
        interval (str): Data interval (default '1d').
        
    Returns:
        pd.DataFrame: DataFrame containing OHLCV data.
    """
    print(f"Fetching data for {ticker}...")
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)
    
    if df.empty:
        print(f"No data found for {ticker}.")
        return None
        
    # Reset index to make Date a column
    df.reset_index(inplace=True)
    
    # Ensure Date column is timezone-naive or consistently handled
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date']).dt.date
        
    print(f"Successfully fetched {len(df)} records for {ticker}.")
    return df

def fetch_news_data(ticker):
    """
    Fetch financial news for a given ticker using yfinance.
    """
    print(f"Fetching news for {ticker}...")
    try:
        stock = yf.Ticker(ticker)
        news_list = stock.news
        
        if not news_list:
            print(f"No news found for {ticker}.")
            # Fallback to simple mock if no real news found to prevent errors
            return pd.DataFrame(columns=['Date', 'Headline', 'Source'])
            
        data = []
        for item in news_list:
            # Handle nested structure (modern yfinance)
            content = item.get('content', item)
            
            headline = content.get('title')
            summary = content.get('summary')
            
            # Find publisher/source
            provider = content.get('provider')
            if provider:
                publisher = provider.get('displayName')
            else:
                publisher = content.get('publisher', 'Unknown Yahoo')

            # Timestamp conversion
            # Try 'pubDate' (ISO string) or 'providerPublishTime' (timestamp)
            timestamp = content.get('providerPublishTime')
            pub_date_str = content.get('pubDate')
            
            try:
                if timestamp:
                    date = datetime.fromtimestamp(timestamp).date()
                elif pub_date_str:
                    # Format standard: 2023-12-23T15:03:52Z
                    dt = datetime.strptime(pub_date_str.replace('Z', ''), "%Y-%m-%dT%H:%M:%S")
                    date = dt.date()
                else:
                    date = datetime.now().date()
            except:
                date = datetime.now().date()
                
            if headline:
                data.append({
                    'Date': date,
                    'Headline': headline,
                    'Source': publisher
                })
            
            
        df = pd.DataFrame(data)
        if not df.empty:
            df.sort_values(by='Date', ascending=False, inplace=True)
            
        return df
        
    except Exception as e:
        print(f"Error fetching news: {e}")
        return pd.DataFrame(columns=['Date', 'Headline', 'Source'])

if __name__ == "__main__":
    # Test
    df = fetch_stock_data("AAPL")
    print(df.head())
    news = fetch_news_data("AAPL")
    print(news.head())
