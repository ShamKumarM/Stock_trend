import yfinance as yf

tickers = ["^NSEBANK", "^NSEBANK.NS"]
for t in tickers:
    print(f"Testing {t}...")
    data = yf.download(t, period="1mo", progress=False)
    if not data.empty:
        print(f"SUCCESS: {t} returned {len(data)} rows.")
    else:
        print(f"FAILURE: {t} returned empty data.")
