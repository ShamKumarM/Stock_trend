import pandas as pd

def load_finbert_model():
    """
    Load the FinBERT model and tokenizer.
    Returns None if dependencies are missing.
    """
    print("Loading FinBERT model...")
    try:
        from transformers import BertTokenizer, BertForSequenceClassification
        from transformers import pipeline
        
        # Use FinBERT (ProsusAI/finbert)
        tokenizer = BertTokenizer.from_pretrained('ProsusAI/finbert')
        model = BertForSequenceClassification.from_pretrained('ProsusAI/finbert')
        
        nlp = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)
        return nlp
    except Exception as e:
        print(f"Failed to load FinBERT: {e}")
        return None

def analyze_sentiment(news_df, nlp_pipeline):
    """
    Analyze sentiment of headlines in the dataframe.
    """
    print("Analyzing sentiment...")
    results = []
    
    if nlp_pipeline is None:
        print("NLP Pipeline unavailable. returning neutral scores.")
        for _ in range(len(news_df)):
            results.append({
                'Sentiment_Label': 'neutral',
                'Sentiment_Score': 0,
                'Raw_Score': 0
            })
        news_df = pd.concat([news_df, pd.DataFrame(results)], axis=1)
        sentiment_daily = news_df.groupby('Date')['Sentiment_Score'].mean().reset_index()
        return news_df, sentiment_daily

    for headline in news_df['Headline']:
        # FinBERT returns [{'label': 'positive', 'score': 0.9}, ...]
        try:
            res = nlp_pipeline(headline)[0]
            label = res['label']
            score = res['score']
            
            if label == 'positive':
                final_score = score
            elif label == 'negative':
                final_score = -score
            else: # neutral
                final_score = 0
                
            results.append({
                'Sentiment_Label': label,
                'Sentiment_Score': final_score,
                'Raw_Score': score
            })
        except Exception as e:
            print(f"Error processing headline: {headline} - {e}")
            results.append({
                'Sentiment_Label': 'neutral',
                'Sentiment_Score': 0,
                'Raw_Score': 0
            })
            
    news_df = pd.concat([news_df, pd.DataFrame(results)], axis=1)
    
    # Aggregate sentiment by Date (mean score per day)
    sentiment_daily = news_df.groupby('Date')['Sentiment_Score'].mean().reset_index()
    
    return news_df, sentiment_daily

if __name__ == "__main__":
    # Test
    try:
        nlp = load_finbert_model()
        
        data = {
            'Date': ['2023-01-01', '2023-01-01', '2023-01-02'],
            'Headline': [
                'Stocks rally as inflation cools.',
                'Company X reports massive losses.',
                'Market remains flat ahead of fed meeting.'
            ]
        }
        df = pd.DataFrame(data)
        
        df_scored, daily_score = analyze_sentiment(df, nlp)
        print("Scored Headlines:")
        print(df_scored)
        print("\nDaily Sentiment:")
        print(daily_score)
    except Exception as e:
        print(f"Skipping FinBERT test due to missing dependencies or model: {e}")
