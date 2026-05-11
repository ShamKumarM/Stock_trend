from openai import OpenAI

class RiskAdviser:
    def __init__(self, api_key: str = None):
        """
        api_key: Groq API Key
        """
        self.api_key = api_key
        self.client = None
        self.messages = []

        if self.api_key:
            self._configure_client()

    def _configure_client(self):
        try:
            # Initialize with Groq base URL
            self.client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1"
            )
        except Exception as e:
            print(f"[ERROR] Client configuration failed: {e}")

    def start_new_session(self, stock_context: dict):
        """
        Initializes a fresh chat session with strict risk-analysis rules
        """
        system_prompt = f"""
You are an expert Financial Risk Management Adviser.

YOUR DATA SOURCE:
You have access to the following REAL-TIME data for {stock_context.get("ticker", "N/A")}:
- Price: {stock_context.get("current_price", "N/A")}
- Prediction: {stock_context.get("predicted_price", "N/A")}
- Sentiment: {stock_context.get("sentiment_score", "N/A")}
- Indicators: RSI={stock_context.get("rsi", "N/A")}, MACD={stock_context.get("macd", "N/A")}

YOUR INSTRUCTIONS:
1. **Be Factual First**: Always base your answers on the provided data. Do not hallucinate numbers.
2. **Answer the Question**: If the user asks "What is the RSI?", answer "The RSI is X".
3. **General Content**: If the user asks for a poem, code, or general chat, you can comply, but DO NOT force financial advice into it unless relevant.
4. **Risk Profile**: When analyzing risk, be professional and cautious.
5. **No Financial Advice**: Never say "Buy" or "Sell".

CONTEXT:
Ticker: {stock_context.get("ticker", "N/A")}
Current Price: {stock_context.get("current_price", "N/A")}
Predicted Price: {stock_context.get("predicted_price", "N/A")}
Sentiment Score: {stock_context.get("sentiment_score", "N/A")}
RSI: {stock_context.get("rsi", "N/A")}
MACD: {stock_context.get("macd", "N/A")}
"""
        try:
            # Reset messages with system prompt
            self.messages = [{"role": "system", "content": system_prompt}]
            
            if not self.client:
                return False, "Groq client not configured"

            return True, "Session started successfully"

        except Exception as e:
            return False, f"Session start failed: {e}"

    def get_analysis(self, user_input: str):
        try:
            if not self.client:
                return "Session not active"

            print(f"[DEBUG] User Input received: {user_input}") # Debug print
            self.messages.append({"role": "user", "content": user_input})
            print(f"[DEBUG] Current Message History Request: {self.messages}") # Debug print

            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=self.messages,
                temperature=0.3, # Lowered for more accuracy
                max_tokens=600 
            )
            
            reply = response.choices[0].message.content
            self.messages.append({"role": "assistant", "content": reply})
            
            return reply

        except Exception as e:
            return f"[ERROR] Response failed: {e}"
