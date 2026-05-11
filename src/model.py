import tensorflow as tf

def build_lstm_model(input_shape):
    """
    Build LSTM model for stock price prediction.
    """
    model = tf.keras.models.Sequential()
    
    # 1st LSTM layer
    model.add(tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(units=50, return_sequences=True), input_shape=input_shape))
    model.add(tf.keras.layers.Dropout(0.2))
    
    # 2nd LSTM layer
    model.add(tf.keras.layers.LSTM(units=50, return_sequences=False))
    model.add(tf.keras.layers.Dropout(0.2))
    
    # Output layer
    model.add(tf.keras.layers.Dense(units=25))
    model.add(tf.keras.layers.Dense(units=1)) # Prediction of Next Close Price
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    return model

def build_gru_model(input_shape):
    """
    Build GRU model.
    """
    model = tf.keras.models.Sequential()
    model.add(tf.keras.layers.GRU(units=50, return_sequences=True, input_shape=input_shape))
    model.add(tf.keras.layers.Dropout(0.2))
    model.add(tf.keras.layers.GRU(units=50, return_sequences=False))
    model.add(tf.keras.layers.Dropout(0.2))
    model.add(tf.keras.layers.Dense(units=1))
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

if __name__ == "__main__":
    # Test build
    model = build_lstm_model((60, 6)) # 60 days, 6 features
    model.summary()
