
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.metrics import MeanAbsoluteError, RootMeanSquaredError

# Load the dataset
url = "https://raw.githubusercontent.com/samle44/energy-lstm-dataset/refs/heads/main/weather_hourly_darksky.csv"
df = pd.read_csv(url)

# Parse time and drop rows with NA
df['time'] = pd.to_datetime(df['time'])
df = df[['time', 'temperature']].dropna()

# Normalize the temperature
scaler = MinMaxScaler()
df['temp_scaled'] = scaler.fit_transform(df[['temperature']])

# Create sequences for LSTM
def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size])
    return np.array(X), np.array(y)

window_size = 24
data = df['temp_scaled'].values
X, y = create_sequences(data, window_size)

# Reshape for LSTM input
X = X.reshape((X.shape[0], X.shape[1], 1))

# Split into train/test
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Build LSTM model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(window_size, 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse', metrics=[RootMeanSquaredError(), MeanAbsoluteError()])
model.fit(X_train, y_train, epochs=5, verbose=1)

# Predict
y_pred = model.predict(X_test)

# Inverse transform
y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_inv = scaler.inverse_transform(y_pred)

# Plot
plt.figure(figsize=(10, 4))
plt.plot(y_test_inv, label='Actual Temperature')
plt.plot(y_pred_inv, label='Predicted Temperature')
plt.title('LSTM Forecast: Actual vs Predicted')
plt.xlabel('Time Step')
plt.ylabel('Temperature (°F)')
plt.legend()
plt.tight_layout()
plt.savefig("/mnt/data/lstm_temperature_plot.png")
plt.close()
