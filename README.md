# Energy Forecasting with LSTM – Temperature Prediction

## Overview
This project implements an **LSTM (Long Short-Term Memory)** neural network to forecast hourly temperatures using historical weather data. The dataset is publicly hosted on GitHub and processed in Python using TensorFlow/Keras, Pandas, and scikit-learn.

## Dataset
- **Source:** [weather_hourly_darksky.csv](https://raw.githubusercontent.com/samle44/energy-lstm-dataset/refs/heads/main/weather_hourly_darksky.csv)  
- **Description:** Contains hourly weather data including temperature and timestamps.

## Requirements
Install the following Python packages before running:
```bash
pip install pandas numpy matplotlib scikit-learn tensorflow keras
```

## How to Run
1. **Download the code**  
   Save the `energy_lstm.py` file to your local machine.
   
2. **Run the program**  
   From the command line:
   ```bash
   python energy_lstm.py
   ```
   
3. **Output**  
   - The program trains the LSTM model and predicts temperatures on test data.  
   - A PNG file named `lstm_temperature_plot.png` will be saved in the same directory, showing **Actual vs Predicted** temperatures.  

## Model Details
- **Architecture:**  
  - Input: Past 24 hours of temperature data  
  - 1 LSTM layer with 50 units (ReLU activation)  
  - 1 Dense output layer  
- **Loss Function:** MSE  
- **Optimizer:** Adam  
- **Metrics:** RMSE, MAE  
- **Train/Test Split:** 80:20

## Experiment Log
| Experiment # | Window Size | LSTM Units | Epochs | Train RMSE | Test RMSE |
|--------------|-------------|------------|--------|------------|-----------|
| 1 | 24 | 50 | 5 | 2.11 | 3.05 |
| 2 | 24 | 100 | 5 | 1.98 | 2.87 |

## License
This project is for academic purposes only.
