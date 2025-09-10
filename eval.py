import torch
import torch.nn as nn
import numpy as np
import os
from math import sqrt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Define the LSTM model class
class SolarPanelLSTM(nn.Module):
    """
    An LSTM model for solar power forecasting.
    """
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(SolarPanelLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Load the trained model and test data ---
print("Loading trained model and test data...")
base_dir = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(base_dir, 'solar_panel_lstm_model.pth')
data_path = os.path.join(base_dir, 'solar_preprocessed_data.npz')

try:
    data = np.load(data_path, allow_pickle=True)
    X_test_np, y_test_np = data['X_test'], data['y_test']
    max_power = data['max_power'].item() # Use .item() to get the scalar value
    
    if X_test_np.size == 0:
        print("Error: Test data is empty. Cannot perform evaluation.")
        exit()

    print("Model and test data loaded successfully.")
except FileNotFoundError:
    print(f"Error: The file '{data_path}' was not found.")
    print("Please ensure that prepro.py has been run and the file exists.")
    exit()

# Convert data to tensors
X_test_tensor = torch.from_numpy(X_test_np).float().to(device)

# --- 2. Initialize and load the model state ---
# Correct input size for the model
input_size = X_test_tensor.shape[2]
hidden_size = 50
num_layers = 2
output_size = 1

model = SolarPanelLSTM(input_size, hidden_size, num_layers, output_size).to(device)

try:
    model.load_state_dict(torch.load(model_path, map_location=device))
except RuntimeError as e:
    print(f"Error loading model state: {e}")
    exit()

# --- 3. Make predictions and inverse transform ---
print("Making predictions on the test set...")
model.eval() # Set the model to evaluation mode
with torch.no_grad():
    y_pred_tensor = model(X_test_tensor)

y_pred_np = y_pred_tensor.cpu().numpy()
y_test_np_actual = y_test_np * max_power
y_pred_np_actual = y_pred_np * max_power

# --- 4. Calculate evaluation metrics ---
print("Calculating evaluation metrics...")
# Ensure there are no NaNs in the data before calculating metrics
if np.isnan(y_test_np_actual).any() or np.isnan(y_pred_np_actual).any():
    print("Error: Input contains NaN values. Cannot calculate metrics.")
else:
    rmse = sqrt(mean_squared_error(y_test_np_actual, y_pred_np_actual))
    mae = mean_absolute_error(y_test_np_actual, y_pred_np_actual)

    print("\n--- Model Evaluation Results ---")
    print(f"RMSE (Root Mean Squared Error): {rmse:.4f} kW")
    print(f"MAE (Mean Absolute Error): {mae:.4f} kW")
    print("----------------------------------\n")

# --- 5. Plotting the results ---
print("Plotting the results...")
plt.figure(figsize=(15, 8))
plt.plot(y_test_np_actual, label='Actual Power Output', color='blue')
plt.plot(y_pred_np_actual, label='Predicted Power Output', color='red', linestyle='--')
plt.title('Solar Power Prediction vs. Actuals (Test Set)')
plt.xlabel('Time Step (in hours)')
plt.ylabel('Power Output (kW)')
plt.legend()
plt.grid(True, linestyle='--')
plot_path = os.path.join(base_dir, 'prediction_plot.png')
plt.savefig(plot_path)
print(f"Prediction plot saved to {plot_path}")
