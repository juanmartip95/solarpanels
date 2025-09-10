import torch
import torch.nn as nn
import numpy as np
import os
from math import sqrt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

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

# --- 1. Load the trained models and test data ---
print("Loading trained models and test data...")
base_dir = os.path.dirname(os.path.abspath(__file__))

# File paths for models and data
model_path_v1 = os.path.join(base_dir, 'solar_panel_lstm_model.pth')
model_path_v2 = os.path.join(base_dir, 'solar_panel_lstm_model_v2.pth')
data_path_v1 = os.path.join(base_dir, 'solar_preprocessed_data.npz')
data_path_v2 = os.path.join(base_dir, 'solar_preprocessed_data_v2.npz')

# Load the V1 data and model
try:
    data_v1 = np.load(data_path_v1, allow_pickle=True)
    X_test_np_v1, y_test_np_v1 = data_v1['X_test'], data_v1['y_test']
    max_power_v1 = data_v1['max_power'].item()
except FileNotFoundError:
    print(f"Error: The file '{data_path_v1}' was not found. Please run prepro.py first.")
    exit()

# Load the V2 data and model
try:
    data_v2 = np.load(data_path_v2, allow_pickle=True)
    X_test_np_v2, y_test_np_v2 = data_v2['X_test'], data_v2['y_test']
    max_power_v2 = data_v2['max_power'].item()
except FileNotFoundError:
    print(f"Error: The file '{data_path_v2}' was not found. Please run prepro2.py first.")
    exit()

# Check for empty data
if X_test_np_v1.size == 0 or X_test_np_v2.size == 0:
    print("Error: Test data for one or both models is empty. Cannot perform evaluation.")
    exit()

print("Model and test data loaded successfully.")

# --- 2. Initialize and load the models ---
hidden_size = 50
num_layers = 2
output_size = 1

# Model V1
input_size_v1 = X_test_np_v1.shape[2]
model_v1 = SolarPanelLSTM(input_size_v1, hidden_size, num_layers, output_size).to(device)
try:
    model_v1.load_state_dict(torch.load(model_path_v1, map_location=device))
except RuntimeError as e:
    print(f"Error loading model V1 state: {e}")
    exit()

# Model V2
input_size_v2 = X_test_np_v2.shape[2]
model_v2 = SolarPanelLSTM(input_size_v2, hidden_size, num_layers, output_size).to(device)
try:
    model_v2.load_state_dict(torch.load(model_path_v2, map_location=device))
except RuntimeError as e:
    print(f"Error loading model V2 state: {e}")
    exit()

# Convert data to tensors
X_test_tensor_v1 = torch.from_numpy(X_test_np_v1).float().to(device)
X_test_tensor_v2 = torch.from_numpy(X_test_np_v2).float().to(device)

# --- 3. Make predictions and inverse transform ---
print("Making predictions on the test set...")
model_v1.eval()
model_v2.eval()

with torch.no_grad():
    y_pred_tensor_v1 = model_v1(X_test_tensor_v1)
    y_pred_tensor_v2 = model_v2(X_test_tensor_v2)

# Inverse transform predictions and actuals
y_pred_np_actual_v1 = y_pred_tensor_v1.cpu().numpy() * max_power_v1
y_pred_np_actual_v2 = y_pred_tensor_v2.cpu().numpy() * max_power_v2
y_test_np_actual_v1 = y_test_np_v1 * max_power_v1
y_test_np_actual_v2 = y_test_np_v2 * max_power_v2

# --- 4. Calculate and compare evaluation metrics ---
print("Calculating evaluation metrics...")
# Since both models are trained on the same generation data, we can compare them on the V1 test set
rmse_v1 = sqrt(mean_squared_error(y_test_np_actual_v1, y_pred_np_actual_v1))
mae_v1 = mean_absolute_error(y_test_np_actual_v1, y_pred_np_actual_v1)

# And on the V2 test set
rmse_v2 = sqrt(mean_squared_error(y_test_np_actual_v2, y_pred_np_actual_v2))
mae_v2 = mean_absolute_error(y_test_np_actual_v2, y_pred_np_actual_v2)

print("\n--- Model V1 (Original) Evaluation Results ---")
print(f"RMSE (Root Mean Squared Error): {rmse_v1:.4f} kW")
print(f"MAE (Mean Absolute Error): {mae_v1:.4f} kW")
print("---------------------------------------------\n")

print("--- Model V2 (with Weather Data) Evaluation Results ---")
print(f"RMSE (Root Mean Squared Error): {rmse_v2:.4f} kW")
print(f"MAE (Mean Absolute Error): {mae_v2:.4f} kW")
print("----------------------------------------------------\n")

# --- 5. Plotting the results ---
print("Plotting the results...")
plt.figure(figsize=(15, 8))

# Plot actuals
plt.plot(y_test_np_actual_v2, label='Actual Power Output', color='blue', linewidth=2)

# Plot V1 predictions
plt.plot(y_pred_np_actual_v1, label='Model V1 Prediction', color='red', linestyle='--', alpha=0.7)

# Plot V2 predictions
plt.plot(y_pred_np_actual_v2, label='Model V2 Prediction', color='green', linestyle=':', alpha=0.8)

plt.title('Solar Power Prediction Comparison: V1 vs. V2')
plt.xlabel('Time Step (in hours)')
plt.ylabel('Power Output (kW)')
plt.legend()
plt.grid(True, linestyle='--')
plt.tight_layout()
plot_path = os.path.join(base_dir, 'prediction_comparison_plot.png')
plt.savefig(plot_path)
print(f"Prediction plot saved to {plot_path}")
