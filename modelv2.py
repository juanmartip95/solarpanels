import torch
import torch.nn as nn
import numpy as np
import os
import matplotlib.pyplot as plt

# Define the LSTM model
class SolarPanelLSTM(nn.Module):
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

# --- 1. Load the preprocessed data ---
print("Loading preprocessed data...")
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, 'solar_preprocessed_data_v2.npz')

try:
    data = np.load(data_path)
    X_train_np, y_train_np = data['X_train'], data['y_train']
    X_test_np, y_test_np = data['X_test'], data['y_test']
    print("Data loaded successfully.")
except FileNotFoundError:
    print(f"Error: The file '{data_path}' was not found.")
    print("Please ensure that prepro2.py has been run and the 'solar_preprocessed_data_v2.npz' file exists.")
    exit()

# Convert numpy arrays to PyTorch tensors
X_train_tensor = torch.from_numpy(X_train_np).float().to(device)
y_train_tensor = torch.from_numpy(y_train_np).float().to(device)
X_test_tensor = torch.from_numpy(X_test_np).float().to(device)
y_test_tensor = torch.from_numpy(y_test_np).float().to(device)

# --- 2. Initialize the model, loss function, and optimizer ---
if X_train_tensor.size(0) == 0:
    print("Error: Training data is empty. Cannot train the model.")
    exit()
    
input_size = X_train_tensor.shape[2] # Number of features
hidden_size = 50
num_layers = 2
output_size = 1
num_epochs = 100
learning_rate = 0.001

model = SolarPanelLSTM(input_size, hidden_size, num_layers, output_size).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# --- 3. Train the model ---
print("Starting training...")
train_losses = []

for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor.unsqueeze(1))
    
    # Backward and optimize
    loss.backward()
    optimizer.step()
    
    train_losses.append(loss.item())
    
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')

print("Training finished.")

# --- 4. Save the trained model ---
model_path = os.path.join(base_dir, 'solar_panel_lstm_model_v2.pth')
torch.save(model.state_dict(), model_path)
print(f"Trained model saved to {model_path}")

# --- 5. Plotting the training loss ---
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss')
plt.title('Training Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
loss_plot_path = os.path.join(base_dir, 'training_loss_plot_v2.png')
plt.savefig(loss_plot_path)
print(f"Training loss plot saved to {loss_plot_path}")
