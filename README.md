# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset

The objective is to develop an RNN model using PyTorch to predict future stock prices based on historical closing prices.

The dataset contains historical stock price information divided into two parts:
- Training dataset: Used to train the RNN model.
- Testing dataset: Used to evaluate the model's prediction performance.
The Close column is used for stock price prediction.

## DESIGN STEPS

### STEP 1: Load and Preprocess Data

Import the required libraries and load the training and testing datasets. Extract the closing prices from both datasets.

### STEP 2: Normalize the Data

Apply MinMaxScaler to normalize the stock prices between 0 and 1 using the training dataset.

### STEP 3: Create Sequences

Create input sequences using the previous 60 days of stock prices to predict the next day's closing price.

### STEP 4: Convert Data into Tensors

Convert the training and testing sequences into PyTorch tensors and create a DataLoader for batch processing.

### STEP 5: Define and Train the RNN Model

Build a two-layer RNN model with 64 hidden units. Use the Adam optimizer and Mean Squared Error (MSE) loss function. Train the model for 20 epochs.

### STEP 6: Prediction and Evaluation

Predict stock prices using the testing dataset. Convert normalized predictions back to original prices and plot actual versus predicted stock prices.




## PROGRAM

### Name: JOSHITHA SHREE BS

### Register Number: 212224230107

```

# EXPERIMENT 5: STOCK PRICE PREDICTION USING RNN

# STEP 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from google.colab import files
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

# STEP 2: Upload Training Dataset
print("Upload Training Dataset (trainset.csv)")
uploaded = files.upload()

df_train = pd.read_csv(list(uploaded.keys())[0])

print("Training Dataset:")
print(df_train.head())

# STEP 3: Upload Testing Dataset
print("Upload Testing Dataset (testset.csv)")
uploaded = files.upload()

df_test = pd.read_csv(list(uploaded.keys())[0])

print("Testing Dataset:")
print(df_test.head())

# STEP 4: Extract Closing Prices
train_prices = df_train['Close'].values.reshape(-1, 1)
test_prices = df_test['Close'].values.reshape(-1, 1)

# STEP 5: Normalize Data
scaler = MinMaxScaler()

scaled_train = scaler.fit_transform(train_prices)
scaled_test = scaler.transform(test_prices)

# STEP 6: Create Sequences
def create_sequences(data, seq_length):
    x = []
    y = []

    for i in range(len(data) - seq_length):
        x.append(data[i:i+seq_length])
        y.append(data[i+seq_length])

    return np.array(x), np.array(y)

seq_length = 60

x_train, y_train = create_sequences(scaled_train, seq_length)
x_test, y_test = create_sequences(scaled_test, seq_length)

print("Training Shape:", x_train.shape)
print("Testing Shape:", x_test.shape)

# STEP 7: Convert into PyTorch Tensors
x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# STEP 8: Create Dataset and DataLoader
train_dataset = TensorDataset(
    x_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

# STEP 9: Define RNN Model
class RNNModel(nn.Module):

    def __init__(self, input_size=1, hidden_size=64,
                 num_layers=2, output_size=1):

        super(RNNModel, self).__init__()

        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):

        out, _ = self.rnn(x)

        out = self.fc(out[:, -1, :])

        return out

# STEP 10: Initialize Model
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = RNNModel().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print(model)

# STEP 11: Train the Model
epochs = 20

train_losses = []

model.train()

for epoch in range(epochs):

    epoch_loss = 0

    for x_batch, y_batch in train_loader:

        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(x_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)

    train_losses.append(avg_loss)

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {avg_loss:.4f}"
    )

print("Training Completed!")

# STEP 12: Plot Training Loss
plt.figure(figsize=(8, 5))

plt.plot(train_losses, label='Training Loss')

plt.xlabel('Epoch')
plt.ylabel('MSE Loss')

plt.title('Training Loss Over Epochs')

plt.legend()
plt.show()

# STEP 13: Make Predictions
model.eval()

with torch.no_grad():

    predicted = model(
        x_test_tensor.to(device)
    ).cpu().numpy()

    actual = y_test_tensor.numpy()

# STEP 14: Inverse Transform
predicted_prices = scaler.inverse_transform(predicted)

actual_prices = scaler.inverse_transform(actual)

# STEP 15: Plot Actual vs Predicted Prices
plt.figure(figsize=(10, 6))

plt.plot(actual_prices, label='Actual Price')

plt.plot(predicted_prices, label='Predicted Price')

plt.xlabel('Time')
plt.ylabel('Price')

plt.title('Stock Price Prediction Using RNN')

plt.legend()
plt.show()

# STEP 16: Display Predictions
print("Predicted Prices:")
print(predicted_prices)

print("Actual Prices:")
print(actual_prices)

print("Final Predicted Price:", predicted_prices[-1])

print("Final Actual Price:", actual_prices[-1])

# STEP 17: Model Evaluation
from sklearn.metrics import mean_squared_error, mean_absolute_error

mse = mean_squared_error(actual_prices, predicted_prices)

rmse = np.sqrt(mse)

mae = mean_absolute_error(actual_prices, predicted_prices)

print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("Mean Absolute Error:", mae)


```

### OUTPUT

## Training Loss Over Epochs Plot

<img width="838" height="503" alt="image" src="https://github.com/user-attachments/assets/3fce3ce5-0dfd-4bcb-8e35-9a0c6b151a24" />

## True Stock Price, Predicted Stock Price vs time

<img width="832" height="447" alt="image" src="https://github.com/user-attachments/assets/7df20c39-19c1-4ce3-a93f-aecf67dba279" />

### Predictions
<img width="627" height="148" alt="image" src="https://github.com/user-attachments/assets/aa086c8a-acd8-4b0f-996d-b890fe35c15c" />

## RESULT
Thus, a Recurrent Neural Network (RNN) model was successfully developed and trained using historical stock closing price data. The model predicted stock prices using the testing dataset, and the performance was evaluated using the actual and predicted stock prices.
