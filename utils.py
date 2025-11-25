import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


class FullyConnectedNetwork(nn.Module):
    def __init__(self):
        # Initialize parent class (nn.Module)
        super(FullyConnectedNetwork, self).__init__()
        
        # First layer: Takes 9 input features, outputs 32
        self.layer1 = nn.Linear(9, 32)

        # First activation function
        self.activation1 = nn.ReLU()

        # Second layer: Takes 32 input features, outputs 128
        self.layer2 = nn.Linear(32, 128)

        # Second Activation function
        self.activation2 = nn.ReLU()

        # Output layer: Takes 128 features, outputs 1 (our predicted RMSD)
        self.layer3 = nn.Linear(128, 1)
  
    def forward(self, x):
        # Pass x through first layer
        x = self.layer1(x)

        # Apply first activation function
        x = self.activation1(x)

        # Pass x through second layer
        x = self.layer2(x)

        # Apply second activation function
        x = self.activation2(x)

        # Pass x through final output layer
        x = self.layer3(x)
        return x


class ProteinDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def get_data_loaders(csv_path, batch_size, test_size=0.2):
    # Read data
    df = pd.read_csv(csv_path)
    
    # Separate features (X) and target (y)
    X = df.drop('RMSD', axis=1).values
    y = df['RMSD'].values
    
    # Split data into training, validation, and test sets
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val) # IMPORTANT: Use the same scaler from training data
    X_test_scaled = scaler.transform(X_test) # IMPORTANT: Use the same scaler from training data
    
    # Create PyTorch Datasets
    train_dataset = ProteinDataset(X_train_scaled, y_train)
    val_dataset = ProteinDataset(X_val_scaled, y_val)
    test_dataset = ProteinDataset(X_test_scaled, y_test)
    
    # Create PyTorch DataLoaders
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    
    num_features = X.shape[1]
    
    print(f"Number of input features: {num_features}")
    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}, Test samples: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader, num_features


def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs):
    # To store loss history for plotting
    history = {'train_loss': [], 'val_loss': []}
    
    print("Starting training...")
    for epoch in range(num_epochs):
        # Training Phase
        model.train()  # Set the model to training mode
        running_train_loss = 0.0
        
        for inputs, targets in train_loader:
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            running_train_loss += loss.item() * inputs.size(0)
            
        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_train_loss)
        
        # Validation Phase
        model.eval()  # Set the model to evaluation mode
        running_val_loss = 0.0
        
        with torch.no_grad():  # No need to track gradients during validation
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_val_loss += loss.item() * inputs.size(0)
                
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        history['val_loss'].append(epoch_val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f}")
        
    print("Finished Training.")
    return history


def plot_loss(history):
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.show()


def eval_model(model, data_loader, criterion=nn.MSELoss()):
  # Set model to evaluation mode
  model.eval()

  total_loss = 0

  with torch.no_grad():
    for inputs, targets in data_loader:
      outputs = model(inputs)
      loss = criterion(outputs, targets)
      total_loss += loss.item()

  avg_loss = total_loss / len(data_loader)
  print(f"Average Evaluation Loss: {avg_loss:.4f}")
  return avg_loss
