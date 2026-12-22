import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn

class TelemetryDataset(Dataset):
    def __init__(self, file):
        # 1. Load the CSV into memory
        raw_df = pd.read_csv(file)
        
        # 2. Slicing Features: Extract array and convert to Float32 Tensor
        features_array = raw_df[['rpm', 'oil_pressure', 'temp_c', 'steering_angle']].values
        self.features = torch.tensor(features_array, dtype=torch.float32)
        
        # 3. The Transform: Scale the numbers without breaking negative steering angles
        # Dividing each column by its approximate maximum value
        scale_factors = torch.tensor([12000.0, 100.0, 150.0, 30.0])
        self.features = self.features / scale_factors
        
        # 4. Slicing Targets: Extract array and convert to Long Tensor
        targets_array = raw_df['status'].values
        self.target = torch.tensor(targets_array, dtype=torch.long)

    def __len__(self):
        # The DataLoader needs to know how many rows exist
        return len(self.target)

    def __getitem__(self, index):
        # Return the scaled features and the correct answer as a tuple
        return self.features[index], self.target[index]


# 1. Load the single massive file into one Master Map
master_dataset = TelemetryDataset("formula_telemetry.csv")

# 2. Calculate the split (e.g., 80% for training, 20% for testing)
total_rows = len(master_dataset)
train_size = int(0.8 * total_rows)
test_size = total_rows - train_size

# 3. Mathematically slice the dataset into two separate maps
train_dataset, test_dataset = random_split(master_dataset, [train_size, test_size])

# 4. Hook up the two separate pumps
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Use nn.Sequential to stack your layers
        self.network = nn.Sequential(
            nn.Linear(4, 16), # Expand 4 features into 16 hidden neurons
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 2)  # Crush down to 2 output classes
        )

    def forward(self, x):
        # Pass input x through the network, return raw logits
        logits = self.network(x)
        return logits

# Instantiate the model
model = NeuralNetwork()



# Instantiate the loss function ONCE outside the loop
weights = torch.tensor([1.0, 1.0])
loss_fn = nn.CrossEntropyLoss(weight=weights)

# Create the optimizer and tell it which memory blocks (weights) to update
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 300

for epoch in range(epochs):
    
    # 1. Lock engine into training mode
    model.train()
    
    # 2. Iterate through the DataLoader pump
    for features, targets in train_loader:
        
        # A. Forward Pass
        pred = model(features)
        
        # B. Calculate the Error (Predictions first, Targets second)
        loss = loss_fn(pred, targets)
        
        # C. The 3 Steps of Backpropagation
        optimizer.zero_grad() # Flush the old gradients from memory
        loss.backward()       # Calculate the new gradients (the partial derivatives)
        optimizer.step()      # Physically update the weights
        
    print(f"Epoch {epoch+1} Complete. Loss: {loss.item():.4f}")
    # 1. Lock engine into evaluation mode
model.eval()

# 2. Shut off the autograd engine to save memory
with torch.no_grad():
    
    for features, targets in test_loader:
        
        # Forward Pass
        pred = model(features)
        
        # Calculate Error
        loss = loss_fn(pred, targets)

    print(f"Test Loss: {loss.item():.4f}")

        
        # Notice: NO backpropagation here. We are just observing.