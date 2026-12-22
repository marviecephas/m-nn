import time
import pandas as pd 
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

def ttsm_split(file):
    dataset = pd.read_csv(file)
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.2, random_state=22)
    sensor_cols = [f"ms_{i*10}" for i in range(10)]
    mean = train_dataset[sensor_cols].mean()
    std = train_dataset[sensor_cols].std()
    return mean, std, train_dataset, test_dataset


class Actuator_Dataset(Dataset):
    def __init__(self, mean, std, dataset):
        cols = [f"ms_{i*10}" for i in range(10)]
        # Fix: .values and torch.float32
        raw_features  = torch.tensor(dataset[cols].values, dtype=torch.float32)
        t_mean = torch.tensor(mean.values, dtype=torch.float32)
        t_std = torch.tensor(std.values, dtype=torch.float32)
        
        # Fix: Z-score subtraction
        self.features = (raw_features - t_mean) / (t_std + 1e-8)
        
        # Fix: unsqueeze(1) makes the shape [batch_size, 1] to match network output
        self.target = torch.tensor(dataset["overweight"].values, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.target)

    # Fix: Add index and bracket lookups
    def __getitem__(self, index):
        return self.features[index], self.target[index]


class NeuralNetwork(nn.Module):
    # Fix: Remove 'x' argument
    def __init__(self):
        super().__init__()
        # Fix: Attach to self and use a sequential wrapper for cleaner expanding later
        self.model = nn.Sequential(
            nn.Linear(10, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        # Fix: Call self.model
        return self.model(x)


mean, std, train_set, test_set = ttsm_split("actuator_load.csv")
train_dataset = Actuator_Dataset(mean, std, train_set)
test_dataset  = Actuator_Dataset(mean, std, test_set)

train_dataloader = DataLoader(dataset=train_dataset, shuffle=True, batch_size=64)
test_dataloader = DataLoader(dataset=test_dataset, shuffle=False, batch_size=64)

model = NeuralNetwork()
# Fix: Spelling
loss_fn = nn.BCEWithLogitsLoss()
# Fix: Pass parameters and learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
epochs = 300

model.train()

for epoch in range(epochs):
    epoch_loss = 0.0
    for features, target in train_dataloader:
        optimizer.zero_grad()
        pred = model(features)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    if epoch % 10 == 0:
        # Fix: variable name matches dataloader
        avg_loss = epoch_loss / len(train_dataloader)
        print("=" * 32)
        print(f"Epoch {epoch:03d} | Train Loss: {avg_loss:.4f}")
        time.sleep(0.5)

# Evaluation loop
model.eval()
test_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for features, target in test_dataloader:
        pred = model(features)
        loss = loss_fn(pred, target)
        test_loss += loss.item()
        
        # Fix: Binary accuracy logic
        # If the logit is > 0, the probability is > 0.5 (Class 1)
        # If the logit is <= 0, the probability is <= 0.5 (Class 0)
        predicted_classes = (pred > 0.0).float()
        
        correct += (predicted_classes == target).sum().item()
        total += target.size(0)

avg_test_loss = test_loss / len(test_dataloader)
accuracy = (correct / total) * 100
print("=" * 32)
print(f"Test Loss: {avg_test_loss:.4f} | Accuracy: {accuracy:.2f}%")