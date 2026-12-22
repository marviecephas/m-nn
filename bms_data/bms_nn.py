import time
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


def ttsm_split(file):
    dataset = pd.read_csv(file)
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.2, random_state=22)
    mean = train_dataset[["current_draw", "cell_voltage", "ambient_temp"]].mean()
    std = train_dataset[["current_draw", "cell_voltage", "ambient_temp"]].std()
    return mean, std, train_dataset, test_dataset



class BMS_Dataset(Dataset):
    def __init__(self, std, mean, dataset):
        raw_features = torch.tensor(
            dataset[["current_draw", "cell_voltage", "ambient_temp"]].values, 
            dtype=torch.float32
        )
        t_std = torch.tensor(std.values, dtype=torch.float32)
        t_mean = torch.tensor(mean.values, dtype=torch.float32)

        # Standard Z-Score normalization: (X - mu) / sigma
        self.features = (raw_features - t_mean) / (t_std + 1e-8)
        self.target = torch.tensor(dataset["safety_state"].values, dtype=torch.long)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        return self.features[index], self.target[index]


class Neural_Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3, 15),
            nn.ReLU(),
            nn.Linear(15, 3)
        )

    def forward(self, x):
        return self.network(x)


mean, std, train_set, test_set = ttsm_split("bms_data.csv")

train_dataset = BMS_Dataset(std, mean, train_set)
test_dataset = BMS_Dataset(std, mean, test_set)

train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

model = Neural_Network()
epochs = 300
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

# Training loop
model.train()
for epoch in range(epochs):
    epoch_loss = 0.0
    for features, target in train_loader:
        optimizer.zero_grad()
        pred = model(features)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    if epoch % 10 == 0:
        avg_loss = epoch_loss / len(train_loader)
        print("=" * 32)
        print(f"Epoch {epoch:03d} | Train Loss: {avg_loss:.4f}")
        print(f"Layer 2 Weights:\n{model.network[2].weight.data[:2]}")  # Display first 2 rows
        time.sleep(0.5)

# Evaluation loop
model.eval()
test_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for features, target in test_loader:
        pred = model(features)
        loss = loss_fn(pred, target)
        test_loss += loss.item()
        
        # Calculate accuracy across batches
        predicted_classes = torch.argmax(pred, dim=1)
        correct += (predicted_classes == target).sum().item()
        total += target.size(0)

avg_test_loss = test_loss / len(test_loader)
accuracy = (correct / total) * 100
print("=" * 32)
print(f"Test Loss: {avg_test_loss:.4f} | Accuracy: {accuracy:.2f}%")