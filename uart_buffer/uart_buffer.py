import pandas as pd 
import torch
import time
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


def ttsm_split(file):
    dataset = pd.read_csv(file)
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.2, random_state=22)
    sensor_cols = [f"sensor_{i}" for i in range(15)]
    mean = train_dataset[sensor_cols].mean()
    std = train_dataset[sensor_cols].std()
    return mean, std, train_dataset, test_dataset


class UART_Dataset(Dataset):
    def __init__(self, dataset, mean, std):
        sensor_cols = [f"sensor_{i}" for i in range(15)]
        raw_features = torch.tensor(dataset[sensor_cols].values, dtype=torch.float32)
        mean_tensor = torch.tensor(mean.values, dtype=torch.float32)
        std_tensor = torch.tensor(std.values, dtype=torch.float32)
        self.features = (raw_features - mean_tensor) / (std_tensor + 1e-8)
        self.target = torch.tensor(dataset["environment"].values, dtype=torch.long)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        return self.features[index], self.target[index]


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(15, 32),
            nn.ReLU(),
            nn.Linear(32, 4)
        )

    def forward(self, x):
        logits = self.model(x)
        return logits



mean, std, train_set, test_set = ttsm_split("uart_buffer/uart_buffer.csv")

train_dataset = UART_Dataset(train_set, mean, std)
test_dataset = UART_Dataset(test_set, mean, std)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=True)

uart_model = NeuralNetwork()

optimizer =  torch.optim.Adam(uart_model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss() 
train_epochs = 300

uart_model.train()


for epoch in range(train_epochs):
    for features, target in train_loader:
        pred = uart_model(features)
        loss = loss_fn(pred, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if(epoch % 10 == 0):
        print(f"test epoch {epoch}: loss = {loss.item()}, weights = {uart_model.model[0].weight.data}")
        time.sleep(2) 

uart_model.eval()

with torch.no_grad():
    for features, target in test_loader:
        pred = uart_model(features)
        loss = loss_fn(pred, target)
    print(f"test epoch loss = {loss.item()}")



