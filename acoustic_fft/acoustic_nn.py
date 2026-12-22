import pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from nn_htop import Monitor, launch_tui

def ttsm_split(file):
    dataset = pd.read_csv(file)
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.2, random_state=22)
    cols = [f"freq_{i}" for i in range(50)]
    return train_dataset[cols].mean(), train_dataset[cols].std(), train_dataset, test_dataset

class fft_Dataset(Dataset):
    def __init__(self, df, mean, std):
        cols = [f"freq_{i}" for i in range(50)]
        raw = torch.tensor(df[cols].values, dtype=torch.float32)
        m = torch.tensor(mean.values, dtype=torch.float32)
        s = torch.tensor(std.values, dtype=torch.float32)
        self.features = (raw - m) / (s + 1e-8)
        self.target = torch.tensor(df["defect_type"].values, dtype=torch.long)
    def __len__(self): return len(self.target)
    def __getitem__(self, i): return self.features[i], self.target[i]

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(50,96),nn.ReLU(),nn.Linear(96,16),nn.ReLU(),nn.Linear(16,4))
    def forward(self,x): return self.model(x)

mean, std, train_df, test_df = ttsm_split("acoustic_fft.csv")
train_loader = DataLoader(dataset=fft_Dataset(train_df,mean,std), batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=fft_Dataset(test_df,mean,std), batch_size=64, shuffle=False)
model = NeuralNetwork()

# ----- CORRECT SIGNATURE: 0 args -----
def train_fn():
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(300):
        model.train()
        for f,t in train_loader:
            p = model(f)
            loss = loss_fn(p,t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

if __name__ == "__main__":
    with Monitor(model) as monitor:
        launch_tui(monitor, train_fn=train_fn) # train_fn takes no args

    # eval after q
    model.eval()
    correct=total=0
    with torch.no_grad():
        for f,t in test_loader:
            correct += (model(f).argmax(1)==t).sum().item()
            total+=t.size(0)
    print(f"Accuracy: {100*correct/total:.2f}%")


    torch.save(model.state_dict, "scaling_factors.pt")