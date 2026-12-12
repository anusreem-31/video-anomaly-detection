import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

features_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\features\features.npy"

features = np.load(features_path)

# convert to tensor
X = torch.tensor(features, dtype=torch.float32)

# reshape for LSTM
X = X.unsqueeze(1)  # (samples, sequence, features)

# -----------------------------
# 2️⃣ Dummy labels
# -----------------------------
# 0 = normal
# 1 = anomaly

y = torch.zeros(X.shape[0], 1)

# random anomaly labels for training demo
y[::10] = 1

# -----------------------------
# 3️⃣ BiLSTM Model
# -----------------------------
class BiLSTM(nn.Module):

    def __init__(self, input_size=512, hidden_size=128):
        super(BiLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_size * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        out = self.sigmoid(out)

        return out


model = BiLSTM()

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# 4️⃣ Training
# -----------------------------
epochs = 5

for epoch in range(epochs):

    outputs = model(X)

    loss = criterion(outputs, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# -----------------------------
# 5️⃣ Save model
# -----------------------------
torch.save(model.state_dict(), "model.pth")

print("✅ BiLSTM model trained and saved!")