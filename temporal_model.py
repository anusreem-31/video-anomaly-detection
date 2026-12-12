import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import os

# -----------------------------
# 1️⃣ Load features
# -----------------------------
features_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\features\features.npy"

features = np.load(features_path)

print("Features shape:", features.shape)

# -----------------------------
# 2️⃣ Normalize features
# -----------------------------
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# -----------------------------
# 3️⃣ Create sequences
# -----------------------------
sequence_length = 10
sequences = []

for i in range(len(features_scaled) - sequence_length):
    sequences.append(features_scaled[i:i+sequence_length])

sequences = np.array(sequences)

print("Total sequences:", sequences.shape)

# -----------------------------
# 4️⃣ BiLSTM Model
# -----------------------------
class BiLSTM(nn.Module):

    def __init__(self, input_dim, hidden_dim):

        super(BiLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_dim*2, 1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        out = self.sigmoid(out)

        return out


# -----------------------------
# 5️⃣ Create model
# -----------------------------
input_dim = sequences.shape[2]
hidden_dim = 128

model = BiLSTM(input_dim, hidden_dim)

# -----------------------------
# 6️⃣ Convert to tensor
# -----------------------------
X = torch.tensor(sequences, dtype=torch.float32)

# -----------------------------
# 7️⃣ Forward pass
# -----------------------------
with torch.no_grad():

    outputs = model(X)

print("BiLSTM output shape:", outputs.shape)

# -----------------------------
# 8️⃣ Convert to anomaly score
# -----------------------------
temporal_scores = outputs.numpy().flatten()

mean = np.mean(temporal_scores)

std = np.std(temporal_scores)

z_scores = (temporal_scores - mean) / std

# threshold
anomalies = np.where(np.abs(z_scores) > 2)[0]

print("Detected temporal anomalies:", len(anomalies))

# -----------------------------
# 9️⃣ Save anomalies
# -----------------------------
np.save("temporal_anomalies.npy", anomalies)

# -----------------------------
# 🔟 Save model
# -----------------------------
model_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\model.pth"

torch.save(model.state_dict(), model_path)

print("✅ Model saved successfully")