import os
import torch
import numpy as np
import cv2
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1️⃣ BiLSTM Model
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

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out


# -----------------------------
# 2️⃣ Load trained model
# -----------------------------
model_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\model.pth"

model = BiLSTM()

model.load_state_dict(torch.load(model_path))

model.eval()

print("✅ BiLSTM model loaded")


# -----------------------------
# 3️⃣ Load features
# -----------------------------
features_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\features\features.npy"

features = np.load(features_path)

print("Features shape:", features.shape)


# -----------------------------
# 4️⃣ Normalize features
# -----------------------------
scaler = StandardScaler()

features_scaled = scaler.fit_transform(features)


# -----------------------------
# 5️⃣ Create sequences
# -----------------------------
sequence_length = 10

sequences = []

for i in range(len(features_scaled) - sequence_length):

    sequences.append(features_scaled[i:i+sequence_length])

sequences = np.array(sequences)

print("Total sequences:", sequences.shape)


# -----------------------------
# 6️⃣ Convert to tensor
# -----------------------------
X = torch.tensor(sequences, dtype=torch.float32)


# -----------------------------
# 7️⃣ Get anomaly scores
# -----------------------------
with torch.no_grad():

    outputs = model(X)

scores = outputs.numpy().flatten()


# -----------------------------
# 8️⃣ Z-score normalization
# -----------------------------
mean = np.mean(scores)

std = np.std(scores)

z_scores = (scores - mean) / std

threshold = 2

anomalies = []

for idx, z in enumerate(z_scores):
    if abs(z) > threshold:
        anomalies.append(idx)


# -----------------------------
# 9️⃣ Paths
# -----------------------------
frames_folder = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\frames"

output_folder = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\anomaly_frames"

os.makedirs(output_folder, exist_ok=True)


# -----------------------------
# 🔟 Detect anomalies
# -----------------------------
for idx, z in enumerate(z_scores):

    frame_path = os.path.join(frames_folder, f"frame_{idx:04d}.jpg")

    if not os.path.exists(frame_path):
        continue

    frame = cv2.imread(frame_path)

    if frame is None:
        continue


    if abs(z) > threshold:

        cv2.putText(
            frame,
            "FIGHT DETECTED",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        out_path = os.path.join(output_folder, f"frame_{idx:04d}.jpg")

        cv2.imwrite(out_path, frame)


    print(f"Frame {idx} | Z-score={z:.2f} | Anomaly={abs(z)>threshold}")


print("✅ Anomaly detection completed!")
np.save("final_anomalies.npy", anomalies)
print("Anomaly scores saved!")

if len(anomalies) > 0:
    os.system("python send_email.py")