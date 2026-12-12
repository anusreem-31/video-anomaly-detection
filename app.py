from fastapi import FastAPI
import torch
import torch.nn as nn

app = FastAPI()

# -------- BiLSTM Model Definition --------
class BiLSTMModel(nn.Module):
    def __init__(self, input_size=512, hidden_size=128):
        super(BiLSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, 
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return self.sigmoid(out)

# -------- Load Model --------
model = BiLSTMModel()
model.load_state_dict(torch.load("model.pth", map_location=torch.device("cpu")))
model.eval()

@app.get("/")
def home():
    return {"message": "Video Anomaly Detection API Running Successfully"}