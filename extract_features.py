import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision import models, transforms
from PIL import Image

# -----------------------------
# 1️⃣ Load YOLO
# -----------------------------
yolo = YOLO("yolov8n.pt")

# -----------------------------
# 2️⃣ Load ResNet
# -----------------------------
resnet = models.resnet18(pretrained=True)
resnet.eval()
resnet = torch.nn.Sequential(*list(resnet.children())[:-1])  # remove last layer

# -----------------------------
# 3️⃣ Image transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# 4️⃣ Folders
# -----------------------------
frames_folder = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\frames"

# Correct path for features file
features_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\features.npy"

# -----------------------------
# 5️⃣ Extract features
# -----------------------------
all_features = []

for idx, file in enumerate(sorted(os.listdir(frames_folder))):

    if file.endswith(".jpg"):

        img_path = os.path.join(frames_folder, file)
        img = cv2.imread(img_path)

        # YOLO detection
        results = yolo(img)

        person_count = 0

        for obj_idx, box in enumerate(results[0].boxes.xyxy):

            cls_id = int(results[0].boxes.cls[obj_idx])

            if cls_id == 0:  # person class
                person_count += 1

            x1, y1, x2, y2 = map(int, box)

            cropped = img[y1:y2, x1:x2]

            if cropped.size == 0:
                continue

            pil_img = Image.fromarray(cropped)

            input_tensor = transform(pil_img).unsqueeze(0)

            with torch.no_grad():
                feature = resnet(input_tensor)

            feature = feature.squeeze().numpy()

            all_features.append(feature)

        print(f"Frame {idx}: Persons detected = {person_count}, Features extracted = {len(results[0].boxes.xyxy)}")

# -----------------------------
# 6️⃣ Save features
# -----------------------------
features_array = np.array(all_features)

np.save(features_path, features_array)

print(f"✅ Extracted {len(all_features)} object features")