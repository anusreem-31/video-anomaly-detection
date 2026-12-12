import os
from ultralytics import YOLO
import cv2
import numpy as np
import torch

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Folder paths
frames_folder = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\frames"
output_folder = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\detected_frames"
person_count_folder = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\person_count"

# Create folders if not exist
os.makedirs(output_folder, exist_ok=True)
os.makedirs(person_count_folder, exist_ok=True)

# Loop through all frames
for idx, file in enumerate(sorted(os.listdir(frames_folder))):
    if file.endswith(".jpg"):
        img_path = os.path.join(frames_folder, file)
        img = cv2.imread(img_path)

        # Run YOLO detection
        results = model(img)

        # Draw bounding boxes
        annotated_frame = results[0].plot()
        cv2.imwrite(os.path.join(output_folder, file), annotated_frame)

        # Count number of persons (YOLO class 0 = person)
        person_count = sum(int(cls) == 0 for cls in results[0].boxes.cls)

        # Save person count to .npy
        count_path = os.path.join(person_count_folder, f"person_{idx:04d}.npy")
        np.save(count_path, np.array([person_count]))

        # Optional: print per frame
        print(f"Frame {idx}: Persons detected = {person_count}")

print("✅ Object detection completed!")