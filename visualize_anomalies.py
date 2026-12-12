import os
import cv2
import numpy as np

# Load final anomaly indices
final_anomalies = np.load("final_anomalies.npy")

frames_folder = r"C:\Users\ELCOT\Desktop\PG PROJECT\frames"
output_folder = r"C:\Users\ELCOT\Desktop\PG PROJECT\anomaly_frames"

os.makedirs(output_folder, exist_ok=True)

frame_files = sorted(os.listdir(frames_folder))

for idx in final_anomalies:
    if idx < len(frame_files):
        frame_path = os.path.join(frames_folder, frame_files[idx])
        img = cv2.imread(frame_path)

        # Draw RED border
        cv2.rectangle(img, (0,0), (img.shape[1], img.shape[0]), (0,0,255), 10)

        cv2.imwrite(os.path.join(output_folder, frame_files[idx]), img)

print("✅ Anomaly frames saved!")