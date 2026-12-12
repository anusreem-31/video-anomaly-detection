import cv2
import os

# Video path
video_path= r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\yourvideo.MP4.mp4"

# Folder to save frames
frames_folder = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\frames"
os.makedirs(frames_folder, exist_ok=True)  

# Load video
cap = cv2.VideoCapture(video_path)
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    # Save each frame as image
    cv2.imwrite(os.path.join(frames_folder, f"frame_{frame_count:04d}.jpg"), frame)
    frame_count += 1

cap.release()
print(f"Extracted {frame_count} frames in {frames_folder}")