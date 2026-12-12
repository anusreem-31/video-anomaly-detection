import cv2
from ultralytics import YOLO

# ==============================
# 1️⃣ Load YOLOv8 model
# ==============================
yolo_model = YOLO("yolov8n.pt")  # make sure yolov8n.pt is in PG_DEPLOYMENT folder

# ==============================
# 2️⃣ Load Video
# ==============================
video_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\yourvideo.MP4.mp4"  # replace with your video path
cap = cv2.VideoCapture(video_path)

frame_number = 0

# ==============================
# 3️⃣ Frame loop
# ==============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_number += 1

    # ==============================
    # 4️⃣ YOLOv8 Object Detection
    # ==============================
    results = yolo_model(frame)

    # ==============================
    # 5️⃣ Count Persons
    # ==============================
    person_count = 0
    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            if yolo_model.names[cls] == "person":
                person_count += 1

    # ==============================
    # 6️⃣ Print output
    # ==============================
    print(f"Frame {frame_number}: Persons detected = {person_count}")
        # ------------------------------
    # Step 2: BiLSTM anomaly + fight detection
    # ------------------------------
    anomaly_score = 0.8  # replace with actual BiLSTM prediction

    fight_alert = False
    if anomaly_score > 0.7 and person_count >= 2:
        fight_alert = True

    if fight_alert:
        # Console alert
        print(f"⚠ ALERT: Fight detected at frame {frame_number} | Persons: {person_count} | Anomaly Score: {anomaly_score}")

        # Screen alert on frame
        cv2.putText(frame, "⚠ FIGHT DETECTED!", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
            # 3️⃣ Display frame
    cv2.imshow("Fight Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Optional: Show frame with detected persons
    for r in results:
        frame = r.plot()  # YOLOv8 built-in plotting

    cv2.imshow("YOLO Person Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()