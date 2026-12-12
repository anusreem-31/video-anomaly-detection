import streamlit as st
from PIL import Image
import numpy as np
import os
from send_email import send_email_alert
from playsound import playsound

st.set_page_config(page_title="Video Anomaly Detection", layout="centered")

st.title("🎥 Video Anomaly Detection System")
st.write("PG Project Demo")

# Initialize session state
if "alert_sent" not in st.session_state:
    st.session_state.alert_sent = False

# 🎬 Video Path
video_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\yourvideo.MP4.mp4"

# 🔔 Alarm Path
alarm_path = r"C:\Users\ELCOT\Desktop\PG_DEPLOYMENT\alarm.mp3"

# 📂 Anomaly File
anomaly_file = "final_anomalies.npy"

# Check video exists
if os.path.exists(video_path):

    st.video(video_path)

    # Check anomaly file
    if os.path.exists(anomaly_file):

        anomalies = np.load(anomaly_file)

        st.subheader("⚠ Detected Anomaly Frames")

        if len(anomalies) > 0:

            # Send alert only once
            if not st.session_state.alert_sent:
                try:
                    send_email_alert()
                except Exception as e:
                    st.warning(f"Email failed: {e}")

                # Play sound safely
                try:
                    if os.path.exists(alarm_path):
                        playsound(alarm_path)
                except Exception as e:
                    st.warning(f"Sound error: {e}")

                st.session_state.alert_sent = True

            st.error("🚨 Abnormal Activity Detected!")

            # Show anomaly frames
            for idx in anomalies[:10]:
                frame_path = f"frames/frame_{int(idx):04d}.jpg"

                if os.path.exists(frame_path):
                    image = Image.open(frame_path)
                    st.image(image, caption=f"Frame {int(idx)} - Anomaly")

        else:
            st.success("✅ No anomalies detected")

    else:
        st.warning("⚠ No anomaly data found. Run detection scripts first.")

else:
    st.error("❌ Video file not found! Check the path.")