import smtplib
from email.mime.text import MIMEText

def send_email_alert():

    sender_email = "anusreem0531@gmail.com"
    receiver_email = "anusreem0531@gmail.com"
    password = "lbwjpekqfzgedtsi"

    subject = "Anomaly Detected Alert"
    body = "Anomaly detected in video surveillance system."

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = receiver_email

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587, timeout=30)
        server.starttls()
        server.login(sender_email, password)
        server.send_message(msg)
        server.quit()

        print("Email sent successfully!")

    except Exception as e:
        print("Email failed:", e)