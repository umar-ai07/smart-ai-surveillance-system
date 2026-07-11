import smtplib
import ssl
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from datetime import datetime

# Email configuration
SENDER_EMAIL = "your_email@gmail.com"
SENDER_PASSWORD = "your_app_password"
RECEIVER_EMAIL = "admin_email@gmail.com"

# Alert cooldown in seconds — avoid spam
ALERT_COOLDOWN = 30
last_alert_time = {}

def send_email_alert(threat_type, confidence, snapshot_path=None):
    """Send email alert when threat is detected"""

    # Check cooldown
    current_time = datetime.now()
    if threat_type in last_alert_time:
        elapsed = (current_time - last_alert_time[threat_type]).seconds
        if elapsed < ALERT_COOLDOWN:
            print(f"[COOLDOWN] Alert suppressed for {threat_type} ({elapsed}s ago)")
            return False

    try:
        # Create email message
        message = MIMEMultipart("alternative")
        message["Subject"] = f"[ALERT] {threat_type.upper()} Detected - Smart Surveillance"
        message["From"] = SENDER_EMAIL
        message["To"] = RECEIVER_EMAIL

        # Email body
        timestamp = current_time.strftime("%Y-%m-%d %H:%M:%S")
        body = f"""
SMART SURVEILLANCE SYSTEM ALERT
Threat Type  : {threat_type.upper()}
Confidence   : {confidence:.2f}%
Timestamp    : {timestamp}
Status       : IMMEDIATE ACTION REQUIRED
This is an automated alert from Smart AI Surveillance System.
        """

        message.attach(MIMEText(body, "plain"))

        # Attach snapshot if available
        if snapshot_path and os.path.exists(snapshot_path):
            with open(snapshot_path, "rb") as img_file:
                image = MIMEImage(img_file.read())
                image.add_header("Content-Disposition",
                                "attachment",
                                filename=os.path.basename(snapshot_path))
                message.attach(image)

        # Send email via Gmail SMTP
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, message.as_string())

        last_alert_time[threat_type] = current_time
        print(f"[EMAIL SENT] {threat_type} alert sent at {timestamp}")
        return True

    except Exception as e:
        print(f"[ERROR] Email failed: {e}")
        return False