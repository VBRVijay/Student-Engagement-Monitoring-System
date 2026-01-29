from flask import Flask, render_template, Response
import cv2
import numpy as np

app = Flask(__name__)

# ---------------------------------
# Haar Cascades
# ---------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# ---------------------------------
# Load Reference Face
# ---------------------------------
known_face = cv2.imread("known_face.jpeg", cv2.IMREAD_GRAYSCALE)
if known_face is None:
    raise ValueError("known_face.jpeg not found")

known_face = cv2.resize(known_face, (200, 200))

# ---------------------------------
# Camera Setup
# ---------------------------------
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ---------------------------------
# Tracking Variables
# ---------------------------------
total_frames = 0
face_visible_frames = 0
prev_face_center = None

# ---------------------------------
# Transparent Panel
# ---------------------------------
def draw_panel(frame, x1, y1, x2, y2, alpha=0.4):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

# ---------------------------------
# Video Generator
# ---------------------------------
def generate_frames():
    global total_frames, face_visible_frames, prev_face_center

    while True:
        success, frame = camera.read()
        if not success:
            break

        total_frames += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        eye_score = 0
        head_score = 0
        face_match_status = "NO FACE"
        panel_side = "right"

        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            face_visible_frames += 1

            # Draw face box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # ---------------- AUTO PANEL POSITION ----------------
            face_center_x = x + w // 2
            frame_center_x = frame.shape[1] // 2
            panel_side = "right" if face_center_x < frame_center_x else "left"

            # ---------------- ANTI-SPOOF: FACE SIZE ----------------
            face_area = w * h
            frame_area = frame.shape[0] * frame.shape[1]
            if face_area < 0.05 * frame_area:
                face_match_status = "SPOOF (PHOTO)"
            else:
                # ---------------- ANTI-SPOOF: TEXTURE ----------------
                detected_face = gray[y:y+h, x:x+w]
                texture_variance = np.var(detected_face)

                if texture_variance < 150:
                    face_match_status = "SPOOF (SCREEN)"
                else:
                    # ---------------- EYE DETECTION ----------------
                    roi_gray = gray[y:y + h // 2, x:x + w]
                    eyes = eye_cascade.detectMultiScale(roi_gray, 1.3, 5)

                    eye_score = 100 if len(eyes) >= 1 else 0

                    for (ex, ey, ew, eh) in eyes:
                        cv2.rectangle(frame,
                                      (x + ex, y + ey),
                                      (x + ex + ew, y + ey + eh),
                                      (255, 0, 0), 2)

                    # ---------------- HEAD STABILITY ----------------
                    face_center = (x + w // 2, y + h // 2)
                    if prev_face_center:
                        movement = np.linalg.norm(
                            np.array(face_center) - np.array(prev_face_center)
                        )
                        head_score = int(np.clip(100 - movement, 0, 100))
                    else:
                        head_score = 100
                    prev_face_center = face_center

                    # ---------------- FACE MATCHING ----------------
                    try:
                        resized_face = cv2.resize(detected_face, (200, 200))
                        diff = cv2.absdiff(known_face, resized_face)
                        similarity = int(np.mean(diff))

                        if similarity < 60:
                            face_match_status = "AUTHORIZED USER"
                        else:
                            face_match_status = "UNAUTHORIZED USER"
                    except:
                        face_match_status = "MATCH ERROR"

        # ---------------- SCORES ----------------
        face_score = int((face_visible_frames / max(1, total_frames)) * 100)
        overall = int((face_score + eye_score + head_score) / 3)
        attention_status = "ATTENTIVE" if overall >= 70 and face_match_status == "AUTHORIZED USER" else "NOT ATTENTIVE"

        # ---------------- PANEL LAYOUT ----------------
        panel_width = 440
        panel_height = 320
        padding = 20

        x1 = frame.shape[1] - panel_width - padding if panel_side == "right" else padding
        y1 = padding
        x2 = x1 + panel_width
        y2 = y1 + panel_height

        draw_panel(frame, x1, y1, x2, y2)

        # ---------------- PANEL TEXT ----------------
        cv2.putText(frame, "Student Engagement Report",
                    (x1 + 15, y1 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.putText(frame, f"Face Presence: {face_score}%",
                    (x1 + 15, y1 + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f"Eye Activity: {eye_score}%",
                    (x1 + 15, y1 + 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f"Head Stability: {head_score}%",
                    (x1 + 15, y1 + 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, f"Overall Attention: {overall}%",
                    (x1 + 15, y1 + 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        cv2.putText(frame, f"Status: {attention_status}",
                    (x1 + 15, y1 + 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        color = (0, 255, 0) if "AUTHORIZED" in face_match_status else (0, 0, 255)
        cv2.putText(frame, f"Identity: {face_match_status}",
                    (x1 + 15, y1 + 285),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # ---------------- STREAM ----------------
        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

# ---------------------------------
# Routes
# ---------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# ---------------------------------
# Run App
# ---------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

