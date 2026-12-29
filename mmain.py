
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import math
import time
import threading
from pathlib import Path
from datetime import datetime

try:
    import winsound
except ImportError:
    winsound = None


# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).parent
VIDEO_DIR = BASE_DIR / "videos"
MODEL_PATH = BASE_DIR / "assets" / "face_landmarker.task"

VIDEO_DIR.mkdir(exist_ok=True)

EYE_THRESHOLD = 0.20
DROWSY_TIME = 1.0
HEAD_DROWSY_TIME = 1.5

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1)
], dtype=np.float64)


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="DriveSafe AI",
    page_icon="🚗",
    layout="wide"
)


# ---------------- GUI DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #EEF0FF;
    color: #252544;
}

[data-testid="stSidebar"] {
    background-color: #E2E2FF;
}

.block-container {
    max-width: 1600px;
    padding-top: 1.5rem;
}

.hero {
    background: linear-gradient(110deg,#514BD7,#7770FF);
    padding: 22px;
    border-radius: 16px;
    color: white;
    margin-bottom: 20px;
}

.hero h1 {
    color: white;
    font-size: 30px;
    margin: 0;
}

.hero p {
    color: #F1F0FF;
    margin-top: 5px;
}

.section-title {
    font-size: 18px;
    font-weight: 750;
    color: #39358E;
    margin-bottom: 12px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #D1D0F1;
    border-top: 4px solid #6962E8;
    border-radius: 13px;
    padding: 15px;
    min-height: 100px;
}

.stButton > button {
    background: #5B55DF;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 650;
}

.stButton > button:hover {
    background: #403AB8;
    color: white;
}

.safe-box {
    background: #B9F0D9;
    color: #155B43;
    padding: 15px;
    text-align: center;
    border-radius: 12px;
    font-weight: bold;
}

.warning-box {
    background: #FFF0C7;
    color: #805600;
    padding: 15px;
    text-align: center;
    border-radius: 12px;
    font-weight: bold;
}

.danger-box {
    background: #FFD9D9;
    color: #9D2424;
    padding: 15px;
    text-align: center;
    border-radius: 12px;
    font-weight: bold;
}

.info-box {
    background: #E3E9FF;
    color: #384A8A;
    padding: 15px;
    text-align: center;
    border-radius: 12px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ---------------- ALARM CONTROLLER ----------------

class AlarmController:

    def __init__(self):
        self.active = threading.Event()
        self.thread = threading.Thread(
            target=self.alarm_loop,
            daemon=True
        )
        self.thread.start()

    def alarm_loop(self):
        while True:
            self.active.wait()

            while self.active.is_set():
                if winsound:
                    try:
                        winsound.Beep(1000, 350)

                        if self.active.is_set():
                            time.sleep(0.12)

                        if self.active.is_set():
                            winsound.Beep(1300, 350)

                    except Exception:
                        self.active.clear()
                else:
                    time.sleep(0.7)

    def start(self):
        self.active.set()

    def stop(self):
        self.active.clear()


@st.cache_resource
def get_alarm():
    return AlarmController()


alarm = get_alarm()


def start_alarm(enabled):
    if enabled:
        alarm.start()


def stop_alarm():
    alarm.stop()


# ---------------- FACE DETECTOR ----------------

def create_detector():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "face_landmarker.task missing in assets folder"
        )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1
    )

    return mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    )


# ---------------- EAR CALCULATION ----------------

def distance(a, b):
    return math.sqrt(
        (a.x - b.x)**2 +
        (a.y - b.y)**2
    )


def calculate_ear(landmarks, eye):

    p1, p2, p3, p4, p5, p6 = [
        landmarks[i] for i in eye
    ]

    horizontal = distance(p1, p4)

    if horizontal == 0:
        return 0

    vertical1 = distance(p2, p6)
    vertical2 = distance(p3, p5)

    return (vertical1 + vertical2) / (2 * horizontal)


# ---------------- HEAD POSE DETECTION ----------------

def estimate_head_pose(landmarks, frame):

    height, width = frame.shape[:2]

    image_points = np.array([
        (landmarks[i].x * width,
         landmarks[i].y * height)
        for i in POSE_LANDMARKS
    ], dtype=np.float64)

    focal = width

    camera_matrix = np.array([
        [focal, 0, width / 2],
        [0, focal, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1))

    success, rotation, translation = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return "Unknown", 0.0, 0.0, 0.0

    rotation_matrix, _ = cv2.Rodrigues(rotation)
    angles = cv2.RQDecomp3x3(rotation_matrix)[0]

    pitch, yaw, roll = map(float, angles)

    if pitch > 15:
        position = "Head Down"
    elif pitch < -15:
        position = "Head Up"
    elif yaw > 18:
        position = "Turned Right"
    elif yaw < -18:
        position = "Turned Left"
    else:
        position = "Straight"

    return position, pitch, yaw, roll


# ---------------- FRAME PROCESSING ----------------

def process_frame(frame, detector, timestamp, overlay):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect_for_video(image, timestamp)

    found = bool(result.face_landmarks)

    ear = 0.0
    pose = "Face Not Detected"
    pitch = yaw = roll = 0.0

    if found:

        landmarks = result.face_landmarks[0]

        left = calculate_ear(landmarks, LEFT_EYE)
        right = calculate_ear(landmarks, RIGHT_EYE)

        ear = (left + right) / 2

        pose, pitch, yaw, roll = estimate_head_pose(
            landmarks, frame
        )

        if overlay:

            height, width = frame.shape[:2]

            for index in LEFT_EYE + RIGHT_EYE + POSE_LANDMARKS:

                point = landmarks[index]

                x = int(point.x * width)
                y = int(point.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    3,
                    (255, 190, 0),
                    -1
                )

            cv2.putText(
                frame,
                f"EAR: {ear:.3f} | {pose}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (40, 220, 90),
                2
            )

    return frame, found, ear, pose, pitch, yaw, roll


# ---------------- SESSION DATA ----------------

def new_session():

    return {
        "started": time.monotonic(),
        "eye_since": None,
        "head_since": None,
        "eye_alert_active": False,
        "head_alert_active": False,
        "eye_alerts": 0,
        "head_alerts": 0,
        "blinks": 0,
        "status": "NORMAL",
        "events": [],
        "history": []
    }


def log_event(session, event, duration):

    session["events"].append({
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Event": event,
        "Duration": round(duration, 2)
    })


# ---------------- UPDATE DETECTION ----------------

def update_detection(
    session,
    found,
    ear,
    pose,
    alarm_enabled
):

    now = time.monotonic()

    if not found:

        session["eye_since"] = None
        session["head_since"] = None
        session["eye_alert_active"] = False
        session["head_alert_active"] = False
        session["status"] = "FACE NOT DETECTED"

        stop_alarm()
        return session

    eye_closed = ear < EYE_THRESHOLD
    head_down = pose == "Head Down"

    eye_duration = 0
    head_duration = 0

    if eye_closed:

        if session["eye_since"] is None:
            session["eye_since"] = now

        eye_duration = now - session["eye_since"]

        if (
            eye_duration >= DROWSY_TIME
            and not session["eye_alert_active"]
        ):

            session["eye_alerts"] += 1
            session["eye_alert_active"] = True

            log_event(
                session,
                "Drowsiness - Eyes Closed",
                eye_duration
            )

    else:

        if session["eye_since"] is not None:

            duration = now - session["eye_since"]

            if 0.08 <= duration <= 0.60:
                session["blinks"] += 1

        session["eye_since"] = None
        session["eye_alert_active"] = False

    if head_down:

        if session["head_since"] is None:
            session["head_since"] = now

        head_duration = now - session["head_since"]

        if (
            head_duration >= HEAD_DROWSY_TIME
            and not session["head_alert_active"]
        ):

            session["head_alerts"] += 1
            session["head_alert_active"] = True

            log_event(
                session,
                "Head Down",
                head_duration
            )

    else:

        session["head_since"] = None
        session["head_alert_active"] = False

    if (
        eye_duration >= DROWSY_TIME
        or head_duration >= HEAD_DROWSY_TIME
    ):

        session["status"] = "DROWSINESS DETECTED"
        start_alarm(alarm_enabled)

    elif eye_closed or head_down:

        session["status"] = "WARNING"
        stop_alarm()

    else:

        session["status"] = "NORMAL"
        stop_alarm()

    session["history"].append({
        "Time": round(now - session["started"], 1),
        "Eye Ratio": round(ear, 3),
        "Threshold": EYE_THRESHOLD
    })

    if len(session["history"]) > 300:
        session["history"] = session["history"][-300:]

    return session


# ---------------- STATUS DISPLAY ----------------

def show_status(target, status):

    if status == "NORMAL":
        target.markdown(
            '<div class="safe-box">NORMAL - DRIVER ALERT</div>',
            unsafe_allow_html=True
        )

    elif status == "WARNING":
        target.markdown(
            '<div class="warning-box">WARNING - CHECK DRIVER</div>',
            unsafe_allow_html=True
        )

    elif status == "DROWSINESS DETECTED":
        target.markdown(
            '<div class="danger-box">DROWSINESS DETECTED</div>',
            unsafe_allow_html=True
        )

    else:
        target.markdown(
            '<div class="info-box">FACE NOT DETECTED</div>',
            unsafe_allow_html=True
        )


# ---------------- DASHBOARD UPDATE ----------------

def update_dashboard(ui, session, ear, pose, roll):

    elapsed = int(time.monotonic() - session["started"])
    minutes, seconds = divmod(elapsed, 60)

    # Update existing fixed metric placeholders
    ui.session.metric(
        "Session Time",
        f"{minutes:02d}:{seconds:02d}"
    )

    ui.eye_alerts.metric("Eye Alerts", session["eye_alerts"])
    ui.head_alerts.metric("Head Alerts", session["head_alerts"])
    ui.blinks.metric("Blinks", session["blinks"])

    total = session["eye_alerts"] + session["head_alerts"]

    risk = (
        "Low" if total == 0
        else "Medium" if total < 4
        else "High"
    )

    ui.risk.metric("Risk Level", risk)

    show_status(ui.status, session["status"])

    ui.eye_ratio.metric("Eye Ratio", f"{ear:.3f}")

    eye_time = 0

    if session["eye_since"] is not None:
        eye_time = time.monotonic() - session["eye_since"]

    ui.eye_time.metric("Eyes Closed For", f"{eye_time:.1f} sec")
    ui.head_position.metric("Head Position", pose)
    ui.head_tilt.metric("Head Tilt", f"{roll:.0f}°")

    ui.progress.progress(
        min(eye_time / DROWSY_TIME, 1.0),
        text="Eye Closure Timer"
    )

# ---------------- MAIN INTERFACE ----------------

def build_interface():

    st.markdown("""
    <div class="hero">
        <h1>DriveSafe AI</h1>
        <p>Intelligent Driver Drowsiness Detection System</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:

        st.markdown("## Control Panel")

        mode = st.radio(
            "Monitoring Mode",
            ["Upload Video", "Live Webcam"]
        )

        overlay = st.toggle(
            "Eye Detection Overlay",
            value=True
        )

        alarm_enabled = st.toggle(
            "Alarm Sound",
            value=True
        )

        st.divider()

        st.markdown("## Detection Rules")
        st.write(f"Eye Closure: {DROWSY_TIME} seconds")
        st.write(f"Head Down: {HEAD_DROWSY_TIME} seconds")
        st.caption("Keep your face visible to the camera.")

    uploaded = None
    selected_path = None
    video_label = "Laptop Camera"

    if mode == "Upload Video":

        st.markdown("### Select Driving Video")

        folder_videos = sorted([
            p.name for p in VIDEO_DIR.iterdir()
            if p.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]
        ])

        if folder_videos:

            selected_name = st.selectbox(
                "Choose video from project folder",
                folder_videos
            )

            selected_path = VIDEO_DIR / selected_name

        else:
            st.warning("No video found in your videos folder.")

        uploaded = st.file_uploader(
            "Or upload another video",
            type=["mp4", "avi", "mov", "mkv"]
        )

        if uploaded is not None:
            video_label = uploaded.name

        elif selected_path is not None:
            video_label = selected_path.name

    st.divider()

    # FIXED METRIC PLACEHOLDERS
    # These are created only once, then updated in place.

    m1, m2, m3, m4, m5 = st.columns(5)

    ui = type("UI", (), {})()

    ui.session = m1.empty()
    ui.eye_alerts = m2.empty()
    ui.head_alerts = m3.empty()
    ui.blinks = m4.empty()
    ui.risk = m5.empty()

    ui.session.metric("Session Time", "00:00")
    ui.eye_alerts.metric("Eye Alerts", 0)
    ui.head_alerts.metric("Head Alerts", 0)
    ui.blinks.metric("Blinks", 0)
    ui.risk.metric("Risk Level", "Low")

    st.divider()

    # MONITORING AND STATISTICS

    video_col, stats_col = st.columns([1.65, 1])

    with video_col:

        st.markdown(
            '<div class="section-title">Monitoring Screen</div>',
            unsafe_allow_html=True
        )

        st.caption(video_label)

        ui.video = st.empty()

        if mode == "Upload Video":

            ui.start = st.button(
                "Start Video Detection",
                type="primary",
                use_container_width=True,
                disabled=(
                    selected_path is None and uploaded is None
                )
            )

        else:

            ui.start = st.button(
                "Start Live Monitoring",
                type="primary",
                use_container_width=True
            )

        ui.message = st.empty()

    with stats_col:

        st.markdown(
            '<div class="section-title">Live Detection Statistics</div>',
            unsafe_allow_html=True
        )

        ui.status = st.empty()

        a, b = st.columns(2)
        c, d = st.columns(2)

        ui.eye_ratio = a.empty()
        ui.eye_time = b.empty()
        ui.head_position = c.empty()
        ui.head_tilt = d.empty()

        ui.progress = st.empty()

    st.divider()

    # GRAPH AND ALERT HISTORY

    graph_col, history_col = st.columns([1.5, 1])

    with graph_col:

        st.markdown(
            '<div class="section-title">Eye Ratio Over Time</div>',
            unsafe_allow_html=True
        )

        ui.graph = st.empty()

    with history_col:

        st.markdown(
            '<div class="section-title">Alert History</div>',
            unsafe_allow_html=True
        )

        ui.history = st.empty()

    ui.download = st.empty()

    return (
        mode,
        overlay,
        alarm_enabled,
        selected_path,
        uploaded,
        ui
    )


# ---------------- VIDEO PROCESSING ----------------

def run_detection(
    source,
    overlay,
    alarm_enabled,
    ui,
    webcam=False
):

    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        st.error("Unable to open selected video or camera.")
        return

    detector = None
    session = new_session()

    frame_number = 0
    last_timestamp = -1

    try:

        detector = create_detector()

        fps = capture.get(cv2.CAP_PROP_FPS)

        if not fps or fps <= 0 or webcam:
            fps = 25

        while True:

            success, frame = capture.read()

            if not success:
                break

            if webcam:
                timestamp = int(time.monotonic() * 1000)
            else:
                timestamp = int(frame_number * 1000 / fps)

            timestamp = max(timestamp, last_timestamp + 1)
            last_timestamp = timestamp

            (
                frame,
                found,
                ear,
                pose,
                pitch,
                yaw,
                roll
            ) = process_frame(
                frame,
                detector,
                timestamp,
                overlay
            )

            session = update_detection(
                session,
                found,
                ear,
                pose,
                alarm_enabled
            )

            update_dashboard(
                ui,
                session,
                ear,
                pose,
                roll
            )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            ui.video.image(
                rgb,
                channels="RGB",
                use_container_width=True
            )

            # UPDATE GRAPH IN THE SAME PLACE

            if session["history"]:

                graph_data = pd.DataFrame(
                    session["history"]
                ).set_index("Time")

                ui.graph.line_chart(
                    graph_data[["Eye Ratio", "Threshold"]],
                    height=260
                )

            # UPDATE ALERT HISTORY IN THE SAME PLACE

            if session["events"]:

                ui.history.dataframe(
                    pd.DataFrame(session["events"]),
                    use_container_width=True,
                    hide_index=True,
                    height=230
                )

            else:

                ui.history.info("No alerts recorded yet.")

            frame_number += 1

            if not webcam:
                time.sleep(1 / fps)

        ui.message.success("Video analysis completed!")

    except Exception as error:

        st.error(f"Detection error: {error}")

    finally:

        stop_alarm()
        capture.release()

        if detector is not None:
            detector.close()

    # CSV REPORT

    if session["events"]:

        report = pd.DataFrame(session["events"])

        ui.download.download_button(
            "Download CSV Report",
            report.to_csv(index=False).encode("utf-8"),
            file_name="DriveSafe_AI_Report.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        ui.message.info("No drowsiness alerts detected.")


# ---------------- START APPLICATION ----------------

(
    mode,
    overlay,
    alarm_enabled,
    selected_path,
    uploaded,
    ui
) = build_interface()

if ui.start:

    temporary_path = None

    try:

        if mode == "Upload Video":

            if uploaded is not None:

                suffix = Path(uploaded.name).suffix or ".mp4"

                temporary_path = (
                    BASE_DIR / ("temporary_upload" + suffix)
                )

                temporary_path.write_bytes(uploaded.getvalue())

                run_detection(
                    str(temporary_path),
                    overlay,
                    alarm_enabled,
                    ui
                )

            elif selected_path is not None:

                run_detection(
                    str(selected_path),
                    overlay,
                    alarm_enabled,
                    ui
                )

        elif mode == "Live Webcam":

            run_detection(
                0,
                overlay,
                alarm_enabled,
                ui,
                webcam=True
            )

    finally:

        stop_alarm()

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink(missing_ok=True)


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>DriveSafe AI | Driver Safety Through Computer Vision</center>",
    unsafe_allow_html=True
)