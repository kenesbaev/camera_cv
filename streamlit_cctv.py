import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial import distance


LOG_FILE = "person_log.csv"
UPLOAD_PATH = "_runtime_uploaded_video.mp4"
DEFAULT_CONFIDENCE = 0.35
DEFAULT_NMS = 0.30


st.set_page_config(page_title="CCTV Person Counter", layout="wide")


@st.cache_resource
def load_yolo_model():
    weights_path = "yolov4.weights" if os.path.exists("yolov4.weights") else "yolov4-tiny.weights"
    cfg_path = "yolov4.cfg" if weights_path == "yolov4.weights" else "yolov4-tiny.cfg"

    net = cv2.dnn.readNet(weights_path, cfg_path)
    layer_names = net.getLayerNames()
    out_layers = [layer_names[int(i) - 1] for i in net.getUnconnectedOutLayers()]

    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]

    return net, out_layers, classes, Path(weights_path).name


def initialize_csv():
    try:
        with open(LOG_FILE, "x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Timestamp", "Person_ID", "Action"])
    except FileExistsError:
        pass


def reset_counter_state():
    st.session_state.entry_count = 0
    st.session_state.exit_count = 0
    st.session_state.tracked_objects = {}
    st.session_state.next_person_id = 0


def ensure_session_state():
    if "entry_count" not in st.session_state:
        reset_counter_state()
    if "live_running" not in st.session_state:
        st.session_state.live_running = False


def log_entry(person_id, action):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    with open(LOG_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, person_id, action])


def flatten_indexes(indexes):
    if indexes is None or len(indexes) == 0:
        return []
    return np.array(indexes).flatten().astype(int).tolist()


def detect_people(frame, confidence_threshold, nms_threshold):
    net, out_layers, classes, _ = load_yolo_model()
    height, width, _ = frame.shape

    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outputs = net.forward(out_layers)

    boxes = []
    confidences = []
    centroids = []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if confidence >= confidence_threshold and classes[class_id] == "person":
                center_x, center_y, box_width, box_height = (
                    detection[:4] * np.array([width, height, width, height])
                ).astype(int)
                x = int(center_x - box_width / 2)
                y = int(center_y - box_height / 2)

                boxes.append([x, y, int(box_width), int(box_height)])
                confidences.append(confidence)
                centroids.append((int(center_x), int(center_y)))

    kept_indexes = flatten_indexes(cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, nms_threshold))
    return [(boxes[i], confidences[i], centroids[i]) for i in kept_indexes]


def process_frame(frame, confidence_threshold, nms_threshold, line_position):
    height, width, _ = frame.shape
    line_x = int(width * line_position)
    detections = detect_people(frame, confidence_threshold, nms_threshold)
    next_tracked_objects = {}

    for box, confidence, (center_x, center_y) in detections:
        matched_id = None

        for obj_id, (prev_x, prev_y) in st.session_state.tracked_objects.items():
            if distance.euclidean((center_x, center_y), (prev_x, prev_y)) < 55:
                matched_id = obj_id
                break

        if matched_id is None:
            matched_id = st.session_state.next_person_id
            st.session_state.next_person_id += 1

        if matched_id in st.session_state.tracked_objects:
            prev_x, _ = st.session_state.tracked_objects[matched_id]

            if prev_x < line_x <= center_x:
                st.session_state.entry_count += 1
                log_entry(matched_id, "Entered")
            elif prev_x > line_x >= center_x:
                st.session_state.exit_count += 1
                log_entry(matched_id, "Exited")

        next_tracked_objects[matched_id] = (center_x, center_y)
        draw_detection(frame, box, confidence, matched_id)

    st.session_state.tracked_objects = next_tracked_objects

    cv2.line(frame, (line_x, 0), (line_x, height), (0, 255, 0), 2)
    cv2.putText(frame, f"Entered: {st.session_state.entry_count}", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Exited: {st.session_state.exit_count}", (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 80, 255), 2)

    return frame, len(detections)


def draw_detection(frame, box, confidence, person_id):
    x, y, width, height = box
    x = max(0, x)
    y = max(0, y)

    cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 0, 0), 2)
    cv2.circle(frame, (x + width // 2, y + height // 2), 4, (0, 255, 255), -1)
    cv2.putText(
        frame,
        f"ID {person_id} {confidence:.2f}",
        (x, max(20, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )


def parse_camera_source(source_type, camera_value, uploaded_video):
    if source_type == "Webcam":
        return int(camera_value) if str(camera_value).isdigit() else camera_value
    if source_type == "RTSP/HTTP stream":
        return camera_value.strip()
    if source_type == "Demo video":
        return "mallfoot.mp4"
    if uploaded_video is not None:
        with open(UPLOAD_PATH, "wb") as f:
            f.write(uploaded_video.read())
        return UPLOAD_PATH
    return None


def run_live_counter(source, confidence_threshold, nms_threshold, line_position, frame_stride):
    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
    if not cap.isOpened():
        st.error("Cannot open camera or video source.")
        st.session_state.live_running = False
        return

    video_slot = st.empty()
    status_slot = st.empty()
    metric_slots = [column.empty() for column in st.columns(4)]
    frame_number = 0
    last_time = time.perf_counter()
    fps = 0.0

    while st.session_state.live_running:
        ok, frame = cap.read()
        if not ok:
            status_slot.warning("Stream ended or no frame received.")
            break

        if frame.shape[1] > 960:
            scale = 960 / frame.shape[1]
            frame = cv2.resize(frame, (960, int(frame.shape[0] * scale)))

        frame_number += 1
        if frame_number % frame_stride != 0:
            continue

        annotated_frame, visible_people = process_frame(frame, confidence_threshold, nms_threshold, line_position)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1 / max(now - last_time, 0.001)) if fps else 1 / max(now - last_time, 0.001)
        last_time = now

        metric_slots[0].metric("Entered", st.session_state.entry_count)
        metric_slots[1].metric("Exited", st.session_state.exit_count)
        metric_slots[2].metric("Visible", visible_people)
        metric_slots[3].metric("FPS", f"{fps:.1f}")

        video_slot.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        status_slot.caption("Real-time counting is running. Click Stop, refresh the page, or stop the process to end it.")
        time.sleep(0.01)

    cap.release()
    st.session_state.live_running = False


initialize_csv()
ensure_session_state()
_, _, _, model_name = load_yolo_model()

st.title("CCTV Person Counter")
st.caption(f"Real-time mode using {model_name}")

with st.sidebar:
    st.header("Source")
    source_type = st.radio("Input", ["Webcam", "RTSP/HTTP stream", "Demo video", "Uploaded video"])
    camera_value = st.text_input("Camera index or stream URL", value="0")
    uploaded_video = st.file_uploader("Upload CCTV footage", type=["mp4", "avi", "mov"])

    st.header("Detection")
    confidence_threshold = st.slider("Confidence", 0.10, 0.90, DEFAULT_CONFIDENCE, 0.05)
    nms_threshold = st.slider("NMS", 0.10, 0.80, DEFAULT_NMS, 0.05)
    line_position = st.slider("Counting line", 0.10, 0.90, 0.50, 0.05)
    frame_stride = st.slider("Process every Nth frame", 1, 10, 1)

    start = st.button("Start real-time counting", type="primary", use_container_width=True)
    stop = st.button("Stop", use_container_width=True)
    reset = st.button("Reset counters", use_container_width=True)

if reset:
    reset_counter_state()
    st.session_state.live_running = False

if stop:
    st.session_state.live_running = False

if start:
    source = parse_camera_source(source_type, camera_value, uploaded_video)
    if source is None:
        st.warning("Choose a source first.")
    else:
        st.session_state.live_running = True
        run_live_counter(source, confidence_threshold, nms_threshold, line_position, frame_stride)

if not st.session_state.live_running:
    col1, col2, col3 = st.columns(3)
    col1.metric("Entered", st.session_state.entry_count)
    col2.metric("Exited", st.session_state.exit_count)
    col3.metric("Tracked now", len(st.session_state.tracked_objects))

if st.button("Show log data"):
    if os.path.exists(LOG_FILE):
        st.dataframe(pd.read_csv(LOG_FILE), use_container_width=True)

with open(LOG_FILE, "rb") as f:
    st.download_button("Download log data", f, file_name=LOG_FILE, mime="text/csv")
