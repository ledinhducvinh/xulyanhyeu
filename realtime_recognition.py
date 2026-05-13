import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
from ultralytics import YOLO
from insightface.app import FaceAnalysis
import time
import pyttsx3
import threading
from collections import Counter, deque
import pyrealsense2 as rs
import queue
import warnings

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"insightface\.utils\.transform"
)

# =========================
# TTS
# =========================
def speak(text):
    def run():
        engine = pyttsx3.init()
        engine.setProperty('rate', 120)
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()

WELCOME_MESSAGE = "Welcome customer"
PACKAGE_MESSAGE = "Please take your package"

# =========================
# TIMER / STAGE
# =========================
person_timer = {}
person_stage = {}
STAGE1_TIME  = 3
STAGE3_TIME  = 9

# =========================
# LOAD EMBEDDINGS
# =========================
embeddings = np.load("embeddings.npy").astype(np.float32)
names      = np.load("names.npy")
norms      = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings = embeddings / np.where(norms == 0, 1, norms)

# =========================
# YOLO
# =========================
OV_PATH  = "model_openvino_model/"
detector = YOLO(OV_PATH if os.path.exists(OV_PATH) else "model.pt")
print(f"YOLO loaded: {'OpenVINO' if os.path.exists(OV_PATH) else 'PyTorch'}")

# =========================
# INSIGHTFACE
# =========================
NUM_WORKERS = 2  # ← tăng lên 3 nếu CPU nhiều core

def make_face_app():
    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=(320, 320))  # ← tăng từ 160→320, detect tốt hơn
    return app

# Pool of face apps cho multi-thread
face_app_pool = [make_face_app() for _ in range(NUM_WORKERS)]

# =========================
# CONFIG
# =========================
CONF_TH        = 0.45
IOU_TH         = 0.45
RECOG_TH       = 0.43
RECOG_INTERVAL = 3
BOX_PADDING    = 0.28
SCALE          = 0.85
MIN_FACE_DIM   = 55
MIN_BLUR_SCORE = 45.0
DIST_MIN       = 0.1
DIST_MAX       = 1.6
TRACK_MAX_AGE  = 20
TRACK_IOU_TH   = 0.20
TRACK_DIST_TH  = 90
MAX_QUEUE_SIZE = 12
VOTE_SIZE      = 9

# =========================
# BRIGHTNESS CONFIG
# =========================
CLAHE_CLIP   = 2.2
CLAHE_GRID   = (8, 8)
GAMMA        = 0.8

def build_gamma_lut(gamma):
    inv   = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255
                      for i in range(256)], dtype=np.uint8)
    return table

GAMMA_LUT = build_gamma_lut(GAMMA)

# Pre-build CLAHE một lần duy nhất, dùng lại — tránh tạo mới mỗi frame
CLAHE_ENHANCE  = cv2.createCLAHE(CLAHE_CLIP, CLAHE_GRID)
CLAHE_FACE     = cv2.createCLAHE(3.0, (8, 8))

def enhance_frame(frame):
    bright = cv2.LUT(frame, GAMMA_LUT)
    lab    = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l      = CLAHE_ENHANCE.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

# =========================
# ASYNC RECOGNITION — MULTI WORKER
# =========================
frame_count  = 0
face_history = {}

recog_queue  = queue.Queue(maxsize=MAX_QUEUE_SIZE)
result_store = {}
result_lock  = threading.Lock()
pending_keys = set()
pending_lock = threading.Lock()

def recognition_worker(worker_id):
    face_app = face_app_pool[worker_id]
    while True:
        item = recog_queue.get()
        if item is None:
            break
        key, face_bgr = item
        try:
            faces = face_app.get(face_bgr)
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
                emb  = face.embedding.astype(np.float32)
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb  /= norm
                    sims  = embeddings @ emb
                    idx   = int(np.argmax(sims))
                    result = (names[idx], float(sims[idx])) if sims[idx] >= RECOG_TH \
                             else ("Unknown", float(sims[idx]))
                else:
                    result = ("Unknown", 0.0)
            else:
                result = ("Unknown", 0.0)
        except Exception:
            result = ("Unknown", 0.0)

        with result_lock:
            result_store[key] = (*result, time.time())
        with pending_lock:
            pending_keys.discard(key)
        recog_queue.task_done()

# Spawn nhiều worker
workers = []
for i in range(NUM_WORKERS):
    t = threading.Thread(target=recognition_worker, args=(i,), daemon=True)
    t.start()
    workers.append(t)

# =========================
# HELPERS
# =========================
def normalize_lighting(face):
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = CLAHE_FACE.apply(l)  # ← dùng lại CLAHE đã tạo sẵn
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def is_sharp(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() >= MIN_BLUR_SCORE

def pad_box(x1, y1, x2, y2, shape, padding_ratio):
    h, w = shape[:2]
    bw, bh = x2 - x1, y2 - y1
    pad_x = int(bw * padding_ratio)
    pad_y = int(bh * padding_ratio)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(w, x2 + pad_x),
        min(h, y2 + pad_y),
    )

def square_resize(face, size=224):
    h, w = face.shape[:2]
    if h == 0 or w == 0:
        return None

    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    padded = cv2.copyMakeBorder(
        face, top, bottom, left, right, cv2.BORDER_REPLICATE
    )
    return cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)

def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter + 1e-6)

def center_distance(a, b):
    ax = (a[0] + a[2]) * 0.5
    ay = (a[1] + a[3]) * 0.5
    bx = (b[0] + b[2]) * 0.5
    by = (b[1] + b[3]) * 0.5
    return float(np.hypot(ax - bx, ay - by))

tracks = {}
next_track_id = 0

def assign_track(box, frame_idx):
    global next_track_id

    best_id = None
    best_score = -1.0
    for track_id, track in tracks.items():
        age = frame_idx - track["last_seen"]
        if age > TRACK_MAX_AGE:
            continue

        prev_box = track["box"]
        iou = box_iou(box, prev_box)
        dist = center_distance(box, prev_box)
        if iou >= TRACK_IOU_TH or dist <= TRACK_DIST_TH:
            score = iou - (dist / 1000.0)
            if score > best_score:
                best_score = score
                best_id = track_id

    if best_id is None:
        best_id = next_track_id
        next_track_id += 1

    tracks[best_id] = {"box": box, "last_seen": frame_idx}
    return f"track_{best_id}"

def cleanup_tracks(frame_idx):
    stale = [
        track_id for track_id, track in tracks.items()
        if frame_idx - track["last_seen"] > TRACK_MAX_AGE
    ]
    for track_id in stale:
        key = f"track_{track_id}"
        tracks.pop(track_id, None)
        face_history.pop(key, None)
        with result_lock:
            result_store.pop(key, None)
        with pending_lock:
            pending_keys.discard(key)

def median_depth(depth, depth_frame, box):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    radius = max(6, min(18, min(x2 - x1, y2 - y1) // 8))
    region = depth[
        max(0, cy - radius):min(depth.shape[0], cy + radius + 1),
        max(0, cx - radius):min(depth.shape[1], cx + radius + 1)
    ]
    valid = region[region > 0]
    if len(valid) == 0:
        return 0.0
    return float(np.median(valid) * depth_frame.get_units())

def queue_recognition(key, face):
    with pending_lock:
        if key in pending_keys or recog_queue.full():
            return
        pending_keys.add(key)

    try:
        recog_queue.put_nowait((key, face))
    except queue.Full:
        with pending_lock:
            pending_keys.discard(key)

def get_recognition_result(key):
    value = result_store.get(key)
    if value is None or len(value) < 2:
        return "Detecting...", 0.0
    return value[0], float(value[1])

def voted_name(key, current_name, score):
    if key not in face_history:
        face_history[key] = deque(maxlen=VOTE_SIZE)

    if current_name != "Detecting...":
        face_history[key].append((current_name, score))

    hist = face_history[key]
    known = [name for name, s in hist if name != "Unknown" and s >= RECOG_TH]
    if known:
        name, count = Counter(known).most_common(1)[0]
        if count >= 2 or score >= RECOG_TH + 0.05:
            return name

    unknown_count = sum(1 for name, _ in hist if name == "Unknown")
    if len(hist) >= 3 and unknown_count >= len(hist) * 0.6:
        return "Unknown"

    return "Detecting..."

# =========================
# REALSENSE
# =========================
pipeline = rs.pipeline()
config   = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16,  30)
pipeline.start(config)
align = rs.align(rs.stream.color)

sensor = pipeline.get_active_profile().get_device().query_sensors()[1]
sensor.set_option(rs.option.enable_auto_exposure, 0)
sensor.set_option(rs.option.exposure,             300)
sensor.set_option(rs.option.gain,                 64)

print("RealSense started...")

prev_time = time.time()

# =========================
# MAIN LOOP
# =========================
try:
    while True:
        try:
            frames = pipeline.wait_for_frames(timeout_ms=10000)
        except Exception:
            print("Frame timeout...")
            continue

        aligned     = align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            continue

        frame = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data())
        frame_count += 1

        frame = enhance_frame(frame)

        # ── YOLO ───────────────────────────────────────────────
        small   = cv2.resize(frame, None, fx=SCALE, fy=SCALE)
        results = detector(
            small,
            conf=CONF_TH,
            iou=IOU_TH,
            max_det=8,
            verbose=False
        )

        faces_data = []
        cleanup_tracks(frame_count)

        if len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            for box, det_conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box / SCALE)
                x1, y1, x2, y2 = pad_box(
                    x1, y1, x2, y2, frame.shape, BOX_PADDING
                )

                face = frame[y1:y2, x1:x2]

                if face.shape[0] < MIN_FACE_DIM or face.shape[1] < MIN_FACE_DIM:
                    continue

                if not is_sharp(face):
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)
                    cv2.putText(frame, "blur", (x1, y1-6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
                    continue

                # ── Depth filter ───────────────────────────────
                box_tuple = (x1, y1, x2, y2)
                distance = median_depth(depth, depth_frame, box_tuple)

                if distance != 0 and (distance < DIST_MIN or distance > DIST_MAX):
                    continue

                key = assign_track(box_tuple, frame_count)

                # ── Gửi recognition — KHÔNG bỏ qua nếu queue còn chỗ ──
                if frame_count % RECOG_INTERVAL == 0:
                    face_proc = square_resize(face)
                    if face_proc is not None:
                        face_proc = normalize_lighting(face_proc)
                        queue_recognition(key, face_proc)

                # ── Lấy kết quả ────────────────────────────────
                with result_lock:
                    name, score = get_recognition_result(key)

                # ── Voting ─────────────────────────────────────
                final_name = voted_name(key, name, score)

                faces_data.append({
                    "box":      (x1, y1, x2, y2),
                    "name":     final_name,
                    "score":    score,
                    "distance": distance,
                    "det_conf": float(det_conf)
                })

        # ── DRAW ───────────────────────────────────────────────
        detected_names = []

        for f in faces_data:
            x1, y1, x2, y2 = f["box"]
            name  = f["name"]
            score = f["score"]
            dist  = f["distance"]
            detected_names.append(name)

            if name == "Detecting...":
                color = (200, 200, 0)
            elif name not in ["Unknown", "Invalid"]:
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{name} {score:.2f} {dist:.2f}m",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ── VOICE ──────────────────────────────────────────────
        now = time.time()

        for name in detected_names:
            if name in ["Unknown", "Invalid", "Detecting..."]:
                continue

            if name not in person_timer:
                person_timer[name] = now
                person_stage[name] = 0

            elapsed = now - person_timer[name]

            if elapsed >= STAGE1_TIME and person_stage[name] == 0:
                speak(WELCOME_MESSAGE)
                person_stage[name] = 1

            elif elapsed >= STAGE3_TIME and person_stage[name] == 1:
                speak(PACKAGE_MESSAGE)
                person_stage[name] = 2

        for name in list(person_timer.keys()):
            if name not in detected_names:
                person_timer.pop(name)
                person_stage.pop(name)

        # ── FPS ────────────────────────────────────────────────
        fps = 1.0 / (time.time() - prev_time + 1e-9)
        prev_time = time.time()
        cv2.putText(frame, f"FPS:{int(fps)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("RGB", frame)
        if cv2.waitKey(1) == 27:
            break

finally:
    for _ in workers:
        recog_queue.put(None)
    pipeline.stop()
    cv2.destroyAllWindows()
