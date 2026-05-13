import cv2
import os
import numpy as np
from ultralytics import YOLO
import time
import re

# =========================
# CONFIG
# =========================
SAVE_ROOT      = "customer_database"
TEMP_PREFIX    = "_pending_capture"
FACE_SIZE      = 224
PADDING_RATIO  = 0.30
MIN_FACE_DIM   = 100
MAX_BLUR       = 100.0
CAPTURE_EVERY  = 6
DELAY_TIME     = 12

# Các góc cần chụp và số ảnh mỗi góc
ANGLES = [
    {"name": "CHINH DIEN",  "target": 50, "guide": "Nhin thang vao camera"},
    {"name": "GOC TRAI",    "target": 50, "guide": "Ngo sang TRAI nhe (~30 do)"},
    {"name": "GOC PHAI",    "target": 50, "guide": "Ngo sang PHAI nhe (~30 do)"},
    {"name": "CUI XUONG",   "target": 25, "guide": "Cui dau xuong nhe"},
    {"name": "NGONG LEN",   "target": 25, "guide": "Ngong dau len nhe"},
]
# Tổng = 200 ảnh / người

# =========================
# INIT
# =========================
OV_PATH = "model_openvino_model/"
model   = YOLO(OV_PATH if os.path.exists(OV_PATH) else "model.pt")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

os.makedirs(SAVE_ROOT, exist_ok=True)

# =========================
# HELPERS
# =========================
def make_session_folder():
    folder = os.path.join(SAVE_ROOT, f"{TEMP_PREFIX}_{int(time.time())}")
    os.makedirs(folder, exist_ok=False)
    return folder

def sanitize_name(name):
    name = name.strip()
    name = re.sub(r'[<>:"/\\|?*]+', "_", name)
    name = re.sub(r"\s+", "_", name)
    return name.strip("._ ")

def unique_folder_path(root, name):
    target = os.path.join(root, name)
    if not os.path.exists(target):
        return target

    idx = 1
    while True:
        candidate = os.path.join(root, f"{name}_{idx}")
        if not os.path.exists(candidate):
            return candidate
        idx += 1

def ask_and_save_session(session_folder):
    while True:
        person_name = sanitize_name(input("\nNhap ten nguoi vua chup de luu dataset: "))
        if person_name:
            break
        print("Ten khong duoc de trong. Nhap lai.")

    target_folder = unique_folder_path(SAVE_ROOT, person_name)
    os.rename(session_folder, target_folder)
    print(f"Da luu dataset vao: {target_folder}")
    return person_name, target_folder

def ask_continue_collecting():
    while True:
        choice = input("Co lay data nguoi tiep khong? (y/n): ").strip().lower()
        if choice in ("y", "yes", "c", "co"):
            return True
        if choice in ("n", "no", "k", "khong"):
            return False
        print("Nhap y de tiep tuc, n de dung.")

def get_next_index(folder):
    files   = [f for f in os.listdir(folder) if f.endswith(".jpg")]
    indices = [int(f.split('.')[0]) for f in files if f.split('.')[0].isdigit()]
    return max(indices) + 1 if indices else 0

def blur_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def brightness_ok(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = gray.mean()
    return 40 < mean < 220

def equalize_face(face):
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def draw_progress_bar(display, count, target, y=60):
    bar = int((count / target) * 400)
    cv2.rectangle(display, (20, y), (420, y+22), (40, 40, 40), -1)
    cv2.rectangle(display, (20, y), (20 + bar, y+22), (0, 220, 120), -1)

# =========================
# STATE
# =========================
current_angle_idx  = 0
person_number      = 1
current_person     = f"NGUOI_{person_number}"
current_angle      = ANGLES[current_angle_idx]
session_folder     = make_session_folder()

img_count     = get_next_index(session_folder)
frame_count   = 0
is_waiting    = False
wait_start    = 0
wait_msg      = ""
rejected_blur = 0
rejected_bright = 0
should_stop = False

# Tính offset index cho từng góc
def get_angle_offset(angle_idx):
    return sum(ANGLES[i]["target"] for i in range(angle_idx))

# Đặt lại img_count theo góc hiện tại
img_count = get_angle_offset(current_angle_idx)

print(f"▶  [{current_person}] Góc: {current_angle['name']}  "
      f"(0/{current_angle['target']})")

# =========================
# MAIN
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()
    frame_count += 1

    # ── WAITING STATE ──────────────────────────────────────────
    if is_waiting:
        elapsed   = time.time() - wait_start
        remaining = max(0, int(DELAY_TIME - elapsed))

        overlay = display.copy()
        cv2.rectangle(overlay, (0, 150), (display.shape[1], 420), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.70, display, 0.30, 0, display)

        cv2.putText(display, wait_msg,
                    (40, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.putText(display, f"Chuan bi trong {remaining}s...",
                    (40, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 2)

        # Hiển thị hướng dẫn góc tiếp theo
        if not is_waiting or elapsed < DELAY_TIME:
            cv2.putText(display, f">> {current_angle['guide']} <<",
                        (40, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2)

        if elapsed >= DELAY_TIME:
            is_waiting      = False
            rejected_blur   = 0
            rejected_bright = 0
            print(f"▶  [{current_person}] Góc: {current_angle['name']}  "
                  f"(0/{current_angle['target']})")

    # ── COLLECT STATE ──────────────────────────────────────────
    else:
        # Số ảnh đã chụp cho góc hiện tại
        angle_offset     = get_angle_offset(current_angle_idx)
        angle_img_count  = img_count - angle_offset

        results = model(frame, conf=0.65, verbose=False)

        if len(results[0].boxes) > 0:
            box             = results[0].boxes.xyxy.cpu().numpy()[0]
            x1, y1, x2, y2 = map(int, box)
            w, h            = x2 - x1, y2 - y1

            if w >= MIN_FACE_DIM and h >= MIN_FACE_DIM:
                pw  = int(w * PADDING_RATIO)
                ph  = int(h * PADDING_RATIO)
                fx1 = max(0, x1 - pw)
                fy1 = max(0, y1 - ph)
                fx2 = min(frame.shape[1], x2 + pw)
                fy2 = min(frame.shape[0], y2 + ph)

                face_crop = frame[fy1:fy2, fx1:fx2]

                if face_crop.size != 0:
                    score     = blur_score(face_crop)
                    bright_ok = brightness_ok(face_crop)

                    if score < MAX_BLUR:
                        box_color = (0, 0, 255)
                        status    = f"BLUR {score:.0f}"
                    elif not bright_ok:
                        box_color = (0, 140, 255)
                        status    = "LIGHTING BAD"
                    else:
                        box_color = (0, 255, 80)
                        status    = f"SHARP {score:.0f}"

                    cv2.rectangle(display, (fx1, fy1), (fx2, fy2), box_color, 2)
                    cv2.putText(display, status, (fx1, fy1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

                    # ── SAVE ─────────────────────────────────
                    if (frame_count % CAPTURE_EVERY == 0
                            and angle_img_count < current_angle["target"]
                            and score >= MAX_BLUR
                            and bright_ok):

                        face_out = cv2.resize(face_crop, (FACE_SIZE, FACE_SIZE),
                                              interpolation=cv2.INTER_LANCZOS4)
                        face_out = equalize_face(face_out)
                        path = os.path.join(session_folder, f"{img_count}.jpg")
                        cv2.imwrite(path, face_out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        img_count       += 1
                        angle_img_count += 1

                    elif score < MAX_BLUR:
                        rejected_blur += 1
                    elif not bright_ok:
                        rejected_bright += 1

        # ── SWITCH ANGLE ───────────────────────────────────────
        angle_img_count = img_count - get_angle_offset(current_angle_idx)

        if angle_img_count >= current_angle["target"]:
            print(f"✅ [{current_person}] Xong góc: {current_angle['name']}")
            current_angle_idx += 1

            if current_angle_idx < len(ANGLES):
                current_angle = ANGLES[current_angle_idx]
                is_waiting    = True
                wait_start    = time.time()
                wait_msg      = f"GOC TIEP: {current_angle['name']}"

            else:
                # ── SWITCH PERSON ──────────────────────────────
                print(f"🎉 [{current_person}] Xong tất cả góc!")
                print("🎉 Thu thập xong tất cả!")
                saved_name, _ = ask_and_save_session(session_folder)

                if not ask_continue_collecting():
                    should_stop = True
                    break

                person_number     += 1
                current_person     = f"NGUOI_{person_number}"
                current_angle_idx  = 0
                current_angle      = ANGLES[current_angle_idx]
                session_folder     = make_session_folder()
                img_count          = get_angle_offset(current_angle_idx)
                frame_count        = 0
                rejected_blur      = 0
                rejected_bright    = 0
                is_waiting         = True
                wait_start         = time.time()
                wait_msg           = f"NGUOI TIEP: {current_person}"
                print(f"⏳ Chuan bi lay data nguoi tiep theo sau {saved_name}")
                continue

        # ── UI ─────────────────────────────────────────────────
        angle_img_count = img_count - get_angle_offset(current_angle_idx)

        # Header
        cv2.putText(display, f"{current_person}  |  {current_angle['name']}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 120), 2)

        # Progress bar góc hiện tại
        draw_progress_bar(display, angle_img_count, current_angle["target"], y=55)
        cv2.putText(display, f"{angle_img_count}/{current_angle['target']}",
                    (430, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 120), 2)

        # Hướng dẫn góc
        cv2.putText(display, f">> {current_angle['guide']} <<",
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        # Tổng tiến độ
        total_target = sum(a["target"] for a in ANGLES)
        total_done   = img_count - get_angle_offset(0)
        cv2.putText(display,
                    f"Tong: {total_done}/{total_target}  "
                    f"| Rejected blur:{rejected_blur} light:{rejected_bright}",
                    (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 255), 1)

        # Mini checklist góc
        for i, ang in enumerate(ANGLES):
            off   = get_angle_offset(i)
            done  = min(img_count - off, ang["target"]) if img_count >= off else 0
            done  = max(0, done)
            tick  = "✓" if done >= ang["target"] else f"{done}/{ang['target']}"
            color = (0, 255, 0) if done >= ang["target"] else (180, 180, 180)
            cv2.putText(display, f"{ang['name']}: {tick}",
                        (20, 185 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

    cv2.imshow("Dataset Collector", display)
    if cv2.waitKey(1) == 27:
        break
    if should_stop:
        break

cap.release()
cv2.destroyAllWindows()
