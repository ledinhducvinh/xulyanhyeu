import os
import cv2
import numpy as np
from tqdm import tqdm
import insightface
from insightface.app import FaceAnalysis

# =========================
# CONFIG
# =========================
DATABASE_PATH = "customer_database"
OUTPUT_EMB    = "embeddings.npy"
OUTPUT_NAME   = "names.npy"
AUGMENT       = True

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# =========================
# INIT InsightFace
# =========================
app = FaceAnalysis(
    name      = "buffalo_l",
    providers = ["CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(160, 160))

# =========================
# AUGMENTATION
# =========================
def augment_face(face):
    variants = [face]

    # Flip ngang
    variants.append(cv2.flip(face, 1))

    # Thay đổi độ sáng ±20
    for delta in (-20, 20):
        bright = np.clip(face.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        variants.append(bright)

    # Xoay nhỏ ±8 độ
    h, w   = face.shape[:2]
    cx, cy = w // 2, h // 2
    for angle in (-8, 8):
        M   = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rot = cv2.warpAffine(face, M, (w, h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
        variants.append(rot)

    return variants  # 6 variants tổng

# =========================
# EMBEDDING
# =========================
def get_embedding(img_bgr):
    try:
        faces = app.get(img_bgr)
        if not faces:
            return None
        # Lấy face to nhất
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb  = face.embedding.astype(np.float32)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else None
    except Exception:
        return None

# =========================
# MAIN
# =========================
def build_database():
    if not os.path.exists(DATABASE_PATH):
        print(f"❌ Không tìm thấy thư mục: {DATABASE_PATH}")
        return

    persons = sorted([
        p for p in os.listdir(DATABASE_PATH)
        if os.path.isdir(os.path.join(DATABASE_PATH, p))
        and not p.startswith("_pending_capture")
    ])

    if not persons:
        print("⚠️  Database trống!")
        return

    print(f"🚀 Model: InsightFace ArcFace (buffalo_l)")
    print(f"📦 Augmentation: {AUGMENT}")
    print(f"👥 Số người: {len(persons)}  →  {persons}\n")

    all_embeddings = []
    all_names      = []
    skipped        = 0

    for person in persons:
        person_path = os.path.join(DATABASE_PATH, person)
        images = sorted([
            f for f in os.listdir(person_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

        if not images:
            print(f"  ⚠  {person}: không có ảnh, bỏ qua.")
            continue

        print(f"👤 {person}  ({len(images)} ảnh)")
        person_embs = []

        for fname in tqdm(images, desc=f"   {person}", ncols=70):
            img_path = os.path.join(person_path, fname)
            img      = cv2.imread(img_path)

            if img is None:
                skipped += 1
                continue

            variants = augment_face(img) if AUGMENT else [img]

            for variant in variants:
                emb = get_embedding(variant)
                if emb is not None:
                    person_embs.append(emb)
                else:
                    skipped += 1

        if not person_embs:
            print(f"   ❌ Không lấy được embedding nào cho {person}!")
            continue

        for emb in person_embs:
            all_embeddings.append(emb)
            all_names.append(person)

        print(f"   ✅ {len(person_embs)} vectors  "
              f"(avg per image: {len(person_embs)/len(images):.1f})")

    # =========================
    # SAVE
    # =========================
    if all_embeddings:
        emb_arr  = np.array(all_embeddings, dtype=np.float32)
        name_arr = np.array(all_names)

        np.save(OUTPUT_EMB,  emb_arr)
        np.save(OUTPUT_NAME, name_arr)

        print("\n" + "=" * 40)
        print(f"✅  THÀNH CÔNG")
        print(f"📊  Tổng vectors : {len(all_embeddings)}")
        print(f"👥  Số người     : {len(set(all_names))}")
        print(f"⚠️   Bị skip      : {skipped}")
        print(f"💾  Lưu tại      : {OUTPUT_EMB}  &  {OUTPUT_NAME}")
        print("=" * 40)
    else:
        print("\n❌ Không có embedding nào được tạo.")


if __name__ == "__main__":
    build_database()
