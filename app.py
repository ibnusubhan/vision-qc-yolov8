import os
import time
from datetime import datetime
from functools import wraps
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, session, redirect, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from camera_driver import IndustrialCamera
from database import get_conn, init_db

app = Flask(__name__)
app.secret_key = "swd-vision-qc-secret-key-ganti-bila-perlu"

# === KONFIGURASI KAMERA (Default index 0 untuk PC/Webcam) ===
CAMERA_MODE = "WEBCAM"
CAMERA_SOURCE = 0

camera = IndustrialCamera(mode=CAMERA_MODE, source=CAMERA_SOURCE)

MASTERS_DIR = "static/masters"
CAPTURE_DIR = "static/captures"
MODELS_DIR = "models"
os.makedirs(MASTERS_DIR, exist_ok=True)
os.makedirs(CAPTURE_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# === KONFIGURASI YOLOv8 ===
YOLO_MODEL_PATH = os.path.join(MODELS_DIR, "best.pt")
YOLO_CONF_THRESHOLD = 0.45

# Atur nama class (harus sama persis dengan label saat training) & jumlah wajibnya:
REQUIRED_COUNTS = {
    "klip_biru": 6,
    # contoh tambah class lain:
    # "baut_hitam": 3,
    # "karet_abu": 2,
}

yolo_model = None
try:
    if os.path.exists(YOLO_MODEL_PATH):
        from importlib import import_module

        ultralytics = import_module("ultralytics")
        yolo_model = ultralytics.YOLO(YOLO_MODEL_PATH)
        print(f"[YOLOv8] Model berhasil dimuat: {YOLO_MODEL_PATH}")
    else:
        print(f"[YOLOv8] File {YOLO_MODEL_PATH} belum ada. Menggunakan mode SSIM sementara.")
except Exception as e:
    print(f"[YOLOv8] Gagal memuat model ({e}). Menggunakan mode SSIM sementara.")

init_db()


def ensure_master_schema():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS master_items (
            id SERIAL PRIMARY KEY,
            filename VARCHAR(255) NOT NULL,
            kode_barang VARCHAR(100) NOT NULL DEFAULT '',
            nama_barang VARCHAR(255) NOT NULL DEFAULT '',
            supplier VARCHAR(255) DEFAULT '',
            remark TEXT DEFAULT '',
            is_active BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    cur.execute("ALTER TABLE inspection_logs ADD COLUMN IF NOT EXISTS kode_barang VARCHAR(100) DEFAULT '';")
    cur.execute("ALTER TABLE inspection_logs ADD COLUMN IF NOT EXISTS nama_barang VARCHAR(255) DEFAULT '';")
    conn.commit()
    cur.close()
    conn.close()


ensure_master_schema()

auto_state = {
    "last_gray": None,
    "stable_since": None,
    "already_scanned": False,
    "last_status": "READY",
    "last_score": 0.0,
    "last_log_id": 0,
    "countdown": 0.0,
    "current_operator": "system",
    "camera_index": CAMERA_SOURCE
}


def login_required(role=None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if "user_id" not in session:
                if request.path.startswith("/api/"):
                    return jsonify({"success": False, "message": "Silakan login dulu"}), 401
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                if request.path.startswith("/api/"):
                    return jsonify({"success": False, "message": "Akses ditolak"}), 403
                return redirect(url_for("operator_page"))
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def get_settings():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM settings WHERE id = 1;")
    row = cur.fetchone()
    cur.close()
    conn.close()
    return {
        "min_accuracy": float(row["min_accuracy"]),
        "auto_delay_sec": int(row["auto_delay_sec"]),
        "roi": [int(row["roi_x1"]), int(row["roi_y1"]), int(row["roi_x2"]), int(row["roi_y2"])]
    }


def list_masters():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, filename, kode_barang, nama_barang, supplier, remark
        FROM master_items
        WHERE is_active = TRUE
        ORDER BY id DESC;
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if rows:
        return [
            {
                "id": r["id"],
                "filename": r["filename"],
                "url": f"/static/masters/{r['filename']}",
                "kode_barang": r["kode_barang"] or "-",
                "nama_barang": r["nama_barang"] or "-",
                "supplier": r["supplier"] or "-",
                "remark": r["remark"] or "-"
            }
            for r in rows
        ]

    files = sorted(
        [f for f in os.listdir(MASTERS_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    )
    return [
        {
            "id": None,
            "filename": f,
            "url": f"/static/masters/{f}",
            "kode_barang": "-",
            "nama_barang": f,
            "supplier": "-",
            "remark": "-"
        }
        for f in files
    ]


def get_master_by_id(master_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, filename, kode_barang, nama_barang, supplier, remark FROM master_items WHERE id = %s;",
        (master_id,)
    )
    row = cur.fetchone()
    cur.close()
    conn.close()
    return row


def inspect_with_yolov8(frame_resized, cfg):
    """Deteksi & hitung komponen kecil menggunakan YOLOv8."""
    x1, y1, x2, y2 = cfg["roi"]
    roi = frame_resized[y1:y2, x1:x2]
    results = yolo_model.predict(roi, conf=YOLO_CONF_THRESHOLD, verbose=False)[0]

    detected_counts = {}
    yolo_boxes = []
    confidences = []

    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        cls_name = yolo_model.names[cls_id]
        conf = float(box.conf[0].item())
        bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())

        detected_counts[cls_name] = detected_counts.get(cls_name, 0) + 1
        confidences.append(conf)
        yolo_boxes.append((bx1 + x1, by1 + y1, bx2 + x1, by2 + y1, f"{cls_name} {conf:.2f}"))

    missing_reasons = []
    for req_name, req_qty in REQUIRED_COUNTS.items():
        found_qty = detected_counts.get(req_name, 0)
        if found_qty < req_qty:
            missing_reasons.append(f"{req_name} {found_qty}/{req_qty}")

    avg_conf = round((sum(confidences) / len(confidences)) * 100.0, 1) if confidences else 0.0
    if missing_reasons:
        status = "NG"
        reason = ", ".join(missing_reasons)
    else:
        status = "OK"
        reason = "Lengkap"

    return status, avg_conf, yolo_boxes, reason


def detect_local_missing_defects(g_gold, g_live, x_offset, y_offset, diff_thresh=80, min_area=500):
    """Mencari bercak/komponen kecil yang benar-benar hilang (fallback SSIM)."""
    diff = cv2.absdiff(g_gold, g_live)
    _, thresh = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_DILATE, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) >= min_area:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x + x_offset, y + y_offset, x + w + x_offset, y + h + y_offset))
    return boxes


def compute_ssim(img1, img2):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    i1 = img1.astype(np.float64)
    i2 = img2.astype(np.float64)

    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(i1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(i2, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = cv2.filter2D(i1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(i2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(i1 * i2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return float(ssim_map.mean())


def align_image(live_img, gold_img):
    g_live = cv2.cvtColor(live_img, cv2.COLOR_BGR2GRAY)
    g_gold = cv2.cvtColor(gold_img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(1000)
    kp1, des1 = orb.detectAndCompute(g_live, None)
    kp2, des2 = orb.detectAndCompute(g_gold, None)
    if des1 is None or des2 is None:
        return live_img, False

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
    if len(matches) < 15:
        return live_img, False

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches[:50]]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches[:50]]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        return live_img, False

    h, w = gold_img.shape[:2]
    return cv2.warpPerspective(live_img, H, (w, h)), True


def inspect_against_single_master(frame_resized, filename, cfg):
    # Jika model YOLOv8 tersedia, prioritaskan YOLOv8
    if yolo_model is not None:
        return inspect_with_yolov8(frame_resized, cfg)

    # Fallback SSIM bila best.pt belum ada
    x1, y1, x2, y2 = cfg["roi"]
    golden = cv2.imread(os.path.join(MASTERS_DIR, filename))
    if golden is None:
        return "NG", 0.0, [], ""
    gh, gw = golden.shape[:2]
    cx1, cx2 = max(0, min(x1, x2)), min(gw, max(x1, x2))
    cy1, cy2 = max(0, min(y1, y2)), min(gh, max(y1, y2))
    if (cx2 - cx1) < 20 or (cy2 - cy1) < 20:
        return "NG", 0.0, [], ""

    aligned, ok = align_image(frame_resized, golden)
    target = aligned if ok else frame_resized

    roi_live_bgr = target[cy1:cy2, cx1:cx2]
    roi_gold_bgr = golden[cy1:cy2, cx1:cx2]

    g_live = cv2.GaussianBlur(cv2.cvtColor(roi_live_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    g_gold = cv2.GaussianBlur(cv2.cvtColor(roi_gold_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    pct = round(max(0.0, min(100.0, compute_ssim(g_gold, g_live) * 100.0)), 1)

    defect_boxes = detect_local_missing_defects(g_gold, g_live, cx1, cy1)

    reason = ""
    if pct >= cfg["min_accuracy"]:
        status = "OK"
    else:
        status = "NG"
        if len(defect_boxes) > 0:
            reason = f"Beda {len(defect_boxes)} titik"

    return status, pct, defect_boxes, reason


def inspect_against_all_masters(frame_resized, cfg):
    # Jika model YOLOv8 tersedia, langsung jalankan 1x
    if yolo_model is not None:
        return inspect_with_yolov8(frame_resized, cfg)

    masters = list_masters()
    if not masters:
        return "NG", 0.0, [], ""

    best_score = -1.0
    best_status = "NG"
    best_boxes = []
    best_reason = ""

    for m in masters:
        st, pct, boxes, reason = inspect_against_single_master(frame_resized, m["filename"], cfg)
        if pct > best_score:
            best_score = pct
            best_status = st
            best_boxes = boxes
            best_reason = reason

    return best_status, max(0.0, best_score), best_boxes, best_reason


def detect_hand_in_roi(frame_resized, cfg, skin_ratio_threshold=0.65):
    """Dinaikkan ke 0.65 agar meja kayu/kardus cokelat tidak dianggap tangan."""
    x1, y1, x2, y2 = cfg["roi"]
    roi = frame_resized[y1:y2, x1:x2]
    if roi.size == 0:
        return False

    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask_hsv = cv2.inRange(hsv, np.array([0, 20, 70]), np.array([20, 255, 255]))

    skin_mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)
    skin_ratio = float(np.count_nonzero(skin_mask)) / float(skin_mask.size)
    return skin_ratio >= skin_ratio_threshold


def save_inspection_log(frame_to_save, status, score_pct, cfg, kode_barang="", nama_barang="", defect_boxes=None, reason=""):
    x1, y1, x2, y2 = cfg["roi"]
    color = (0, 200, 0) if status == "OK" else (0, 0, 255)
    img_out = frame_to_save.copy()
    cv2.rectangle(img_out, (x1, y1), (x2, y2), color, 4)

    # Gambar bounding box YOLOv8 (5 elemen) atau kotak cacat SSIM (4 elemen)
    if defect_boxes:
        for item in defect_boxes[:30]:
            if len(item) == 5:
                bx1, by1, bx2, by2, lbl = item
                cv2.rectangle(img_out, (bx1, by1), (bx2, by2), (0, 220, 0), 2)
                cv2.putText(img_out, lbl, (bx1, max(20, by1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
            elif status == "NG":
                bx1, by1, bx2, by2 = item
                cv2.rectangle(img_out, (bx1, by1), (bx2, by2), (0, 0, 255), 3)

    mode_tag = "YOLO" if yolo_model is not None else "AUTO"
    label_text = f"{mode_tag}: {status} ({score_pct}%)"
    if reason:
        label_text += f" | {reason}"
    cv2.putText(img_out, label_text, (x1, max(35, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 3)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{status}_{ts}.jpg"
    rel_path = f"/static/captures/{filename}"
    cv2.imwrite(os.path.join(CAPTURE_DIR, filename), img_out)

    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO inspection_logs (operator_name, kode_barang, nama_barang, status, score, image_path)
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING id;
        """,
        (auto_state["current_operator"], kode_barang, nama_barang, status, score_pct, rel_path),
    )
    new_id = cur.fetchone()["id"]
    conn.commit()
    cur.close()
    conn.close()
    return new_id


def generate_live_stream():
    while True:
        try:
            frame = camera.capture_frame()
            if frame is None:
                time.sleep(0.2)
                continue

            cfg = get_settings()
            display_frame = cv2.resize(frame, (1280, 720))
            x1, y1, x2, y2 = cfg["roi"]
            delay_sec = float(cfg["auto_delay_sec"])

            if yolo_model is not None or list_masters():
                roi_curr_gray = cv2.GaussianBlur(
                    cv2.cvtColor(display_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (9, 9), 0
                )

                if auto_state["last_gray"] is not None:
                    motion = np.mean(cv2.absdiff(auto_state["last_gray"], roi_curr_gray))
                    if motion > 6.0:
                        auto_state["stable_since"] = time.time()
                        auto_state["already_scanned"] = False
                        auto_state["last_status"] = "SCANNING"
                        auto_state["countdown"] = delay_sec
                    else:
                        if auto_state["stable_since"] is None:
                            auto_state["stable_since"] = time.time()
                        elapsed = time.time() - auto_state["stable_since"]
                        auto_state["countdown"] = max(0.0, round(delay_sec - elapsed, 1))

                        if elapsed >= delay_sec and not auto_state["already_scanned"]:
                            status, score_pct, boxes, reason = inspect_against_all_masters(display_frame, cfg)
                            new_id = save_inspection_log(display_frame, status, score_pct, cfg, defect_boxes=boxes, reason=reason)
                            auto_state["already_scanned"] = True
                            auto_state["last_status"] = status
                            auto_state["last_score"] = score_pct
                            auto_state["last_log_id"] = new_id

                auto_state["last_gray"] = roi_curr_gray

                st = auto_state["last_status"]
                if st == "OK":
                    color, label = (0, 200, 0), f"AUTO: OK ({auto_state['last_score']}%)"
                elif st == "NG":
                    color, label = (0, 0, 255), f"AUTO: NG ({auto_state['last_score']}%)"
                else:
                    color, label = (0, 215, 255), f"SCAN DALAM {auto_state['countdown']:.1f}s..."

                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(display_frame, label, (x1, max(35, y1 - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
            else:
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 200, 0), 3)
                cv2.putText(display_frame, "ADMIN BELUM UPLOAD MASTER OK / BEST.PT", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 3)

            _, buffer = cv2.imencode(".jpg", display_frame)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            time.sleep(0.1)
        except Exception:
            time.sleep(0.3)


# === AUTH ===
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        conn = get_conn()
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE username = %s AND is_active = TRUE;", (username,))
        user = cur.fetchone()
        cur.close()
        conn.close()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            auto_state["current_operator"] = user["username"]
            return redirect(url_for("admin_page" if user["role"] == "admin" else "operator_page"))
        error = "Username atau password salah / akun nonaktif."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
def root():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return redirect(url_for("admin_page" if session["role"] == "admin" else "operator_page"))


# === PAGES ===
@app.route("/operator")
@login_required()
def operator_page():
    auto_state["current_operator"] = session["username"]
    return render_template(
        "operator.html",
        username=session["username"],
        role=session["role"],
        cfg=get_settings(),
        masters=list_masters()
    )


@app.route("/admin")
@login_required(role="admin")
def admin_page():
    return render_template(
        "admin.html",
        username=session["username"],
        cfg=get_settings(),
        cam_idx=auto_state["camera_index"],
        masters=list_masters()
    )


@app.route("/video_feed")
@login_required()
def video_feed():
    return Response(generate_live_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


# === API GANTI KAMERA (SERVER) ===
@app.route("/api/camera/switch", methods=["POST"])
@login_required(role="admin")
def api_switch_camera():
    global camera
    data = request.json or {}
    new_idx = int(data.get("index", 0))
    try:
        if hasattr(camera, "cap") and camera.cap is not None:
            try:
                camera.cap.release()
            except Exception:
                pass
        camera = IndustrialCamera(mode="WEBCAM", source=new_idx)
        auto_state["camera_index"] = new_idx
        auto_state["last_gray"] = None
        return jsonify({"success": True, "camera_index": new_idx})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


# === API STATUS & LOGS ===
@app.route("/api/status")
@login_required()
def api_status():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT
            COUNT(*) AS total,
            COUNT(*) FILTER (WHERE status = 'OK') AS ok,
            COUNT(*) FILTER (WHERE status = 'NG') AS ng
        FROM inspection_logs
        WHERE created_at::date = CURRENT_DATE;
    """)
    kpi = cur.fetchone()
    cur.close()
    conn.close()
    return jsonify({
        "engine": "YOLOv8" if yolo_model is not None else "SSIM",
        "status": auto_state["last_status"],
        "score": auto_state["last_score"],
        "last_log_id": auto_state["last_log_id"],
        "countdown": auto_state["countdown"],
        "kpi": {"total": kpi["total"], "ok": kpi["ok"], "ng": kpi["ng"]}
    })


@app.route("/api/logs")
@login_required()
def api_logs():
    status = request.args.get("status", "").upper()
    date_from = request.args.get("date_from", "")
    date_to = request.args.get("date_to", "")
    operator = request.args.get("operator", "").strip()

    query = """
        SELECT id, operator_name, kode_barang, nama_barang, status, score, image_path,
               TO_CHAR(created_at, 'YYYY-MM-DD HH24:MI:SS') AS waktu
        FROM inspection_logs WHERE 1=1
    """
    params = []
    if status in ("OK", "NG"):
        query += " AND status = %s"
        params.append(status)
    if date_from:
        query += " AND created_at::date >= %s"
        params.append(date_from)
    if date_to:
        query += " AND created_at::date <= %s"
        params.append(date_to)
    if operator:
        query += " AND (operator_name ILIKE %s OR kode_barang ILIKE %s OR nama_barang ILIKE %s)"
        kw = f"%{operator}%"
        params.extend([kw, kw, kw])

    query += " ORDER BY id DESC LIMIT 200;"

    conn = get_conn()
    cur = conn.cursor()
    cur.execute(query, params)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return jsonify({"logs": rows})


# === API ADMIN ===
@app.route("/api/settings", methods=["POST"])
@login_required(role="admin")
def api_update_settings():
    data = request.json
    min_acc = float(data.get("min_accuracy", 85.0))
    delay_sec = max(1, int(data.get("auto_delay_sec", 3)))
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "UPDATE settings SET min_accuracy=%s, auto_delay_sec=%s, updated_at=NOW() WHERE id=1;",
        (min_acc, delay_sec),
    )
    conn.commit()
    cur.close()
    conn.close()
    return jsonify({"success": True, "settings": get_settings()})


@app.route("/api/masters", methods=["GET"])
@login_required()
def api_get_masters():
    return jsonify({"masters": list_masters()})


@app.route("/api/masters/add", methods=["POST"])
@login_required(role="admin")
def api_add_master():
    frame = camera.capture_frame()
    if frame is None:
        return jsonify({"success": False, "message": "Kamera tidak merespons"}), 500
    data = request.json or {}
    kode_barang = data.get("kode_barang", "").strip()
    nama_barang = data.get("nama_barang", "").strip()
    supplier = data.get("supplier", "").strip()
    remark = data.get("remark", "").strip()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    fname = f"master_{ts}.jpg"
    cv2.imwrite(os.path.join(MASTERS_DIR, fname), cv2.resize(frame, (1280, 720)))

    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO master_items (filename, kode_barang, nama_barang, supplier, remark)
        VALUES (%s, %s, %s, %s, %s);
        """,
        (fname, kode_barang, nama_barang, supplier, remark)
    )
    conn.commit()
    cur.close()
    conn.close()

    auto_state["already_scanned"] = False
    return jsonify({"success": True, "masters": list_masters()})


@app.route("/api/masters/upload", methods=["POST"])
@login_required(role="admin")
def api_upload_master():
    file = request.files.get("image")
    if not file:
        return jsonify({"success": False, "message": "File foto tidak ditemukan"}), 400
    data = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"success": False, "message": "Format gambar tidak valid"}), 400

    kode_barang = request.form.get("kode_barang", "").strip()
    nama_barang = request.form.get("nama_barang", "").strip()
    supplier = request.form.get("supplier", "").strip()
    remark = request.form.get("remark", "").strip()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    fname = f"master_{ts}.jpg"
    cv2.imwrite(os.path.join(MASTERS_DIR, fname), cv2.resize(frame, (1280, 720)))

    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO master_items (filename, kode_barang, nama_barang, supplier, remark)
        VALUES (%s, %s, %s, %s, %s);
        """,
        (fname, kode_barang, nama_barang, supplier, remark)
    )
    conn.commit()
    cur.close()
    conn.close()

    auto_state["already_scanned"] = False
    return jsonify({"success": True, "masters": list_masters()})


@app.route("/api/scan/frame", methods=["POST"])
@login_required()
def api_scan_frame():
    file = request.files.get("image")
    master_id = request.form.get("master_id", "").strip()
    if not file:
        return jsonify({"success": False, "message": "Frame tidak ditemukan"}), 400

    data = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"success": False, "message": "Format gambar tidak valid"}), 400

    cfg = get_settings()
    display_frame = cv2.resize(frame, (1280, 720))

    if detect_hand_in_roi(display_frame, cfg):
        return jsonify({
            "success": True,
            "skipped": True,
            "message": "TANGAN TERDETEKSI"
        })

    auto_state["current_operator"] = session["username"]

    kode_barang = ""
    nama_barang = ""
    selected_master = get_master_by_id(int(master_id)) if master_id.isdigit() else None
    if selected_master:
        status, score_pct, defect_boxes, reason = inspect_against_single_master(
            display_frame, selected_master["filename"], cfg
        )
        kode_barang = selected_master["kode_barang"] or ""
        nama_barang = selected_master["nama_barang"] or ""
    else:
        status, score_pct, defect_boxes, reason = inspect_against_all_masters(display_frame, cfg)

    new_id = save_inspection_log(
        display_frame, status, score_pct, cfg,
        kode_barang=kode_barang, nama_barang=nama_barang,
        defect_boxes=defect_boxes, reason=reason
    )

    auto_state["last_status"] = status
    auto_state["last_score"] = score_pct
    auto_state["last_log_id"] = new_id

    return jsonify({
        "success": True,
        "engine": "YOLOv8" if yolo_model is not None else "SSIM",
        "status": status,
        "score": score_pct,
        "reason": reason,
        "kode_barang": kode_barang,
        "nama_barang": nama_barang,
        "last_log_id": new_id
    })


@app.route("/api/masters/delete/<filename>", methods=["DELETE"])
@login_required(role="admin")
def api_delete_master(filename):
    safe_name = os.path.basename(filename)
    path = os.path.join(MASTERS_DIR, safe_name)
    if os.path.exists(path):
        os.remove(path)
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM master_items WHERE filename = %s;", (safe_name,))
    conn.commit()
    cur.close()
    conn.close()
    return jsonify({"success": True, "masters": list_masters()})


@app.route("/api/users", methods=["GET"])
@login_required(role="admin")
def api_get_users():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT id, username, role, is_active, TO_CHAR(created_at, 'YYYY-MM-DD HH24:MI') AS created_at FROM users ORDER BY id ASC;")
    users = cur.fetchall()
    cur.close()
    conn.close()
    return jsonify({"users": users})


@app.route("/api/users/add", methods=["POST"])
@login_required(role="admin")
def api_add_user():
    data = request.json
    username = data.get("username", "").strip()
    password = data.get("password", "")
    role = data.get("role", "operator")
    if not username or not password or role not in ("admin", "operator"):
        return jsonify({"success": False, "message": "Data tidak lengkap"}), 400
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, %s);",
            (username, generate_password_hash(password), role),
        )
        conn.commit()
        cur.close()
        conn.close()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 400


@app.route("/api/users/toggle/<int:uid>", methods=["POST"])
@login_required(role="admin")
def api_toggle_user(uid):
    if uid == session["user_id"]:
        return jsonify({"success": False, "message": "Tidak bisa menonaktifkan akun sendiri"}), 400
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("UPDATE users SET is_active = NOT is_active WHERE id = %s;", (uid,))
    conn.commit()
    cur.close()
    conn.close()
    return jsonify({"success": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5070, debug=True, threaded=True)
