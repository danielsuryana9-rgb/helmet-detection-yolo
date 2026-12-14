"""
Sistem Deteksi Penggunaan Helm - YOLO + Flask
UAS Kecerdasan Buatan - Polinema PSDKU Kediri

Cara menjalankan:
    python app.py
Lalu buka http://127.0.0.1:5000 di browser.
"""
import os
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import (Flask, Response, abort, jsonify, render_template,
                   request)
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "models" / "best.pt"))

DEFAULT_CONF = 0.40          # ambang confidence awal
IMG_EXT = {"jpg", "jpeg", "png", "webp", "bmp"}
VID_EXT = {"mp4", "avi", "mov", "mkv", "webm"}

# Warna kotak (format BGR milik OpenCV)
COLOR_OK = (90, 158, 27)     # hijau  -> memakai helm
COLOR_BAD = (61, 38, 215)    # merah  -> tanpa helm

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024  # 300 MB
app.config["TEMPLATES_AUTO_RELOAD"] = True


@app.after_request
def inject_warning_script(response):
    """Pastikan skrip peringatan dimuat meski template browser masih lama."""
    if response.mimetype == "text/html":
        html = response.get_data(as_text=True)
        marker = "</body>"
        if "js/warning.js" not in html and marker in html:
            script = '<script src="/static/js/warning.js?v=20261215"></script>\n'
            response.set_data(html.replace(marker, script + marker))
    return response

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- model
_model = None
_model_lock = threading.Lock()


def get_model():
    """Memuat model YOLO sekali saja (lazy loading)."""
    global _model
    with _model_lock:
        if _model is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"File model tidak ditemukan: {MODEL_PATH}. "
                    "Letakkan best.pt hasil training di folder models/.")
            from ultralytics import YOLO  # import di sini agar start cepat
            _model = YOLO(str(MODEL_PATH))
        return _model


def model_status():
    if not MODEL_PATH.exists():
        return {"ready": False, "classes": [],
                "message": "File models/best.pt belum ada."}
    try:
        names = list(get_model().names.values())
        return {"ready": True, "classes": names, "message": "Model siap."}
    except Exception as exc:  # noqa: BLE001
        return {"ready": False, "classes": [], "message": str(exc)}


def is_without_helmet(class_name: str) -> bool:
    n = class_name.lower().replace("_", " ").replace("-", " ")
    return "without" in n or n.startswith("no ") or "tanpa" in n


# ------------------------------------------------------------ deteksi
def detect(frame, conf=DEFAULT_CONF):
    """Jalankan YOLO pada satu frame (array BGR).

    Return: list deteksi, dan jumlah per kelompok.
    Setiap deteksi: dict(label, confidence, without, box=[x1,y1,x2,y2]).
    """
    model = get_model()
    result = model.predict(frame, conf=conf, imgsz=640, verbose=False)[0]
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        name = model.names[cls_id]
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        detections.append({
            "label": name,
            "confidence": round(float(box.conf[0]), 3),
            "without": is_without_helmet(name),
            "box": [x1, y1, x2, y2],
        })
    counts = {
        "with_helmet": sum(1 for d in detections if not d["without"]),
        "without_helmet": sum(1 for d in detections if d["without"]),
    }
    return detections, counts


def draw(frame, detections):
    """Gambar bounding box, label, dan confidence pada frame."""
    out = frame.copy()
    thick = max(2, int(round(min(out.shape[:2]) / 250)))
    scale = max(0.5, min(out.shape[:2]) / 900)
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        color = COLOR_BAD if d["without"] else COLOR_OK
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = f'{d["label"]} {d["confidence"]:.2f}'
        (tw, th), base = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        top = max(y1 - th - base - 4, 0)
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + base + 4),
                      color, -1)
        cv2.putText(out, text, (x1 + 3, top + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    max(1, thick - 1), cv2.LINE_AA)
    return out


def get_conf():
    try:
        value = float(request.values.get("conf", DEFAULT_CONF))
    except ValueError:
        value = DEFAULT_CONF
    return min(max(value, 0.05), 0.95)


def ext_of(filename):
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


# ------------------------------------------------------------ halaman
@app.route("/")
def index():
    return render_template("index.html", status=model_status())


@app.route("/image", methods=["GET", "POST"])
def image_page():
    ctx = {"default_conf": DEFAULT_CONF, "result": None, "error": None}
    if request.method == "POST":
        file = request.files.get("file")
        conf = get_conf()
        ctx["default_conf"] = conf
        if not file or not file.filename:
            ctx["error"] = "Pilih file gambar terlebih dahulu."
        elif ext_of(file.filename) not in IMG_EXT:
            ctx["error"] = "Format tidak didukung. Gunakan JPG, PNG, atau WEBP."
        else:
            data = np.frombuffer(file.read(), np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if frame is None:
                ctx["error"] = "Gambar tidak bisa dibaca."
            else:
                try:
                    dets, counts = detect(frame, conf)
                except FileNotFoundError as exc:
                    ctx["error"] = str(exc)
                else:
                    name = f"{uuid.uuid4().hex[:10]}.jpg"
                    cv2.imwrite(str(OUTPUT_DIR / name), draw(frame, dets))
                    ctx["result"] = {
                        "image_url": f"/outputs/{name}",
                        "counts": counts,
                        "detections": dets,
                        "total": len(dets),
                    }
    return render_template("image.html", **ctx)


@app.route("/outputs/<name>")
def output_file(name):
    path = OUTPUT_DIR / secure_filename(name)
    if not path.exists():
        abort(404)
    return Response(path.read_bytes(), mimetype="image/jpeg")


# --------------------------------------------------------------- video
VIDEO_JOBS = {}   # id -> dict status


@app.route("/video", methods=["GET", "POST"])
def video_page():
    ctx = {"default_conf": DEFAULT_CONF, "job": None, "error": None}
    if request.method == "POST":
        file = request.files.get("file")
        conf = get_conf()
        ctx["default_conf"] = conf
        if not file or not file.filename:
            ctx["error"] = "Pilih file video terlebih dahulu."
        elif ext_of(file.filename) not in VID_EXT:
            ctx["error"] = "Format tidak didukung. Gunakan MP4, AVI, MOV, MKV, atau WEBM."
        elif not MODEL_PATH.exists():
            ctx["error"] = "File models/best.pt belum ada."
        else:
            job_id = uuid.uuid4().hex[:10]
            path = UPLOAD_DIR / f"{job_id}_{secure_filename(file.filename)}"
            file.save(str(path))
            VIDEO_JOBS[job_id] = {
                "path": str(path), "conf": conf, "frame": 0, "total": 0,
                "current": {"with_helmet": 0, "without_helmet": 0},
                "max": {"with_helmet": 0, "without_helmet": 0},
                "done": False,
            }
            ctx["job"] = {"id": job_id, "name": file.filename}
    return render_template("video.html", **ctx)


def video_frames(job_id):
    """Generator MJPEG: kirim frame hasil deteksi satu per satu."""
    job = VIDEO_JOBS.get(job_id)
    if not job:
        return
    cap = cv2.VideoCapture(job["path"])
    job["total"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > 960:   # kecilkan agar proses lebih ringan
                frame = cv2.resize(frame, (960, int(h * 960 / w)))
            dets, counts = detect(frame, job["conf"])
            job["frame"] += 1
            job["current"] = counts
            for k in counts:
                job["max"][k] = max(job["max"][k], counts[k])
            ok, buf = cv2.imencode(".jpg", draw(frame, dets),
                                   [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
    finally:
        cap.release()
        job["done"] = True


@app.route("/video_feed/<job_id>")
def video_feed(job_id):
    if job_id not in VIDEO_JOBS:
        abort(404)
    return Response(video_frames(job_id),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/video_stats/<job_id>")
def video_stats(job_id):
    job = VIDEO_JOBS.get(job_id)
    if not job:
        abort(404)
    return jsonify({k: job[k] for k in
                    ("frame", "total", "current", "max", "done")})


# -------------------------------------------------------------- webcam
@app.route("/webcam")
def webcam_page():
    return render_template("webcam.html", default_conf=DEFAULT_CONF)


@app.route("/api/detect_frame", methods=["POST"])
def api_detect_frame():
    """Menerima satu frame JPEG dari browser, mengembalikan hasil deteksi."""
    file = request.files.get("frame")
    if not file:
        return jsonify({"error": "frame tidak ditemukan"}), 400
    frame = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "frame tidak bisa dibaca"}), 400
    h, w = frame.shape[:2]
    t0 = time.time()
    try:
        dets, counts = detect(frame, get_conf())
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    return jsonify({
        "width": w, "height": h, "counts": counts, "detections": dets,
        "ms": int((time.time() - t0) * 1000),
    })


@app.route("/health")
def health():
    return jsonify(model_status())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
