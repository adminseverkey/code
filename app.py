import os
import shutil
import threading
import time
import uuid

from flask import Flask, abort, jsonify, render_template, request, send_file

import processor

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "100"))
MAX_MINUTES = float(os.environ.get("MAX_MINUTES", "5"))
JOB_TTL = 60 * 60  # xóa job sau 1 giờ
JOBS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobs")
os.makedirs(JOBS_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

jobs = {}
jobs_lock = threading.Lock()
run_lock = threading.Semaphore(1)  # mỗi lần chỉ xử lý 1 video (tiết kiệm RAM)


def cleanup():
    now = time.time()
    with jobs_lock:
        old = [k for k, j in jobs.items() if now - j["created"] > JOB_TTL]
        for k in old:
            shutil.rmtree(os.path.join(JOBS_DIR, k), ignore_errors=True)
            jobs.pop(k, None)


def run_job(job_id, video_path, opts):
    job = jobs[job_id]
    workdir = os.path.join(JOBS_DIR, job_id)

    def progress(p, msg):
        job["progress"], job["message"] = round(p), msg

    job["message"] = "Đang chờ đến lượt..."
    with run_lock:
        try:
            _, _, segs = processor.process(video_path, workdir, progress=progress, **opts)
            job["segments"] = [
                {"start": a, "end": b, "src": s, "vi": v} for a, b, s, v in segs]
            job["status"] = "done"
        except Exception as e:  # noqa: BLE001
            job["status"] = "error"
            job["message"] = f"Lỗi: {e}"
            if hasattr(e, "stderr") and e.stderr:
                job["message"] += " | " + e.stderr.decode(errors="ignore")[-300:]


@app.get("/")
def index():
    return render_template("index.html", max_mb=MAX_UPLOAD_MB, max_min=MAX_MINUTES)


@app.get("/health")
def health():
    return "ok"


@app.post("/upload")
def upload():
    cleanup()
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify(error="Chưa chọn video."), 400
    job_id = uuid.uuid4().hex[:12]
    workdir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(workdir)
    video_path = os.path.join(workdir, "input" + os.path.splitext(f.filename)[1].lower())
    f.save(video_path)

    try:
        _, _, dur = processor.probe(video_path)
    except Exception:  # noqa: BLE001
        shutil.rmtree(workdir, ignore_errors=True)
        return jsonify(error="Không đọc được file video."), 400
    if dur > MAX_MINUTES * 60:
        shutil.rmtree(workdir, ignore_errors=True)
        return jsonify(error=f"Video dài quá {MAX_MINUTES:g} phút."), 400

    try:
        opts = dict(
            src_lang=request.form.get("src_lang", "zh-CN"),
            dst_lang=request.form.get("dst_lang", "vi"),
            band_top=float(request.form.get("band_top", 0.85)),
            band_bottom=float(request.form.get("band_bottom", 0.98)),
        )
    except ValueError:
        return jsonify(error="Tham số vùng phụ đề không hợp lệ."), 400
    if not (0 <= opts["band_top"] < opts["band_bottom"] <= 1):
        return jsonify(error="Vùng phụ đề không hợp lệ."), 400

    jobs[job_id] = dict(status="running", progress=0, message="Bắt đầu...",
                        created=time.time(), segments=[])
    threading.Thread(target=run_job, args=(job_id, video_path, opts), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        abort(404)
    return jsonify(status=job["status"], progress=job["progress"],
                   message=job["message"], segments=job["segments"])


@app.get("/download/<job_id>/<kind>")
def download(job_id, kind):
    job = jobs.get(job_id)
    if not job or job["status"] != "done":
        abort(404)
    name = {"video": "output.mp4", "srt": "output.srt"}.get(kind)
    if not name:
        abort(404)
    path = os.path.join(JOBS_DIR, job_id, name)
    dl = "video_vietsub.mp4" if kind == "video" else "video_vi.srt"
    return send_file(path, as_attachment=True, download_name=dl)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
