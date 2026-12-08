import difflib
import os
import re
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

BASE = "/tmp/jobs"
os.makedirs(BASE, exist_ok=True)
MAX_MB = int(os.environ.get("MAX_MB", "300"))
KEEP_SECONDS = 3600

app = FastAPI()
pool = ThreadPoolExecutor(max_workers=1)
jobs = {}
_ocr = None
CJK = re.compile(r"[\u4e00-\u9fff]")
PREVIEW_MAX = 40


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def sh(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:] or "ffmpeg lỗi")


def fmt_time(sec):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def probe_duration(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True,
    )
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def auto_fps(duration):
    if duration <= 0:
        return 2
    if duration < 120:
        return 4
    if duration < 600:
        return 3
    if duration < 1800:
        return 2
    return 1


def read_text(path):
    result, _ = get_ocr()(path)
    if not result:
        return ""
    result = sorted(result, key=lambda r: (round(r[0][0][1] / 20), r[0][0][0]))
    parts = [r[1] for r in result if float(r[2]) >= 0.5]
    text = " ".join(parts).strip()
    return text if CJK.search(text) else ""


def push_preview(j, src, dst):
    j["translated"] += 1
    j["preview"].append({"src": src, "dst": dst})
    if len(j["preview"]) > PREVIEW_MAX:
        j["preview"] = j["preview"][-PREVIEW_MAX:]
    if j["total_cues"]:
        j["progress"] = 78 + int(20 * j["translated"] / j["total_cues"])


def push_found(j, text, t):
    j["found_count"] += 1
    j["found_preview"].append({"text": text, "t": round(t, 1)})
    if len(j["found_preview"]) > PREVIEW_MAX:
        j["found_preview"] = j["found_preview"][-PREVIEW_MAX:]


def translate_all(texts, j):
    from deep_translator import GoogleTranslator

    tr = GoogleTranslator(source="zh-CN", target="vi")
    cache = {}
    j["total_cues"] = len(texts)
    for idx, t in enumerate(texts):
        if t in cache:
            j["translated"] = idx + 1
            if j["total_cues"]:
                j["progress"] = 78 + int(20 * j["translated"] / j["total_cues"])
            continue
        j["stage"] = f"Đang dịch câu {idx + 1}/{len(texts)}..."
        for attempt in range(3):
            try:
                cache[t] = tr.translate(t) or t
                break
            except Exception:
                time.sleep(1.2 * (attempt + 1))
        else:
            cache[t] = t
        push_preview(j, t, cache[t])
        time.sleep(0.05)
    return cache


def run_job(job_id, top, bottom, burn):
    j = jobs[job_id]
    d = j["dir"]
    try:
        duration = probe_duration(os.path.join(d, "in.mp4"))
        fps = auto_fps(duration)
        j["fps"] = fps

        frames = os.path.join(d, "frames")
        os.makedirs(frames, exist_ok=True)

        j.update(phase="extract",
                 stage=f"Đang tách khung hình (quét {fps} fps)...", progress=3)
        h = max(bottom - top, 5) / 100
        vf = f"fps={fps},crop=iw:ih*{h}:0:ih*{top / 100}"
        sh(["ffmpeg", "-y", "-i", "in.mp4", "-vf", vf, "-q:v", "3",
            "frames/%06d.jpg"], cwd=d)
        files = sorted(os.listdir(frames))
        if not files:
            raise RuntimeError("Không tách được khung hình nào")

        cues, cur, miss = [], None, 0
        n = len(files)
        j["phase"] = "ocr"
        for i, name in enumerate(files):
            j.update(stage=f"Đang nhận dạng chữ ({i + 1}/{n})...",
                     progress=5 + int(70 * i / n))
            t = i / fps
            text = read_text(os.path.join(frames, name))
            if text:
                if cur and difflib.SequenceMatcher(None, cur["text"], text).ratio() > 0.8:
                    cur["end"] = t + 1 / fps
                    if len(text) > len(cur["text"]):
                        cur["text"] = text
                        push_found(j, text, t)   # câu dài hơn -> cập nhật preview
                    miss = 0
                else:
                    if cur:
                        cues.append(cur)
                    cur = {"start": t, "end": t + 1 / fps, "text": text}
                    push_found(j, text, t)       # câu mới
                    miss = 0
            elif cur:
                miss += 1
                if miss > 1:
                    cues.append(cur)
                    cur, miss = None, 0
            os.remove(os.path.join(frames, name))
        if cur:
            cues.append(cur)
        if not cues:
            raise RuntimeError("Không tìm thấy phụ đề tiếng Trung. Hãy chỉnh lại vùng phụ đề.")

        for k, c in enumerate(cues):
            if k + 1 < len(cues):
                c["end"] = min(c["end"], cues[k + 1]["start"])
            c["end"] = max(c["end"], c["start"] + 0.5)

        j.update(phase="translate",
                 stage="Đang dịch sang tiếng Việt...", progress=78,
                 total_cues=len(cues), translated=0, preview=[])
        cache = translate_all([c["text"] for c in cues], j)

        with open(os.path.join(d, "out.srt"), "w", encoding="utf-8") as f:
            for k, c in enumerate(cues, 1):
                f.write(f"{k}\n{fmt_time(c['start'])} --> {fmt_time(c['end'])}\n"
                        f"{cache[c['text']]}\n\n")
        j["has_srt"] = True

        if burn:
            j.update(phase="burn", stage="Đang ghép phụ đề vào video...", progress=92)
            box = (f"drawbox=x=0:y=ih*{top / 100}:w=iw:h=ih*{(bottom - top) / 100}"
                   f":color=black:t=fill")
            sub = ("subtitles=out.srt:force_style="
                   "'FontName=DejaVu Sans,FontSize=18,Alignment=2,MarginV=12,Outline=1'")
            sh(["ffmpeg", "-y", "-i", "in.mp4", "-vf", f"{box},{sub}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-c:a", "copy", "out.mp4"], cwd=d)
            j["has_video"] = True

        shutil.rmtree(frames, ignore_errors=True)
        j.update(phase="done", stage="Hoàn tất", progress=100, done=True)
    except Exception as e:
        j.update(error=str(e), stage="Lỗi", done=True)


def cleanup():
    now = time.time()
    for name in os.listdir(BASE):
        p = os.path.join(BASE, name)
        if not os.path.isdir(p):
            continue
        job = jobs.get(name)
        if job and not job.get("done"):
            continue  # đang chạy, không xóa
        if now - os.path.getmtime(p) > KEEP_SECONDS:
            shutil.rmtree(p, ignore_errors=True)
            jobs.pop(name, None)


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    top: int = Form(80),
    bottom: int = Form(100),
    burn: bool = Form(True),
):
    cleanup()
    top = max(0, min(top, 95))
    bottom = max(top + 5, min(bottom, 100))
    job_id = uuid.uuid4().hex[:12]
    d = os.path.join(BASE, job_id)
    os.makedirs(d)
    size = 0
    with open(os.path.join(d, "in.mp4"), "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_MB * 1024 * 1024:
                f.close()
                shutil.rmtree(d, ignore_errors=True)
                raise HTTPException(413, f"Video quá lớn (tối đa {MAX_MB}MB)")
            f.write(chunk)
    jobs[job_id] = {
        "dir": d, "phase": "queued", "stage": "Đang chờ xử lý...", "progress": 0,
        "done": False, "error": None, "has_srt": False, "has_video": False,
        "fps": 0,
        "total_cues": 0, "translated": 0, "preview": [],
        "found_count": 0, "found_preview": [],
    }
    pool.submit(run_job, job_id, top, bottom, burn)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def status(job_id: str):
    j = jobs.get(job_id)
    if not j:
        return JSONResponse(
            status_code=404,
            content={"detail": "Không tìm thấy công việc (có thể đã hết hạn)",
                     "gone": True},
        )
    return {k: v for k, v in j.items() if k != "dir"}


@app.get("/download/{job_id}/{kind}")
def download(job_id: str, kind: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Không tìm thấy công việc")
    if kind == "srt" and j["has_srt"]:
        return FileResponse(os.path.join(j["dir"], "out.srt"),
                            filename="phude_vi.srt", media_type="text/plain")
    if kind == "video" and j["has_video"]:
        return FileResponse(os.path.join(j["dir"], "out.mp4"),
                            filename="video_vietsub.mp4", media_type="video/mp4")
    raise HTTPException(404, "Chưa có file")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


HTML = r"""<!doctype html>
<html lang="vi"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dịch phụ đề cứng Trung → Việt</title>
<style>
:root{--blue:#2563eb;--purple:#7c3aed;--green:#16a34a;--bg:#f8fafc}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,sans-serif;max-width:560px;margin:0 auto;
  padding:16px;line-height:1.5;background:var(--bg);color:#0f172a}
h1{font-size:1.25rem;text-align:center;margin:.2rem 0 1rem}
h1 span{background:linear-gradient(90deg,var(--blue),var(--purple));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
label{display:block;margin:12px 0 4px;font-weight:600;font-size:.92rem}
input[type=file],button{width:100%;padding:12px;font-size:1rem;border-radius:10px;
  border:1px solid #cbd5e1}
button{margin-top:16px;border:0;background:var(--blue);color:#fff;font-weight:600;
  cursor:pointer;transition:transform .15s, background .2s}
button:active{transform:scale(.98)}
button:disabled{background:#94a3b8;cursor:not-allowed}
button.working{background:linear-gradient(90deg,#2563eb,#4f46e5,#7c3aed,#2563eb);
  background-size:300% 100%;animation:slide 2s linear infinite}
@keyframes slide{to{background-position:300% 0}}
.row{display:flex;gap:8px}.row>div{flex:1}
input[type=number]{width:100%;padding:9px;font-size:1rem;border-radius:8px;
  border:1px solid #cbd5e1}
.bar{height:14px;background:#e2e8f0;border-radius:8px;margin-top:10px;
  overflow:hidden;position:relative}
.bar>div{height:100%;width:0;border-radius:8px;transition:width .5s ease;
  background:linear-gradient(90deg,var(--blue),var(--purple));position:relative}
.bar>div::after{content:"";position:absolute;inset:0;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.5),transparent);
  animation:shimmer 1.4s infinite}
@keyframes shimmer{from{transform:translateX(-100%)}to{transform:translateX(100%)}}
#msg{margin-top:10px;font-size:.9rem;color:#475569;min-height:1.2em;display:flex;
  align-items:center;gap:8px}
#msg.working::before{content:"";width:14px;height:14px;border:2px solid #cbd5e1;
  border-top-color:var(--blue);border-radius:50%;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
#msg.err{color:#dc2626}
#msg.err::before{display:none}
a.dl{display:block;margin-top:12px;padding:12px;text-align:center;background:var(--green);
  color:#fff;border-radius:10px;text-decoration:none;font-weight:600;
  animation:pop .35s cubic-bezier(.18,1.4,.4,1)}
a.dl.video{background:#0ea5e9}
a.dl:hover{filter:brightness(1.08)}
@keyframes pop{from{opacity:0;transform:translateY(8px) scale(.96)}to{opacity:1;transform:none}}
small{color:#64748b;font-size:.8rem}
.panel{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;
  margin-top:14px;animation:pop .35s ease}
.panel h3{margin:0 0 8px;font-size:.95rem;display:flex;justify-content:space-between;
  align-items:center;gap:6px}
.panel h3 .badge{font-size:.75rem;padding:2px 8px;border-radius:99px;font-weight:600;
  white-space:nowrap}
.panel.ocr h3 .badge{background:#fff7ed;color:#c2410c}
.panel.tr  h3 .badge{background:#eff6ff;color:var(--blue)}
.panel.ocr .bar>div{background:linear-gradient(90deg,#f97316,#c2410c)}
.plist{max-height:260px;overflow-y:auto;display:flex;flex-direction:column;gap:8px;
  margin-top:8px;padding-right:2px}
.cue{background:#f8fafc;border-left:3px solid var(--blue);border-radius:8px;
  padding:8px 10px;font-size:.88rem;animation:slidein .35s ease}
.panel.ocr .cue{border-left-color:#f97316}
.cue .src{color:#64748b;font-size:.82rem;margin-bottom:2px}
.cue .dst{color:#0f172a;font-weight:500}
.cue .time{font-size:.7rem;color:#94a3b8;float:right;font-variant-numeric:tabular-nums}
@keyframes slidein{from{opacity:0;transform:translateX(-10px)}to{opacity:1;transform:none}}
.counter{font-size:.8rem;color:#475569;margin-top:6px;display:flex;
  justify-content:space-between}
.chk{display:flex;align-items:center;gap:8px;margin-top:12px;font-size:.9rem}
.chk input{width:auto}
</style></head><body>
<h1>Dịch phụ đề cứng <span>Trung → Việt</span></h1>
<label>Video (mp4)</label>
<input type="file" id="file" accept="video/*">
<div class="row">
  <div><label>Vùng phụ đề: từ % chiều cao</label>
    <input type="number" id="top" value="80" min="0" max="95"></div>
  <div><label>đến %</label>
    <input type="number" id="bottom" value="100" min="5" max="100"></div>
</div>
<small>Phụ đề thường nằm ở khoảng 80–100% phía dưới video.</small>
<div class="chk"><input type="checkbox" id="burn" checked>
  <label for="burn" style="margin:0">Ghép phụ đề vào video (che phụ đề cũ)</label></div>
<button id="go">Bắt đầu dịch</button>
<div class="bar"><div id="p"></div></div>
<div id="msg"></div>
<div id="out"></div>

<script>
const $ = id => document.getElementById(id);
let pollTimer = null;

function setWorking(on){
  $("msg").className = on ? "working" : "";
  $("go").classList.toggle("working", on);
}

$("go").onclick = async () => {
  const f = $("file").files[0];
  if (!f) { $("msg").className = "err"; $("msg").textContent = "Hãy chọn video trước."; return; }
  $("go").disabled = true;
  $("out").innerHTML = "";
  $("msg").className = "working";
  $("msg").textContent = "Đang tải video lên...";
  $("p").style.width = "0%";

  const fd = new FormData();
  fd.append("file", f);
  fd.append("top", $("top").value);
  fd.append("bottom", $("bottom").value);
  fd.append("burn", $("burn").checked);

  try {
    const r = await fetch("/upload", { method: "POST", body: fd });
    const raw = await r.text();
    if (!r.ok) {
      let msg = "Tải lên thất bại";
      try { msg = (JSON.parse(raw).detail) || msg; } catch (_) {}
      throw new Error(msg);
    }
    const { job_id } = JSON.parse(raw);
    startPolling(job_id);
  } catch (e) {
    setWorking(false);
    $("go").disabled = false;
    $("msg").className = "err";
    $("msg").textContent = "Lỗi: " + e.message;
  }
};

function startPolling(jobId){
  let failCount = 0;
  pollTimer = setInterval(async () => {
    let r, raw, s;
    try {
      r = await fetch("/status/" + jobId, { cache: "no-store" });
      raw = await r.text();
      s = raw ? JSON.parse(raw) : null;
    } catch (e) {
      failCount++;
      if (failCount >= 5) {
        clearInterval(pollTimer);
        $("go").disabled = false;
        setWorking(false);
        $("msg").className = "err";
        $("msg").textContent = "Mất kết nối tới server. Hãy tải lại trang.";
      }
      return;
    }
    failCount = 0;

    if (r.status === 404 || (s && s.gone)) {
      clearInterval(pollTimer);
      $("go").disabled = false;
      setWorking(false);
      $("msg").className = "err";
      $("msg").textContent = "Công việc đã hết hạn hoặc không tồn tại. Hãy tải video lại.";
      return;
    }

    if (!r.ok || !s) {
      failCount++;
      if (failCount >= 5) {
        clearInterval(pollTimer);
        $("go").disabled = false;
        setWorking(false);
        $("msg").className = "err";
        $("msg").textContent = "Server trả dữ liệu không hợp lệ. Hãy thử lại.";
      }
      return;
    }

    $("p").style.width = s.progress + "%";
    $("msg").textContent = s.stage;
    setWorking(!s.done);
    renderPanels(s);

    if (s.done) {
      clearInterval(pollTimer);
      $("go").disabled = false;
      setWorking(false);
      if (s.error) {
        $("msg").className = "err";
        $("msg").textContent = "Lỗi: " + s.error;
        return;
      }
      let out = "";
      if (s.has_srt)   out += `<a class="dl" href="/download/${jobId}/srt" download>⬇ Tải phụ đề .srt</a>`;
      if (s.has_video) out += `<a class="dl video" href="/download/${jobId}/video" download>⬇ Tải video đã ghép sub</a>`;
      $("out").insertAdjacentHTML("afterbegin", out);
    }
  }, 900);
}

function renderPanels(s){
  let html = "";

  // Panel 1: câu tiếng Trung tìm thấy được (OCR)
  if (s.found_count > 0) {
    const ocrPct = s.phase === "ocr" ? Math.min(99, s.progress) : 100;
    html += `<div class="panel ocr">
      <h3>Đã tìm thấy phụ đề <span class="badge">${s.found_count} câu</span></h3>
      <div class="bar"><div style="width:${ocrPct}%"></div></div>
      <div class="counter"><span>Quét ${s.fps} fps</span>
        <span>${s.phase === "ocr" ? ocrPct + "%" : "hoàn tất quét"}</span></div>
      <div class="plist">`;
    for (const c of [...s.found_preview].reverse()) {
      html += `<div class="cue">
        <span class="time">${c.t}s</span>
        <div class="src">${escapeHtml(c.text)}</div>
      </div>`;
    }
    html += `</div></div>`;
  }

  // Panel 2: câu đã dịch sang tiếng Việt
  if (s.total_cues > 0) {
    const pct = Math.round(100 * s.translated / s.total_cues);
    html += `<div class="panel tr">
      <h3>Đã dịch <span class="badge">${s.translated}/${s.total_cues} câu</span></h3>
      <div class="bar"><div style="width:${pct}%"></div></div>
      <div class="counter"><span>${pct}% hoàn thành</span>
        <span>${s.translated}/${s.total_cues}</span></div>
      <div class="plist">`;
    for (const c of [...s.preview].reverse()) {
      html += `<div class="cue">
        <div class="src">${escapeHtml(c.src)}</div>
        <div class="dst">${escapeHtml(c.dst)}</div>
      </div>`;
    }
    html += `</div></div>`;
  }

  const out = $("out");
  // giữ lại các nút tải (nếu đã render trước đó)
  const downloads = out.querySelectorAll("a.dl");
  out.innerHTML = html;
  downloads.forEach(a => out.insertAdjacentElement("afterbegin", a));
}

function escapeHtml(t){
  return String(t).replace(/[&<>"']/g, m =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}
</script>
</body></html>
"""
