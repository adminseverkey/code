import difflib
import os
import re
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

BASE = "/tmp/jobs"
os.makedirs(BASE, exist_ok=True)
MAX_MB = int(os.environ.get("MAX_MB", "300"))
KEEP_SECONDS = 3600

app = FastAPI()
pool = ThreadPoolExecutor(max_workers=1)  # 1 job tại một thời điểm để tiết kiệm RAM
jobs = {}
_ocr = None
CJK = re.compile(r"[\u4e00-\u9fff]")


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


def read_text(path):
    result, _ = get_ocr()(path)
    if not result:
        return ""
    result = sorted(result, key=lambda r: (round(r[0][0][1] / 20), r[0][0][0]))
    parts = [r[1] for r in result if float(r[2]) >= 0.5]
    text = " ".join(parts).strip()
    return text if CJK.search(text) else ""


def translate_all(texts):
    from deep_translator import GoogleTranslator

    tr = GoogleTranslator(source="zh-CN", target="vi")
    cache = {}
    for t in texts:
        if t in cache:
            continue
        for attempt in range(3):
            try:
                cache[t] = tr.translate(t) or t
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        else:
            cache[t] = t
    return cache


def run_job(job_id, top, bottom, fps, burn):
    j = jobs[job_id]
    d = j["dir"]
    try:
        frames = os.path.join(d, "frames")
        os.makedirs(frames, exist_ok=True)

        j.update(stage="Đang tách khung hình...", progress=3)
        h = max(bottom - top, 5) / 100
        vf = f"fps={fps},crop=iw:ih*{h}:0:ih*{top / 100}"
        sh(["ffmpeg", "-y", "-i", "in.mp4", "-vf", vf, "-q:v", "3",
            "frames/%06d.jpg"], cwd=d)
        files = sorted(os.listdir(frames))
        if not files:
            raise RuntimeError("Không tách được khung hình nào")

        # OCR + gộp các khung giống nhau thành một dòng phụ đề
        cues, cur, miss = [], None, 0
        n = len(files)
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
                    miss = 0
                else:
                    if cur:
                        cues.append(cur)
                    cur = {"start": t, "end": t + 1 / fps, "text": text}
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

        j.update(stage="Đang dịch sang tiếng Việt...", progress=78)
        cache = translate_all([c["text"] for c in cues])

        with open(os.path.join(d, "out.srt"), "w", encoding="utf-8") as f:
            for k, c in enumerate(cues, 1):
                f.write(f"{k}\n{fmt_time(c['start'])} --> {fmt_time(c['end'])}\n"
                        f"{cache[c['text']]}\n\n")
        j["has_srt"] = True

        if burn:
            j.update(stage="Đang ghép phụ đề vào video...", progress=88)
            box = (f"drawbox=x=0:y=ih*{top / 100}:w=iw:h=ih*{(bottom - top) / 100}"
                   f":color=black:t=fill")
            sub = ("subtitles=out.srt:force_style="
                   "'FontName=DejaVu Sans,FontSize=18,Alignment=2,MarginV=12,Outline=1'")
            sh(["ffmpeg", "-y", "-i", "in.mp4", "-vf", f"{box},{sub}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-c:a", "copy", "out.mp4"], cwd=d)
            j["has_video"] = True

        shutil.rmtree(frames, ignore_errors=True)
        j.update(stage="Hoàn tất", progress=100, done=True)
    except Exception as e:  # noqa: BLE001
        j.update(error=str(e), stage="Lỗi", done=True)


def cleanup():
    now = time.time()
    for name in os.listdir(BASE):
        p = os.path.join(BASE, name)
        if os.path.isdir(p) and now - os.path.getmtime(p) > KEEP_SECONDS:
            shutil.rmtree(p, ignore_errors=True)
            jobs.pop(name, None)


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    top: int = Form(80),
    bottom: int = Form(100),
    fps: int = Form(2),
    burn: bool = Form(True),
):
    cleanup()
    top = max(0, min(top, 95))
    bottom = max(top + 5, min(bottom, 100))
    fps = max(1, min(fps, 4))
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
    jobs[job_id] = {"dir": d, "stage": "Đang chờ xử lý...", "progress": 0,
                    "done": False, "error": None,
                    "has_srt": False, "has_video": False}
    pool.submit(run_job, job_id, top, bottom, fps, burn)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def status(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Không tìm thấy công việc (có thể đã hết hạn)")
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


HTML = """<!doctype html>
<html lang="vi"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dịch phụ đề cứng Trung → Việt</title>
<style>
body{font-family:system-ui,sans-serif;max-width:520px;margin:0 auto;padding:16px;line-height:1.5}
h1{font-size:1.3rem}
label{display:block;margin:12px 0 4px;font-weight:600}
input[type=file],button{width:100%;padding:10px;font-size:1rem}
button{margin-top:16px;border:0;border-radius:8px;background:#2563eb;color:#fff}
button:disabled{background:#94a3b8}
.row{display:flex;gap:8px}.row>div{flex:1}
input[type=number]{width:100%;padding:8px;font-size:1rem;box-sizing:border-box}
.bar{height:12px;background:#e2e8f0;border-radius:6px;margin-top:16px;overflow:hidden}
.bar>div{height:100%;width:0;background:#2563eb;transition:width .3s}
#msg{margin-top:8px}.err{color:#dc2626}
a.dl{display:block;margin-top:10px;padding:10px;text-align:center;background:#16a34a;color:#fff;border-radius:8px;text-decoration:none}
small{color:#64748b}
</style></head><body>
<h1>Dịch phụ đề cứng Trung → Việt</h1>
<label>Video (mp4)</label>
<input type="file" id="file" accept="video/*">
<div class="row">
  <div><label>Vùng phụ đề: từ % chiều cao</label><input type="number" id="top" value="80" min="0" max="95"></div>
  <div><label>đến %</label><input type="number" id="bottom" value="100" min="5" max="100"></div>
</div>
<small>Phụ đề thường nằm ở khoảng 80–100% phía dưới video.</small>
<label>Số khung hình/giây để quét</label>
<input type="number" id="fps" value="2" min="1" max="4">
<label><input type="checkbox" id="burn" checked> Ghép phụ đề vào video (che phụ đề cũ)</label>
<button id="go">Bắt đầu</button>
<div class="bar"><div id="p"></div></div>
<div id="msg"></div>
<div id="out"></div>
<script>
const $=id=>document.getElementById(id);
$("go").onclick=async()=>{
  const f=$("file").files[0];
  if(!f){$("msg").textContent="Hãy chọn video trước.";return;}
  $("go").disabled=true;$("out").innerHTML="";$("msg").className="";
  $("msg").textContent="Đang tải video lên...";$("p").style.width="0";
  const fd=new FormData();
  fd.append("file",f);fd.append("top",$("top").value);fd.append("bottom",$("bottom").value);
  fd.append("fps",$("fps").value);fd.append("burn",$("burn").checked);
  try{
    const r=await fetch("/upload",{method:"POST",body:fd});
    if(!r.ok){throw new Error((await r.json()).detail||"Tải lên thất bại");}
    const {job_id}=await r.json();
    const t=setInterval(async()=>{
      try{
        const s=await (await fetch("/status/"+job_id)).json();
        $("p").style.width=s.progress+"%";$("msg").textContent=s.stage;
        if(s.done){
          clearInterval(t);$("go").disabled=false;
          if(s.error){$("msg").className="err";$("msg").textContent="Lỗi: "+s
          """
