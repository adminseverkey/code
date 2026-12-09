"""Pipeline: OCR phụ đề cứng -> dịch -> che phụ đề cũ -> ghép phụ đề mới."""
import glob
import os
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageFont
from deep_translator import GoogleTranslator
from rapidocr_onnxruntime import RapidOCR

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_DIR = "/usr/share/fonts/truetype/dejavu"
FPS = 4

_ocr = None


def get_ocr():
    global _ocr
    if _ocr is None:
        _ocr = RapidOCR()
    return _ocr


def sh(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def probe(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration",
         "-of", "csv=p=0:s=,", path]).decode().split()
    # dòng 1: width,height ; dòng 2: duration
    w, h = out[0].split(",")[:2]
    dur = float(out[1].split(",")[-1]) if len(out) > 1 else 0.0
    return int(w), int(h), dur


def srt_time(t):
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}"


def ass_time(t):
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def similar(a, b):
    if a == b:
        return True
    common = sum(1 for ch in a if ch in b)
    return common / max(len(a), len(b)) >= 0.8


def process(video, workdir, src_lang="zh-CN", dst_lang="vi",
            band_top=0.85, band_bottom=0.98, progress=lambda p, m: None):
    W, H, dur = probe(video)
    frames_dir = os.path.join(workdir, "frames")
    shutil.rmtree(frames_dir, ignore_errors=True)
    os.makedirs(frames_dir)

    progress(2, "Đang tách khung hình...")
    y0, y1 = int(H * band_top), int(H * band_bottom)
    # Chỉ cắt vùng phụ đề ngay từ ffmpeg để tiết kiệm RAM và đĩa
    sh(["ffmpeg", "-v", "error", "-i", video,
        "-vf", f"fps={FPS},crop={W}:{y1 - y0}:0:{y0}",
        "-q:v", "3", os.path.join(frames_dir, "%05d.jpg")])
    files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not files:
        raise RuntimeError("Không tách được khung hình từ video.")

    ocr = get_ocr()
    frames = []
    for i, f in enumerate(files):
        res, _ = ocr(np.array(Image.open(f)))
        items = [(b, t) for b, t, c in (res or []) if float(c) >= 0.8 and t.strip()]
        if items:
            items.sort(key=lambda it: min(p[0] for p in it[0]))
            text = "".join(t for _, t in items)
            x0 = min(p[0] for b, _ in items for p in b)
            x1 = max(p[0] for b, _ in items for p in b)
            frames.append((text, x0, x1))
        else:
            frames.append(None)
        if i % 10 == 0:
            progress(5 + 55 * i / len(files), f"Nhận dạng chữ {i}/{len(files)}")

    segments = []  # [start, end, text, x0, x1]
    for i, fr in enumerate(frames):
        if fr is None:
            continue
        t = i / FPS
        text, x0, x1 = fr
        if segments and similar(segments[-1][2], text) and t - segments[-1][1] <= 3.0 / FPS:
            s = segments[-1]
            s[1] = t + 1.0 / FPS
            s[3], s[4] = min(s[3], x0), max(s[4], x1)
            if len(text) > len(s[2]):
                s[2] = text
        else:
            segments.append([t, t + 1.0 / FPS, text, x0, x1])
    segments = [s for s in segments if s[1] - s[0] >= 0.4]
    if not segments:
        raise RuntimeError("Không tìm thấy phụ đề trong vùng đã chọn. "
                           "Thử đổi vị trí vùng phụ đề.")

    progress(62, "Đang dịch...")
    tr = GoogleTranslator(source=src_lang, target=dst_lang)
    for n, s in enumerate(segments):
        try:
            s.append(tr.translate(s[2]) or s[2])
        except Exception:
            s.append(s[2])
        progress(62 + 13 * (n + 1) / len(segments), f"Đang dịch {n + 1}/{len(segments)}")

    srt_path = os.path.join(workdir, "output.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for n, s in enumerate(segments, 1):
            f.write(f"{n}\n{srt_time(s[0])} --> {srt_time(s[1])}\n{s[5]}\n\n")

    progress(77, "Đang ghép phụ đề vào video...")
    fsize = int(H * 0.05)
    font = ImageFont.truetype(FONT, fsize)
    cy = (y0 + y1) // 2
    boxh = int(fsize * 1.7)
    boxes, events = [], []
    for a, b, _, x0, x1, vi in segments:
        w = max(x1 - x0, font.getlength(vi) + 30) + 30
        cx = (x0 + x1) / 2
        bx = int(max(0, cx - w / 2))
        bw = int(min(W - bx, w))
        boxes.append(f"drawbox=x={bx}:y={cy - boxh // 2}:w={bw}:h={boxh}:"
                     f"color=black@0.9:t=fill:enable='between(t,{a:.2f},{b:.2f})'")
        text = vi.replace("\n", " ").replace("{", "(").replace("}", ")")
        events.append(f"Dialogue: 1,{ass_time(a)},{ass_time(b)},Default,,0,0,0,,"
                      f"{{\\pos({W // 2},{cy})}}{text}")

    ass = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\n\n"
           "[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
           "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,"
           "Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
           f"Style: Default,DejaVu Sans,{fsize},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
           "-1,0,0,0,100,100,0,0,1,2.5,0,5,10,10,10,1\n\n"
           "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
           + "\n".join(events) + "\n")
    ass_path = os.path.join(workdir, "sub.ass")
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass)

    out_video = os.path.join(workdir, "output.mp4")
    # Dùng filter_script để tránh lỗi dòng lệnh quá dài khi có nhiều dòng phụ đề
    script = os.path.join(workdir, "filters.txt")
    with open(script, "w") as f:
        f.write(",".join(boxes) + f",ass=sub.ass:fontsdir={FONT_DIR}")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", os.path.abspath(video),
         "-filter_script:v", "filters.txt",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
         "-c:a", "copy", "output.mp4"],
        check=True, capture_output=True, cwd=workdir)

    shutil.rmtree(frames_dir, ignore_errors=True)
    progress(100, "Hoàn tất")
    return out_video, srt_path, [(s[0], s[1], s[2], s[5]) for s in segments]
