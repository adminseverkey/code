# Dịch phụ đề cứng (Trung → Việt) trên Render

## Chạy thử trên máy
    pip install -r requirements.txt   # cần ffmpeg và font DejaVu
    python app.py                     # mở http://localhost:5000

## Đưa lên Render
1. Đẩy thư mục này lên một repo GitHub.
2. Render → New → Blueprint (hoặc Web Service, Runtime = Docker) → chọn repo.
3. Chờ build xong, mở link `.onrender.com`.

Biến môi trường: `MAX_MINUTES` (mặc định 5), `MAX_UPLOAD_MB` (mặc định 100).
