FROM python:3.12-slim

# ffmpeg: ghép video Bilibili HD + in phụ đề (libass). fonts-dejavu-core: font có đủ dấu tiếng Việt
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates fonts-dejavu-core fontconfig \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

ENV PYTHONUNBUFFERED=1 PORT=8000
EXPOSE 8000
# Render/Railway tự cấp biến PORT
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
