FROM python:3.11-slim

# Install system deps for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download YOLOv8n weights
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

ENTRYPOINT ["python", "run.py"]
CMD ["--help"]
