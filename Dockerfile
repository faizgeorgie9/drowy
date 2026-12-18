FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py train.py ./
COPY src ./src
COPY model ./model
COPY dataset/Sampel_img ./dataset/Sampel_img

# Default: headless inference with structured JSON events (override --source for RTSP/video)
ENTRYPOINT ["python", "app.py", "--no-display", "--json-events"]
CMD ["--source", "dataset/Sampel_img/fast blink.mp4"]
