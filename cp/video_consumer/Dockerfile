FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY cp/video_consumer/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY cp/video_consumer/ /app/

RUN useradd --create-home --shell /bin/bash app \
 && mkdir -p /var/lib/cp-video-consumer \
 && chown -R app:app /app /var/lib/cp-video-consumer

USER app

ENV SEGMENT_DB_PATH=/var/lib/cp-video-consumer/video_segments.db
ENV PYTHONUNBUFFERED=1

EXPOSE 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
