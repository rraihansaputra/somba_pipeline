FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ca-certificates \
    curl \
    build-essential \
    libcurl4-openssl-dev \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgthread-2.0-0 \
    libgl1 \
    libglx-mesa0 \
    ffmpeg \
    rclone \
    && ffmpeg -version \
    && rclone version \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Copy the pipeline code
COPY somba_pipeline/ ./somba_pipeline/
COPY requirements.txt ./

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Create non-root user
RUN useradd --create-home --shell /bin/bash app
RUN chown -R app:app /app
USER app

# Set environment variables
ENV PYTHONPATH=/app
ENV OPENVINO_CACHE_DIR=/tmp/ov_cache
ENV WORKER_CONFIG=/app/config.json

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:9108/healthz || exit 1

# Run the worker
CMD ["python", "-m", "somba_pipeline.worker"]
