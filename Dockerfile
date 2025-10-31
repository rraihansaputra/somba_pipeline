# Base image: OpenVINO runtime with GPU/NPU/OpenCL runtime bits
FROM openvino/ubuntu24_runtime:2025.3.0

# ----- System deps you had -----
# (ffmpeg, rclone, GL libs, build tools if you still compile extras)
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    build-essential \
    libcurl4-openssl-dev \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgthread-2.0-0 \
    libgl1 \
    libglx-mesa0 \
    ffmpeg \
    rclone \
 && ffmpeg -version \
 && rclone version \
 && rm -rf /var/lib/apt/lists/*

# The OpenVINO runtime image already sets up a Python venv at /opt/venv and puts it on PATH
# Install ONNX Runtime (OpenVINO EP) + your app requirements
WORKDIR /app
COPY requirements.txt ./

# Install onnxruntime-openvino FIRST to let it pin/provide compatible deps,
# then your requirements. If your requirements also include onnxruntime*,
# keep only onnxruntime-openvino to avoid conflicts.
# after: COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip \
 && python -m pip install --no-cache-dir -r requirements.txt \
 && python -m pip install --no-cache-dir --force-reinstall --no-deps onnxruntime-openvino==1.23.0 \
 && python - <<'PY'
import onnxruntime as ort
print("ORT providers at build time:", ort.get_available_providers())
PY

# Copy your code
COPY somba_pipeline/ ./somba_pipeline/

# Create non-root user (note: group IDs for `video`/`render` inside the container
# won't match host GIDs; you'll still pass --group-add at runtime)
RUN useradd --create-home --shell /bin/bash app \
 && chown -R app:app /app
USER app

# ----- Runtime env -----
ENV PYTHONPATH=/app
ENV OPENVINO_CACHE_DIR=/tmp/ov_cache
ENV WORKER_CONFIG=/app/config.json
# Force OpenVINO EP to target GPU by default (you can override at runtime)
ENV OPENVINO_DEVICE_TYPE=GPU
ENV OV_LOG_LEVEL=WARNING

# Health check (same as your original)
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD curl -f http://localhost:9108/healthz || exit 1

# Entrypoint
CMD ["python", "-m", "somba_pipeline.worker"]
