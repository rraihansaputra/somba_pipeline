FROM alexxit/go2rtc:latest

# Ensure ffmpeg is present so go2rtc can spawn recording producers when using
# ffmpeg-prefixed stream URLs. The upstream image used in previous revisions
# did not bundle ffmpeg, which prevented any recordings being generated.
RUN if command -v apk >/dev/null 2>&1; then \
      apk add --no-cache ffmpeg; \
    elif command -v apt-get >/dev/null 2>&1; then \
      apt-get update && \
      apt-get install -y --no-install-recommends ffmpeg && \
      rm -rf /var/lib/apt/lists/*; \
    else \
      echo "Unable to install ffmpeg on this base image" >&2 && exit 1; \
    fi
