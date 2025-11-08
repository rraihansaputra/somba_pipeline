#!/bin/sh
set -eu

log() { printf '%s %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"; }
lower() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }
encode() { printf '%s' "$1" | sed 's|/|%2f|g'; }

# ---------- Inputs (sane defaults) ----------
RABBITMQ_MANAGEMENT_URL="${RABBITMQ_MANAGEMENT_URL:-http://rabbitmq:15672}"
RABBITMQ_MANAGEMENT_USER="${RABBITMQ_MANAGEMENT_USER:-guest}"
RABBITMQ_MANAGEMENT_PASSWORD="${RABBITMQ_MANAGEMENT_PASSWORD:-guest}"

SOMBA_AMQP_HOST="${SOMBA_AMQP_HOST:-rabbitmq}"
SOMBA_AMQP_PORT="${SOMBA_AMQP_PORT:-5672}"
SOMBA_AMQP_VHOST="${SOMBA_AMQP_VHOST:-somba_v1}"
SOMBA_AMQP_USERNAME="${SOMBA_AMQP_USERNAME:-somba}"
SOMBA_AMQP_PASSWORD="${SOMBA_AMQP_PASSWORD:-somba}"
SOMBA_AMQP_TLS="$(lower "${SOMBA_AMQP_TLS:-false}")"

# Edge identity used in routing keys and queue names
SOMBA_EDGE_ID="${SOMBA_EDGE_ID:-somba-edge-unknown}"

# Exchanges
STATUS_EXCHANGE="${STATUS_EXCHANGE:-somba.events.status}"
INFERENCE_EXCHANGE="${INFERENCE_EXCHANGE:-somba.events.inference}"
RECORDINGS_EXCHANGE="${RECORDINGS_EXCHANGE:-somba.events.recordings}"  # replaces somba.video
DETECTIONS_EXCHANGE="${DETECTIONS_EXCHANGE:-somba.detections}"

# Video upload queueing (local processing queues stay as-is)
VIDEO_UPLOAD_QUEUE="${VIDEO_UPLOAD_QUEUE:-video.upload.requests}"
VIDEO_UPLOAD_DLQ="${VIDEO_UPLOAD_DLQ:-video.upload.dlq}"
VIDEO_UPLOAD_ROUTING_KEY="${VIDEO_UPLOAD_ROUTING_KEY:-video.upload.request}"
VIDEO_DLQ_ROUTING_KEY="${VIDEO_DLQ_ROUTING_KEY:-video.upload.dead}"
VIDEO_UPLOAD_TTL_MS="${VIDEO_UPLOAD_TTL_MS:-604800000}"
VIDEO_DECLARE_UPLOAD_QUEUE="$(lower "${VIDEO_DECLARE_UPLOAD_QUEUE:-true}")"

# Shovel toggles + target
SOMBA_SHOVEL_ENABLE_STATUS="$(lower "${SOMBA_SHOVEL_ENABLE_STATUS:-false}")"
SOMBA_SHOVEL_ENABLE_INFERENCE="$(lower "${SOMBA_SHOVEL_ENABLE_INFERENCE:-false}")"
SOMBA_SHOVEL_ENABLE_RECORDINGS="$(lower "${SOMBA_SHOVEL_ENABLE_RECORDINGS:-false}")"  # new; replaces SOMBA_SHOVEL_ENABLE_VIDEO
SOMBA_SHOVEL_ENABLE_DETECTIONS="$(lower "${SOMBA_SHOVEL_ENABLE_DETECTIONS:-false}")"
SOMBA_SHOVEL_CP_URI="${SOMBA_SHOVEL_CP_URI:-}"
SOMBA_SHOVEL_RECONNECT_MS="${SOMBA_SHOVEL_RECONNECT_MS:-5000}"

# Buffer queue caps (bytes) + behavior
BUF_INFER_BYTES="${BUF_INFER_BYTES:-6442450944}"       # 6 GiB
BUF_STATUS_BYTES="${BUF_STATUS_BYTES:-2147483648}"      # 2 GiB
BUF_RECORDINGS_BYTES="${BUF_RECORDINGS_BYTES:-2147483648}" # 2 GiB
BUF_DETECTIONS_BYTES="${BUF_DETECTIONS_BYTES:-2147483648}" # 2 GiB
BUF_OVERFLOW="${BUF_OVERFLOW:-drop-head}"               # keep newest
BUF_MODE="${BUF_MODE:-lazy}"

# Derived
AUTH="${RABBITMQ_MANAGEMENT_USER}:${RABBITMQ_MANAGEMENT_PASSWORD}"
EDGE_SCHEME="amqp"; [ "$SOMBA_AMQP_TLS" = "true" ] && EDGE_SCHEME="amqps"
EDGE_URI="${EDGE_SCHEME}://${SOMBA_AMQP_USERNAME}:${SOMBA_AMQP_PASSWORD}@${SOMBA_AMQP_HOST}:${SOMBA_AMQP_PORT}/${SOMBA_AMQP_VHOST}"
RECONNECT_DELAY=$(( ${SOMBA_SHOVEL_RECONNECT_MS:-5000} / 1000 )); [ "$RECONNECT_DELAY" -le 0 ] && RECONNECT_DELAY=1

# Names (edge-scoped buffer queues)
Q_INFER_BUF="q.edge.${SOMBA_EDGE_ID}.inference.buffer"
Q_STATUS_BUF="q.edge.${SOMBA_EDGE_ID}.status.buffer"
Q_RECS_BUF="q.edge.${SOMBA_EDGE_ID}.recordings.buffer"
Q_DETECTIONS_BUF="q.edge.${SOMBA_EDGE_ID}.detections.buffer"

# Routing keys (edge-scoped)
RK_INFER="inference.${SOMBA_EDGE_ID}.#"
RK_STATUS="status.${SOMBA_EDGE_ID}.#"
RK_RECS="recordings.${SOMBA_EDGE_ID}.#"
RK_DETECTIONS="detection.${SOMBA_EDGE_ID}.#"

# ---------- HTTP helpers ----------
curl_put() { curl -sS -u "$AUTH" -H "content-type: application/json" -X PUT  "${RABBITMQ_MANAGEMENT_URL}$1" --data "$2" >/dev/null; }
curl_post(){ curl -sS -u "$AUTH" -H "content-type: application/json" -X POST "${RABBITMQ_MANAGEMENT_URL}$1" --data "$2" >/dev/null; }
curl_del() { curl -sS -u "$AUTH" -H "content-type: application/json" -X DELETE "${RABBITMQ_MANAGEMENT_URL}$1" >/dev/null; }

wait_for_management() {
  for attempt in $(seq 1 60); do
    if curl -sf -u "$AUTH" "${RABBITMQ_MANAGEMENT_URL}/api/overview" >/dev/null 2>&1; then return 0; fi
    log "Waiting for RabbitMQ management API (attempt ${attempt})..."
    sleep 2
  done
  log "ERROR: RabbitMQ management API did not become ready."; exit 1
}

# ---------- Declarative ops ----------
declare_vhost_user_perms() {
  VHOST_ENC=$(encode "$SOMBA_AMQP_VHOST"); USER_ENC=$(encode "$SOMBA_AMQP_USERNAME")
  log "Declaring vhost ${SOMBA_AMQP_VHOST}"; curl_put "/api/vhosts/${VHOST_ENC}" "{}"
  user_payload=$(printf '{"password":"%s","tags":""}' "$SOMBA_AMQP_PASSWORD")
  log "Declaring user ${SOMBA_AMQP_USERNAME}"; curl_put "/api/users/${USER_ENC}" "$user_payload"
  perm_payload='{"configure":".*","write":".*","read":".*"}'
  log "Granting permissions for user ${SOMBA_AMQP_USERNAME} on vhost ${SOMBA_AMQP_VHOST}"
  curl_put "/api/permissions/${VHOST_ENC}/${USER_ENC}" "$perm_payload"
}

declare_exchange() {
  name=$1
  payload='{"type":"topic","durable":true,"auto_delete":false,"internal":false,"arguments":{}}'
  curl_put "/api/exchanges/${VHOST_ENC}/$(encode "$name")" "$payload"
  log "Declared exchange ${name}"
}

declare_queue() {
  name=$1; arguments=$2
  payload=$(printf '{"auto_delete":false,"durable":true,"arguments":%s}' "$arguments")
  curl_put "/api/queues/${VHOST_ENC}/$(encode "$name")" "$payload"
  log "Declared queue ${name}"
}

bind_queue() {
  queue=$1; exchange=$2; routing_key=$3
  payload=$(printf '{"routing_key":"%s","arguments":{}}' "$routing_key")
  curl_post "/api/bindings/${VHOST_ENC}/e/$(encode "$exchange")/q/$(encode "$queue")" "$payload"
  log "Bound queue ${queue} -> ${exchange} (rk=${routing_key})"
}

# Remove any exchange-source dynamic shovels (so they don’t respawn transient amq.gen-* queues)
remove_shovel_if_exists() {
  name=$1
  curl_del "/api/parameters/shovel/${VHOST_ENC}/$(encode "$name")" || true
}

# QUEUE-SOURCE shovel (durable param)
declare_shovel_queue_source() {
  shovel_name=$1
  src_queue=$2
  dest_exchange=$3
  payload=$(printf '{"value":{"src-uri":"%s","src-queue":"%s","dest-uri":"%s","dest-exchange":"%s","ack-mode":"on-confirm","delete-after":"never","prefetch-count":1000,"reconnect-delay":%s}}' \
      "$EDGE_URI" "$src_queue" "$SOMBA_SHOVEL_CP_URI" "$dest_exchange" "$RECONNECT_DELAY")
  curl_put "/api/parameters/shovel/${VHOST_ENC}/$(encode "$shovel_name")" "$payload"
  log "Configured shovel ${shovel_name} (queue=${src_queue} -> exchange=${dest_exchange})"
}

# ---------- Bootstrap ----------
wait_for_management
VHOST_ENC=$(encode "$SOMBA_AMQP_VHOST")

# safety: if any shovel is enabled, CP URI must exist
if [ "${SOMBA_SHOVEL_ENABLE_STATUS}" = "true" ] || [ "${SOMBA_SHOVEL_ENABLE_INFERENCE}" = "true" ] || [ "${SOMBA_SHOVEL_ENABLE_RECORDINGS}" = "true" ] || [ "${SOMBA_SHOVEL_ENABLE_DETECTIONS}" = "true" ]; then
  [ -n "$SOMBA_SHOVEL_CP_URI" ] || { log "ERROR: SOMBA_SHOVEL_CP_URI must be set when shovels are enabled."; exit 2; }
fi

declare_vhost_user_perms

# Exchanges
declare_exchange "$STATUS_EXCHANGE"
declare_exchange "$INFERENCE_EXCHANGE"
declare_exchange "$RECORDINGS_EXCHANGE"
declare_exchange "$DETECTIONS_EXCHANGE"

# Local processing queues (video upload request & DLQ) – unchanged behavior
if [ "$VIDEO_DECLARE_UPLOAD_QUEUE" = "true" ]; then
  req_args=$(printf '{"x-dead-letter-exchange":"%s","x-dead-letter-routing-key":"%s"' "$RECORDINGS_EXCHANGE" "$VIDEO_DLQ_ROUTING_KEY")
  if printf '%s' "$VIDEO_UPLOAD_TTL_MS" | grep -Eq '^[0-9]+$' && [ "$VIDEO_UPLOAD_TTL_MS" -gt 0 ]; then
    req_args=$(printf '%s,"x-message-ttl":%s' "$req_args" "$VIDEO_UPLOAD_TTL_MS")
  fi
  req_args="${req_args}}"
  declare_queue "$VIDEO_UPLOAD_QUEUE" "$req_args"
  declare_queue "$VIDEO_UPLOAD_DLQ" "{}"
  bind_queue "$VIDEO_UPLOAD_QUEUE" "$RECORDINGS_EXCHANGE" "$VIDEO_UPLOAD_ROUTING_KEY"
  bind_queue "$VIDEO_UPLOAD_DLQ"   "$RECORDINGS_EXCHANGE" "$VIDEO_DLQ_ROUTING_KEY"
else
  log "Skipping video upload queue bootstrap (VIDEO_DECLARE_UPLOAD_QUEUE=${VIDEO_DECLARE_UPLOAD_QUEUE})"
fi

# ---------- Edge buffer queues (durable, lazy, bounded, newest-wins) ----------
BUF_ARGS_INFER=$(printf '{"x-queue-mode":"%s","x-max-length-bytes":%s,"x-overflow":"%s"}' "$BUF_MODE" "$BUF_INFER_BYTES" "$BUF_OVERFLOW")
BUF_ARGS_STATUS=$(printf '{"x-queue-mode":"%s","x-max-length-bytes":%s,"x-overflow":"%s"}' "$BUF_MODE" "$BUF_STATUS_BYTES" "$BUF_OVERFLOW")
BUF_ARGS_RECS=$(printf '{"x-queue-mode":"%s","x-max-length-bytes":%s,"x-overflow":"%s"}' "$BUF_MODE" "$BUF_RECORDINGS_BYTES" "$BUF_OVERFLOW")
BUF_ARGS_DETECTIONS=$(printf '{"x-queue-mode":"%s","x-max-length-bytes":%s,"x-overflow":"%s"}' "$BUF_MODE" "$BUF_DETECTIONS_BYTES" "$BUF_OVERFLOW")

declare_queue "$Q_INFER_BUF"       "$BUF_ARGS_INFER"
declare_queue "$Q_STATUS_BUF"      "$BUF_ARGS_STATUS"
declare_queue "$Q_RECS_BUF"        "$BUF_ARGS_RECS"
declare_queue "$Q_DETECTIONS_BUF"  "$BUF_ARGS_DETECTIONS"

bind_queue "$Q_INFER_BUF"       "$INFERENCE_EXCHANGE"   "$RK_INFER"
bind_queue "$Q_STATUS_BUF"      "$STATUS_EXCHANGE"      "$RK_STATUS"
bind_queue "$Q_RECS_BUF"        "$RECORDINGS_EXCHANGE"  "$RK_RECS"
bind_queue "$Q_DETECTIONS_BUF"  "$DETECTIONS_EXCHANGE"  "$RK_DETECTIONS"

# ---------- Shovels (queue → exchange) ----------
# remove any legacy exchange-source shovels first (idempotent)
remove_shovel_if_exists "somba.inference"
remove_shovel_if_exists "somba.status"
remove_shovel_if_exists "somba.video"
remove_shovel_if_exists "somba.recordings"
remove_shovel_if_exists "somba.detections"

if [ "$SOMBA_SHOVEL_ENABLE_INFERENCE" = "true" ]; then
  declare_shovel_queue_source "somba.inference"  "$Q_INFER_BUF"   "$INFERENCE_EXCHANGE"
else
  log "Inference shovel disabled via SOMBA_SHOVEL_ENABLE_INFERENCE"
fi

if [ "$SOMBA_SHOVEL_ENABLE_STATUS" = "true" ]; then
  declare_shovel_queue_source "somba.status"     "$Q_STATUS_BUF"  "$STATUS_EXCHANGE"
else
  log "Status shovel disabled via SOMBA_SHOVEL_ENABLE_STATUS"
fi

if [ "$SOMBA_SHOVEL_ENABLE_RECORDINGS" = "true" ]; then
  declare_shovel_queue_source "somba.recordings" "$Q_RECS_BUF"    "$RECORDINGS_EXCHANGE"
else
  log "Recordings shovel disabled via SOMBA_SHOVEL_ENABLE_RECORDINGS"
fi

if [ "$SOMBA_SHOVEL_ENABLE_DETECTIONS" = "true" ]; then
  declare_shovel_queue_source "somba.detections" "$Q_DETECTIONS_BUF" "$DETECTIONS_EXCHANGE"
else
  log "Detections shovel disabled via SOMBA_SHOVEL_ENABLE_DETECTIONS"
fi

log "RabbitMQ initialization complete."
