#!/bin/sh
set -eu

log() {
    printf '%s %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

lower() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

encode() {
    printf '%s' "$1" | sed 's|/|%2f|g'
}

RABBITMQ_MANAGEMENT_URL="${RABBITMQ_MANAGEMENT_URL:-http://rabbitmq:15672}"
RABBITMQ_MANAGEMENT_USER="${RABBITMQ_MANAGEMENT_USER:-guest}"
RABBITMQ_MANAGEMENT_PASSWORD="${RABBITMQ_MANAGEMENT_PASSWORD:-guest}"

SOMBA_AMQP_HOST="${SOMBA_AMQP_HOST:-rabbitmq}"
SOMBA_AMQP_PORT="${SOMBA_AMQP_PORT:-5672}"
SOMBA_AMQP_VHOST="${SOMBA_AMQP_VHOST:-somba_v1}"
SOMBA_AMQP_USERNAME="${SOMBA_AMQP_USERNAME:-somba}"
SOMBA_AMQP_PASSWORD="${SOMBA_AMQP_PASSWORD:-somba}"
SOMBA_AMQP_TLS="$(lower "${SOMBA_AMQP_TLS:-false}")"

STATUS_EXCHANGE="${STATUS_EXCHANGE:-somba.events.status}"
INFERENCE_EXCHANGE="${INFERENCE_EXCHANGE:-somba.events.inference}"
VIDEO_EXCHANGE="${VIDEO_EXCHANGE:-somba.video}"
VIDEO_UPLOAD_QUEUE="${VIDEO_UPLOAD_QUEUE:-video.upload.requests}"
VIDEO_UPLOAD_DLQ="${VIDEO_UPLOAD_DLQ:-video.upload.dlq}"
VIDEO_UPLOAD_ROUTING_KEY="${VIDEO_UPLOAD_ROUTING_KEY:-video.upload.request}"
VIDEO_DLQ_ROUTING_KEY="${VIDEO_DLQ_ROUTING_KEY:-video.upload.dead}"
VIDEO_UPLOAD_TTL_MS="${VIDEO_UPLOAD_TTL_MS:-604800000}"
VIDEO_DECLARE_UPLOAD_QUEUE="$(lower "${VIDEO_DECLARE_UPLOAD_QUEUE:-true}")"

SOMBA_SHOVEL_ENABLE_STATUS="$(lower "${SOMBA_SHOVEL_ENABLE_STATUS:-false}")"
SOMBA_SHOVEL_ENABLE_INFERENCE="$(lower "${SOMBA_SHOVEL_ENABLE_INFERENCE:-false}")"
SOMBA_SHOVEL_ENABLE_VIDEO="$(lower "${SOMBA_SHOVEL_ENABLE_VIDEO:-false}")"
SOMBA_SHOVEL_CP_URI="${SOMBA_SHOVEL_CP_URI:-}"
SOMBA_SHOVEL_RECONNECT_MS="${SOMBA_SHOVEL_RECONNECT_MS:-5000}"
VIDEO_SHOVEL_ROUTING_KEY="${VIDEO_SHOVEL_ROUTING_KEY:-video.#}"

AUTH="${RABBITMQ_MANAGEMENT_USER}:${RABBITMQ_MANAGEMENT_PASSWORD}"
EDGE_SCHEME="amqp"
if [ "$SOMBA_AMQP_TLS" = "true" ]; then
    EDGE_SCHEME="amqps"
fi
EDGE_URI="${EDGE_SCHEME}://${SOMBA_AMQP_USERNAME}:${SOMBA_AMQP_PASSWORD}@${SOMBA_AMQP_HOST}:${SOMBA_AMQP_PORT}/${SOMBA_AMQP_VHOST}"

if [ \( "$SOMBA_SHOVEL_ENABLE_STATUS" = "true" \) ] || [ \( "$SOMBA_SHOVEL_ENABLE_INFERENCE" = "true" \) ] || [ \( "$SOMBA_SHOVEL_ENABLE_VIDEO" = "true" \) ]; then
    if [ -z "$SOMBA_SHOVEL_CP_URI" ]; then
        log "ERROR: SOMBA_SHOVEL_CP_URI must be set when shovels are enabled."
        exit 2
    fi
fi

RECONNECT_DELAY=$((SOMBA_SHOVEL_RECONNECT_MS / 1000))
if [ "$RECONNECT_DELAY" -le 0 ]; then
    RECONNECT_DELAY=1
fi

wait_for_management() {
    ready=false
    attempt=1
    while [ $attempt -le 60 ]; do
        if curl -sf -u "$AUTH" "${RABBITMQ_MANAGEMENT_URL}/api/overview" >/dev/null 2>&1; then
            ready=true
            break
        fi
        log "Waiting for RabbitMQ management API (attempt ${attempt})..."
        sleep 2
        attempt=$((attempt + 1))
    done

    if [ "$ready" != "true" ]; then
        log "ERROR: RabbitMQ management API did not become ready."
        exit 1
    fi
}

curl_put() {
    path=$1
    payload=$2
    curl -sS -u "$AUTH" \
        -H "content-type: application/json" \
        -X PUT \
        "${RABBITMQ_MANAGEMENT_URL}${path}" \
        --data "$payload" >/dev/null
}

curl_post() {
    path=$1
    payload=$2
    curl -sS -u "$AUTH" \
        -H "content-type: application/json" \
        -X POST \
        "${RABBITMQ_MANAGEMENT_URL}${path}" \
        --data "$payload" >/dev/null
}

declare_exchange() {
    name=$1
    payload='{"type":"topic","durable":true,"auto_delete":false,"internal":false,"arguments":{}}'
    curl_put "/api/exchanges/${VHOST_ENC}/${name}" "$payload"
    log "Declared exchange ${name}"
}

declare_queue() {
    name=$1
    arguments=$2
    name_enc=$(encode "$name")
    payload=$(printf '{"auto_delete":false,"durable":true,"arguments":%s}' "$arguments")
    curl_put "/api/queues/${VHOST_ENC}/${name_enc}" "$payload"
    log "Declared queue ${name}"
}

bind_queue() {
    queue=$1
    exchange=$2
    routing_key=$3
    queue_enc=$(encode "$queue")
    exchange_enc=$(encode "$exchange")
    payload=$(printf '{"routing_key":"%s","arguments":{}}' "$routing_key")
    curl_post "/api/bindings/${VHOST_ENC}/e/${exchange_enc}/q/${queue_enc}" "$payload"
    log "Bound queue ${queue} -> ${exchange} (rk=${routing_key})"
}

declare_shovel() {
    shovel_name=$1
    exchange=$2
    key=$3
    payload=$(printf '{"value":{"src-uri":"%s","src-exchange":"%s","src-exchange-key":"%s","dest-uri":"%s","dest-exchange":"%s","ack-mode":"on-confirm","delete-after":"never","prefetch-count":1000,"reconnect-delay":%s}}' \
        "$EDGE_URI" "$exchange" "$key" "$SOMBA_SHOVEL_CP_URI" "$exchange" "$RECONNECT_DELAY")
    curl_put "/api/parameters/shovel/${VHOST_ENC}/${shovel_name}" "$payload"
    log "Configured shovel ${shovel_name} (${exchange} -> CP)"
}

wait_for_management

VHOST_ENC=$(encode "$SOMBA_AMQP_VHOST")
USER_ENC=$(encode "$SOMBA_AMQP_USERNAME")

log "Declaring vhost ${SOMBA_AMQP_VHOST}"
curl_put "/api/vhosts/${VHOST_ENC}" "{}"

user_payload=$(printf '{"password":"%s","tags":""}' "$SOMBA_AMQP_PASSWORD")
log "Declaring user ${SOMBA_AMQP_USERNAME}"
curl_put "/api/users/${USER_ENC}" "$user_payload"

perm_payload='{"configure":".*","write":".*","read":".*"}'
log "Granting permissions for user ${SOMBA_AMQP_USERNAME} on vhost ${SOMBA_AMQP_VHOST}"
curl_put "/api/permissions/${VHOST_ENC}/${USER_ENC}" "$perm_payload"

declare_exchange "$STATUS_EXCHANGE"
declare_exchange "$INFERENCE_EXCHANGE"
declare_exchange "$VIDEO_EXCHANGE"

if [ "$VIDEO_DECLARE_UPLOAD_QUEUE" = "true" ]; then
    request_arguments=$(printf '{"x-dead-letter-exchange":"%s","x-dead-letter-routing-key":"%s"' \
        "$VIDEO_EXCHANGE" "$VIDEO_DLQ_ROUTING_KEY")
    if printf '%s' "$VIDEO_UPLOAD_TTL_MS" | grep -Eq '^[0-9]+$' && [ "$VIDEO_UPLOAD_TTL_MS" -gt 0 ]; then
        request_arguments=$(printf '%s,"x-message-ttl":%s' "$request_arguments" "$VIDEO_UPLOAD_TTL_MS")
    fi
    request_arguments="${request_arguments}}"

    declare_queue "$VIDEO_UPLOAD_QUEUE" "$request_arguments"
    declare_queue "$VIDEO_UPLOAD_DLQ" "{}"

    bind_queue "$VIDEO_UPLOAD_QUEUE" "$VIDEO_EXCHANGE" "$VIDEO_UPLOAD_ROUTING_KEY"
    bind_queue "$VIDEO_UPLOAD_DLQ" "$VIDEO_EXCHANGE" "$VIDEO_DLQ_ROUTING_KEY"
else
    log "Skipping video upload queue bootstrap (VIDEO_DECLARE_UPLOAD_QUEUE=${VIDEO_DECLARE_UPLOAD_QUEUE})"
fi

if [ "$SOMBA_SHOVEL_ENABLE_STATUS" = "true" ]; then
    declare_shovel "somba.status" "$STATUS_EXCHANGE" "status.#"
else
    log "Status shovel disabled via SOMBA_SHOVEL_ENABLE_STATUS"
fi

if [ "$SOMBA_SHOVEL_ENABLE_INFERENCE" = "true" ]; then
    declare_shovel "somba.inference" "$INFERENCE_EXCHANGE" "inference.#"
else
    log "Inference shovel disabled via SOMBA_SHOVEL_ENABLE_INFERENCE"
fi

if [ "$SOMBA_SHOVEL_ENABLE_VIDEO" = "true" ]; then
    declare_shovel "somba.video" "$VIDEO_EXCHANGE" "$VIDEO_SHOVEL_ROUTING_KEY"
else
    log "Video shovel disabled via SOMBA_SHOVEL_ENABLE_VIDEO"
fi

log "RabbitMQ initialization complete."
