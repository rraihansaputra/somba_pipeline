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

SOMBA_SHOVEL_ENABLE_STATUS="$(lower "${SOMBA_SHOVEL_ENABLE_STATUS:-false}")"
SOMBA_SHOVEL_ENABLE_INFERENCE="$(lower "${SOMBA_SHOVEL_ENABLE_INFERENCE:-false}")"
SOMBA_SHOVEL_CP_URI="${SOMBA_SHOVEL_CP_URI:-}"
SOMBA_SHOVEL_RECONNECT_MS="${SOMBA_SHOVEL_RECONNECT_MS:-5000}"

AUTH="${RABBITMQ_MANAGEMENT_USER}:${RABBITMQ_MANAGEMENT_PASSWORD}"
EDGE_SCHEME="amqp"
if [ "$SOMBA_AMQP_TLS" = "true" ]; then
    EDGE_SCHEME="amqps"
fi
EDGE_URI="${EDGE_SCHEME}://${SOMBA_AMQP_USERNAME}:${SOMBA_AMQP_PASSWORD}@${SOMBA_AMQP_HOST}:${SOMBA_AMQP_PORT}/${SOMBA_AMQP_VHOST}"

if [ \( "$SOMBA_SHOVEL_ENABLE_STATUS" = "true" \) ] || [ \( "$SOMBA_SHOVEL_ENABLE_INFERENCE" = "true" \) ]; then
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

declare_exchange() {
    name=$1
    payload='{"type":"topic","durable":true,"auto_delete":false,"internal":false,"arguments":{}}'
    curl_put "/api/exchanges/${VHOST_ENC}/${name}" "$payload"
    log "Declared exchange ${name}"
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

log "RabbitMQ initialization complete."
