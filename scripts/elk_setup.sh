#!/bin/bash
# One-shot setup for Elasticsearch's built-in users (docker-compose.yml: elk-setup).
#
# Runs after Elasticsearch is healthy, as the elastic user (password from the
# elasticsearch_password secret), and sets kibana_system's password from the
# kibana_system_password secret. Safe to run again: it only sets the password.
# Passwords travel on stdin (curl -K -), never on a command line.
set -euo pipefail

ES_URL="${ES_URL:-http://elasticsearch:9200}"
ES_PW_FILE="${ES_PW_FILE:-/run/secrets/elasticsearch_password}"
KIBANA_PW_FILE="${KIBANA_PW_FILE:-/run/secrets/kibana_system_password}"

read_secret() {
    local f="$1" v
    if [[ ! -r "$f" ]]; then
        echo "elk-setup: cannot read $f" >&2
        exit 2
    fi
    v="$(tr -d '\r\n' < "$f")"
    # Letters and digits only: the value goes into curl config and JSON unescaped.
    if [[ ! "$v" =~ ^[A-Za-z0-9]{16,}$ ]]; then
        echo "elk-setup: $f must be 16+ letters/digits (e.g. openssl rand -hex 24)" >&2
        exit 2
    fi
    printf '%s' "$v"
}

ES_PW="$(read_secret "$ES_PW_FILE")"
KIBANA_PW="$(read_secret "$KIBANA_PW_FILE")"

es() {
    # es METHOD PATH [JSON]: one authenticated call; prints the HTTP status.
    local method="$1" path="$2" body="${3:-}"
    {
        printf 'user = "elastic:%s"\n' "$ES_PW"
        printf 'request = "%s"\n' "$method"
        printf 'url = "%s%s"\n' "$ES_URL" "$path"
        printf 'header = "Content-Type: application/json"\n'
        if [[ -n "$body" ]]; then printf 'data = "%s"\n' "${body//\"/\\\"}"; fi
    } | curl -s -o /dev/null -w '%{http_code}' --max-time 15 -K -
}

for i in $(seq 1 60); do
    code="$(es GET /_security/_authenticate || true)"
    [[ "$code" == "200" ]] && break
    if [[ "$code" == "401" ]]; then
        echo "elk-setup: Elasticsearch refused the elastic password (401)." >&2
        echo "elk-setup: if the data volume already has a .security index, the" >&2
        echo "elk-setup: secret must match the password set there." >&2
        exit 1
    fi
    sleep 2
done
[[ "${code:-}" == "200" ]] || { echo "elk-setup: Elasticsearch not reachable at $ES_URL" >&2; exit 1; }

code="$(es POST /_security/user/kibana_system/_password "{\"password\":\"$KIBANA_PW\"}")"
if [[ "$code" != "200" ]]; then
    echo "elk-setup: setting kibana_system's password returned HTTP $code" >&2
    exit 1
fi
echo "elk-setup: kibana_system password set"
