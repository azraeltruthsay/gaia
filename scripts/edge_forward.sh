#!/bin/sh
# Loopback port forwarder (docker-compose.yml: port-edge).
#
# Services on internal-only networks can't publish ports, so this container
# publishes them: it sits on the gaia-edge bridge (where the 127.0.0.1 ports
# are published) and on the internal networks, and forwards each port to its
# service by name. Listeners bind only to EDGE_IP, the gaia-edge address, so
# containers on the internal networks can't use it as a relay.
#
# FORWARDS: space-separated "listen_port:host:port" entries.
# Exits when any listener dies, so restart: unless-stopped brings all back.
set -eu

: "${EDGE_IP:?EDGE_IP is required}"
: "${FORWARDS:?FORWARDS is required}"

pids=""
for f in $FORWARDS; do
    lport="${f%%:*}"
    target="${f#*:}"
    echo "port-edge: ${EDGE_IP}:${lport} -> ${target}"
    socat "TCP-LISTEN:${lport},bind=${EDGE_IP},fork,reuseaddr,backlog=128" \
          "TCP:${target},connect-timeout=10" &
    pids="$pids $!"
done

trap 'kill $pids 2>/dev/null; exit 0' TERM INT

while :; do
    for p in $pids; do
        if ! kill -0 "$p" 2>/dev/null; then
            echo "port-edge: a listener exited (pid $p); stopping so Docker restarts it" >&2
            kill $pids 2>/dev/null || true
            exit 1
        fi
    done
    sleep 5
done
