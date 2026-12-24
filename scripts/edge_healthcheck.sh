#!/bin/sh
# Healthcheck for port-edge: every FORWARDS listener is bound on EDGE_IP.
# Checks the listening sockets only; it opens no connection to the services.
set -eu
listening="$(netstat -ltn 2>/dev/null | awk '{print $4}')"
for f in $FORWARDS; do
    lport="${f%%:*}"
    echo "$listening" | grep -qx "${EDGE_IP}:${lport}" || { echo "not listening: ${lport}"; exit 1; }
done
