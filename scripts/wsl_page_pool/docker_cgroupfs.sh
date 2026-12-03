#!/usr/bin/env bash
# 9w60: switch Docker to the cgroupfs driver so `systemctl daemon-reload`
# stops cutting GPU access in running containers ("GPU access blocked by the
# operating system"). With the systemd driver, systemd owns each container's
# cgroup and a daemon-reload rewrites its device rules; with cgroupfs it
# doesn't own them. NVIDIA's documented workaround.
#
# WSL only (/etc/docker/daemon.json is per-OS; Arch's Docker is untouched).
# Run with sudo. Restarts Docker: every container stops and comes back.
set -euo pipefail

CONF=/etc/docker/daemon.json
GPU_CONTAINERS="gaia-core gaia-prime gaia-audio gaia-orchestrator gaia-study gaia-core-candidate"

[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
grep -qi microsoft /proc/version || { echo "WSL only"; exit 1; }

# Containers running now that have no restart policy won't come back by themselves.
NO_POLICY=$(docker ps --format '{{.Names}}' | while read -r n; do
  [ "$(docker inspect -f '{{.HostConfig.RestartPolicy.Name}}' "$n")" = no ] && echo "$n"; done || true)

echo "== park GAIA (clean save of Core's context before the stop)"
curl -sf -XPOST http://localhost:6410/consciousness/park -H 'content-type: application/json' -d '{}' >/dev/null || echo "   (park request failed; continuing)"
for _ in $(seq 1 60); do
  s=$(curl -sf http://localhost:6410/lifecycle/state | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["state"], any(t.get("loading") for t in (d.get("tiers") or {}).values()))' 2>/dev/null || echo "? ?")
  [ "$s" = "parked False" ] && break; sleep 2; done
echo "   state: $s"

echo "== daemon.json"
cp -a "$CONF" "$CONF.bak-9w60"
python3 - "$CONF" <<'EOF'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
opts = [o for o in d.get("exec-opts", []) if not o.startswith("native.cgroupdriver=")]
d["exec-opts"] = opts + ["native.cgroupdriver=cgroupfs"]
json.dump(d, open(p, "w"), indent=4)
EOF
dockerd --validate --config-file "$CONF" || { cp -a "$CONF.bak-9w60" "$CONF"; echo "invalid config; restored"; exit 1; }

echo "== restart Docker"
systemctl restart docker
echo "   driver: $(docker info -f '{{.CgroupDriver}}')"
for n in $NO_POLICY; do docker start "$n" >/dev/null && echo "   started $n (no restart policy)"; done

echo "== wait for GPU containers"
for c in $GPU_CONTAINERS; do
  for _ in $(seq 1 60); do docker exec "$c" true 2>/dev/null && break; sleep 2; done
done

check() {
  local bad=0
  for c in $GPU_CONTAINERS; do
    if out=$(docker exec "$c" nvidia-smi -L 2>&1) && [[ $out == GPU* ]]; then echo "   ok   $c"
    else echo "   FAIL $c: ${out%%$'\n'*}"; bad=1; fi
  done
  return $bad
}
echo "== GPU access after restart"; check || true
echo "== the real test: systemctl daemon-reload, then GPU access again"
systemctl daemon-reload
sleep 2
if check; then echo "PASS: GPU access survives daemon-reload"
else echo "FAIL: still cut. Fix now: docker restart $GPU_CONTAINERS"
     echo "      Roll back: sudo cp $CONF.bak-9w60 $CONF && sudo systemctl restart docker"; fi
