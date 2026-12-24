#!/usr/bin/env bash
# Check the network map (docker-compose.yml "Networks") from inside each container.
#
# For every running container in the map it starts a throwaway alpine
# container in that container's network namespace (--network container:NAME,
# so images without a shell are covered too) and checks, for each target,
# whether the name resolves and a TCP connection opens. Nothing is sent over
# the connections. It also checks the 127.0.0.1 ports from the host.
#
# Usage: scripts/check_networks.sh [--quiet] [container ...]
# Exit status: 0 when every result matches, 1 when any doesn't.
# Containers that aren't running are reported as SKIP.
set -uo pipefail

PROBE_IMAGE="${PROBE_IMAGE:-alpine:latest}"
EDGE_IP="${EDGE_IP:-172.29.1.10}"
QUIET=0
if [[ "${1:-}" == "--quiet" ]]; then QUIET=1; shift; fi

# Targets: label=host:port. "internet" is a public address and a public name.
declare -A T=(
  [core]=gaia-core:6415         [mcp]=gaia-mcp:8765
  [orch]=gaia-orchestrator:6410 [prime]=gaia-prime:7777
  [es]=elasticsearch:9200       [kibana]=kibana:5601
  [logstash]=logstash:5044      [dozzle]=dozzle:8080
  [px-ops]=docker-proxy-ops:2375 [px-ro]=docker-proxy-ro:2375
  [px-chaos]=docker-proxy-chaos:2375 [px-web]=docker-proxy-web:2375
  [edge-relay]=$EDGE_IP:9200
  [internet]=1.1.1.1:443
)
ORDER=(core mcp orch prime es kibana logstash dozzle px-ops px-ro px-chaos px-web edge-relay internet)

# Expected reach per container: y = reachable, n = not; unlisted labels are not checked.
# Base sets, combined below.
SVC="core=y mcp=y orch=y prime=y"
NOSVC="core=n mcp=n orch=n prime=n"
NOLOGS="es=n kibana=n logstash=n dozzle=n"
LOGS="es=y kibana=y logstash=y"
NOPX="px-ops=n px-ro=n px-chaos=n px-web=n"
OUT="internet=y"
NOOUT="internet=n"
NORELAY="edge-relay=n"

declare -A EXPECT=(
  [gaia-core]="$SVC $NOLOGS $NOPX $OUT $NORELAY"
  [gaia-web]="$SVC $NOLOGS px-ops=n px-ro=n px-chaos=n $OUT $NORELAY"
  [gaia-mcp]="$SVC $NOLOGS $NOPX $OUT $NORELAY"
  [gaia-translate]="$SVC $NOLOGS $NOPX $OUT $NORELAY"
  [gaia-prime]="$SVC $NOLOGS $NOPX $NOOUT $NORELAY"
  [gaia-study]="$SVC $NOLOGS $NOPX $NOOUT $NORELAY"
  [gaia-audio]="$SVC $NOLOGS $NOPX $NOOUT $NORELAY"
  [gaia-wiki]="$SVC $NOLOGS $NOPX $NOOUT $NORELAY"
  [gaia-orchestrator]="$SVC $NOLOGS px-ops=y px-ro=n px-chaos=n px-web=n $NOOUT $NORELAY"
  # Peers on a shared network see each other: the doctor and dozzle share
  # gaia-logs, each proxy its own clients (dozzle still needs a sign-in).
  [gaia-doctor]="$SVC $LOGS dozzle=y px-ops=y px-ro=n px-chaos=n px-web=n $NOOUT $NORELAY"
  [gaia-monkey]="$SVC $NOLOGS px-ops=n px-ro=n px-chaos=y px-web=n $NOOUT $NORELAY"
  [elasticsearch]="$NOSVC $NOPX $NOOUT $NORELAY"
  [logstash]="$NOSVC es=y $NOPX $NOOUT $NORELAY"
  [kibana]="$NOSVC es=y $NOPX $NOOUT $NORELAY"
  [filebeat]="$NOSVC logstash=y px-ro=y px-ops=n px-chaos=n $NOOUT $NORELAY"
  [dozzle]="$NOSVC px-ro=y px-ops=n px-chaos=n $NOOUT $NORELAY"
  [docker-proxy-ops]="core=n mcp=n orch=y prime=n $NOLOGS $NOOUT"
  [docker-proxy-ro]="$NOSVC es=n kibana=n logstash=n dozzle=y $NOOUT"
  [docker-proxy-chaos]="$NOSVC $NOLOGS $NOOUT"
  [docker-proxy-web]="$NOSVC $NOLOGS $NOOUT"
  [port-edge]="$SVC $LOGS dozzle=y $NOPX"
  [gaia-core-candidate]="$SVC $NOLOGS $NOPX $OUT $NORELAY"
  [gaia-mcp-candidate]="$SVC $NOLOGS $NOPX $OUT $NORELAY"
  [gaia-web-candidate]="$SVC $NOLOGS $NOPX $NOOUT $NORELAY"
  [gaia-study-candidate]="$SVC $NOLOGS $NOPX $NOOUT $NORELAY"
  [gaia-prime-candidate]="$SVC $NOLOGS $NOPX $NOOUT $NORELAY"
  [gaia-doctor-candidate]="$SVC es=n kibana=n logstash=n dozzle=y px-ro=y px-ops=n px-chaos=n $NOOUT $NORELAY"
)
CONTAINERS=(gaia-core gaia-web gaia-mcp gaia-translate gaia-prime gaia-study gaia-audio gaia-wiki
            gaia-orchestrator gaia-doctor gaia-monkey elasticsearch logstash kibana filebeat dozzle
            docker-proxy-ops docker-proxy-ro docker-proxy-chaos docker-proxy-web port-edge
            gaia-core-candidate gaia-mcp-candidate gaia-web-candidate gaia-study-candidate
            gaia-prime-candidate gaia-doctor-candidate)
[[ $# -gt 0 ]] && CONTAINERS=("$@")

# Host-side published ports (127.0.0.1): port=container that must be running for it to answer.
declare -A HOST_PORTS=(
  [6410]=gaia-orchestrator [7777]=gaia-prime [6415]=gaia-core [6414]=gaia-web
  [8766]=gaia-study [8765]=gaia-mcp [8080]=gaia-audio [9999]=dozzle [6419]=gaia-doctor
  [6420]=gaia-monkey [5100]=gaia-translate [9200]=elasticsearch [5044]=logstash [5601]=kibana
  [6416]=gaia-core-candidate [6417]=gaia-web-candidate [8767]=gaia-mcp-candidate
  [7778]=gaia-prime-candidate [8768]=gaia-study-candidate [6421]=gaia-doctor-candidate
)

fail=0
pass=0
say() { [[ $QUIET -eq 1 ]] || echo "$@"; }

# The probe: one line per target, "label dns tcp" (dns/tcp = ok|no).
probe_script() {
  local s="" label hostport host port
  for label in "${ORDER[@]}"; do
    hostport="${T[$label]}"; host="${hostport%:*}"; port="${hostport##*:}"
    # Short timeouts: on an internal-only network an outside name never answers.
    if [[ "$label" == internet ]]; then
      s+="d=no; timeout 3 nslookup example.com >/dev/null 2>&1 && d=ok; "
    elif [[ "$host" =~ ^[0-9.]+$ ]]; then
      s+="d=ok; "
    else
      s+="d=no; timeout 2 getent hosts $host >/dev/null 2>&1 && d=ok; "
    fi
    # Connect only when the name resolved (an address needs no lookup).
    s+="t=no; if [ \$d = ok ] || [ $label = internet ]; then timeout 4 nc -z -w 3 $host $port >/dev/null 2>&1 && t=ok; fi; echo \"$label \$d \$t\"; "
  done
  echo "$s"
}
SCRIPT="$(probe_script)"

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" == "true" ]]; }

for c in "${CONTAINERS[@]}"; do
  exp="${EXPECT[$c]:-}"
  if [[ -z "$exp" ]]; then echo "?    $c: not in the map"; continue; fi
  if ! running "$c"; then say "SKIP $c (not running)"; continue; fi
  out="$(docker run --rm --network "container:$c" --entrypoint sh "$PROBE_IMAGE" -c "$SCRIPT" 2>&1)"
  line=""
  bad=""
  for kv in $exp; do
    label="${kv%=*}"; want="${kv#*=}"
    got_line="$(grep "^$label " <<<"$out")"
    dns="$(awk '{print $2}' <<<"$got_line")"; tcp="$(awk '{print $3}' <<<"$got_line")"
    if [[ "$label" == internet ]]; then
      [[ "$tcp" == ok || "$dns" == ok ]] && got=y || got=n
    else
      [[ "$tcp" == ok ]] && got=y || got=n
    fi
    if [[ "$got" == "$want" ]]; then
      pass=$((pass+1)); line+=" $label:$got"
    else
      fail=$((fail+1)); bad+=" $label(want=$want dns=$dns tcp=$tcp)"
    fi
  done
  if [[ -n "$bad" ]]; then
    echo "FAIL $c:$bad"
  else
    say "ok   $c:$line"
  fi
done

# Host side: every published port of a running service answers on 127.0.0.1.
for port in $(printf '%s\n' "${!HOST_PORTS[@]}" | sort -n); do
  c="${HOST_PORTS[$port]}"
  [[ $# -gt 0 ]] && continue
  if ! running "$c"; then say "SKIP host 127.0.0.1:$port ($c not running)"; continue; fi
  if timeout 3 bash -c "exec 3<>/dev/tcp/127.0.0.1/$port" 2>/dev/null; then
    pass=$((pass+1)); say "ok   host 127.0.0.1:$port -> $c"
  else
    fail=$((fail+1)); echo "FAIL host 127.0.0.1:$port -> $c: no connection"
  fi
done

echo "check_networks: $pass as expected, $fail not"
[[ $fail -eq 0 ]]
