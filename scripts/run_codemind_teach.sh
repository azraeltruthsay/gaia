#!/bin/bash
# CodeMind curriculum v2 (wcxz.5): verified fixes from Prime herself, and from
# the teacher where she can't yet. Run on the host.
#   bash scripts/run_codemind_teach.sh gen     # structural bugs, in parallel (CPU only; GAIA untouched)
#   bash scripts/run_codemind_teach.sh teach   # gear 2: Prime tries each case; Groq takes the ones she misses
#   bash scripts/run_codemind_teach.sh export  # verified answers -> train.jsonl
# Every stage carries on from where a stopped run left off.
set -u
W=${WORK:-/gaia/gaia-instance/evals/codemind_teach_v1}
TOTAL=${TOTAL:-400}; JOBS=${JOBS:-8}; SAMPLES=${SAMPLES:-4}
P=/gaia/GAIA_Project; IMG=localhost:5000/gaia-core:local
KEY=${GAIA_SECRETS_DIR:-$HOME/.gaia/secrets}/groq_api_key
say() { echo "=== $1 $(TZ=America/Los_Angeles date '+%F %T %Z')"; }
run() { docker run --rm --network gaia-network --tmpfs /shared -v $P:/repo:ro -v $P/knowledge:/knowledge:ro \
          -v /gaia/gaia-instance/evals:/evals:ro -v $W:/work "$@"; }
mkdir -p "$W"

case "${1:-}" in
gen)
  say "generating $TOTAL structural bugs in $JOBS shares"
  for i in $(seq 0 $((JOBS - 1))); do
    mkdir -p "$W/shard-$i"
    run -v "$W/shard-$i":/shard --entrypoint python $IMG /repo/scripts/codemind_mutations.py --work /shard \
      --kind structural --max $(( (TOTAL + JOBS - 1) / JOBS )) --shard $i --of $JOBS \
      --exclude /evals/codemind_heldout_functions.json > "$W/shard-$i/gen.log" 2>&1 &
  done
  wait
  cat "$W"/shard-*/cases.jsonl | python3 -c "
import json,sys
seen=set()
for l in sys.stdin:
    r=json.loads(l)
    if r['id'] not in seen: seen.add(r['id']); sys.stdout.write(l)" > "$W/cases.jsonl"
  [ -d "$W/tree" ] || cp -a "$W/shard-0/tree" "$W/tree"
  [ -d "$W/tree-teacher" ] || cp -a "$W/shard-0/tree" "$W/tree-teacher"
  say "generated $(wc -l < "$W/cases.jsonl") cases"
  ;;
teach)
  [ -s "$W/cases.jsonl" ] || { say "no cases: run gen first"; exit 1; }
  BEFORE=$(curl -s -m5 localhost:6410/lifecycle/state | python3 -c "import sys,json;print(json.load(sys.stdin)['state'])" 2>/dev/null)
  case "$BEFORE" in parked) BACK=park;; sleep) BACK=sleep;; deep_sleep) BACK=deep-sleep;; focusing) BACK=focusing;; *) BACK=awake;; esac
  restore() { say "back to $BACK (was $BEFORE)"; curl -s -m 300 -XPOST localhost:6410/consciousness/$BACK >/dev/null; }
  trap restore EXIT
  say "gear 2 for Prime's attempts"
  curl -s -m 300 -XPOST localhost:6410/consciousness/focusing >/dev/null
  for i in $(seq 1 120); do curl -s -m5 localhost:7777/health | grep -q '"device": "cuda"' && \
    curl -s -m5 localhost:7777/health | grep -q '"model_loaded": true' && break; sleep 5; done
  curl -s -m5 localhost:7777/adapter/status
  run -v "$KEY":/run/secrets/groq_api_key:ro -e TEACH_TREE=/work/tree-teacher --entrypoint python $IMG \
    /repo/scripts/codemind_teach.py groq --work /work --follow --max-wait 7200 > "$W/teacher.log" 2>&1 &
  T=$!
  run --entrypoint python $IMG /repo/scripts/codemind_teach.py self --work /work --samples $SAMPLES \
    > "$W/self.log" 2>&1
  say "Prime has tried every case; the teacher finishes what's left"
  wait $T
  run --entrypoint python $IMG /repo/scripts/codemind_teach.py stats --work /work
  ;;
export)
  run --entrypoint python $IMG /repo/scripts/codemind_teach.py export --work /work --out /work/train.jsonl
  run --entrypoint python $IMG /repo/scripts/codemind_teach.py stats --work /work
  ;;
*) echo "usage: $0 gen|teach|export"; exit 2 ;;
esac
