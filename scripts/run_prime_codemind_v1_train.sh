#!/bin/bash
# Prime CodeMind adapter v1 (wcxz.3), run on the host. GAIA goes offline only for
# training and is restored whatever happens; live weights aren't touched (LoRA
# only, --skip-merge). Curriculum: scripts/build_prime_codemind_curriculum.py.
# Score it afterwards with scripts/self_repair_practice.py on the held-out set.
#   SMOKE=1 bash scripts/run_prime_codemind_v1_train.sh   # 6 steps: VRAM and the long samples fit
#   V=v2 STEPS=480 bash scripts/run_prime_codemind_v1_train.sh   # another curriculum version
set -u
export PATH="$PATH:/usr/lib/wsl/lib"  # nvidia-smi on WSL, also under systemd
R=/shared/training_runs; K=/gaia/GAIA_Project/knowledge/curricula; A=/models/lora_adapters
B=/models/Qwen3-VL-8B-GAIA-Prime-v2b
V=${V:-v1}; TAG=prime_codemind_$V; STEPS=${STEPS:-440}
CURR=$K/codemind/prime_codemind_$V/train.jsonl
[ "${SMOKE:-0}" = 1 ] && { TAG=prime_codemind_${V}_smoke; STEPS=6; }
BEFORE=$(curl -s -m5 localhost:6410/lifecycle/state | python3 -c "import sys,json;print(json.load(sys.stdin)['state'])" 2>/dev/null)
case "$BEFORE" in parked) BACK=park;; sleep) BACK=sleep;; deep_sleep) BACK=deep-sleep;; focusing) BACK=focusing;; *) BACK=awake;; esac
TARGETS='.*language_model\.layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj.*'
say() { echo "=== $1 $(date -u +%FT%TZ)"; }
study() { docker exec gaia-study bash -lc "$1"; }
restore() {
  say "restoring GAIA"
  curl -s -m 10 -XPOST localhost:6419/maintenance/exit >/dev/null
  docker update --restart=unless-stopped gaia-core gaia-audio gaia-prime >/dev/null
  docker start gaia-core gaia-audio gaia-prime >/dev/null
  for i in $(seq 1 60); do curl -sf -m 3 localhost:6415/health >/dev/null && break; sleep 3; done
  sleep 10
  curl -s -m 60 -XPOST localhost:6410/consciousness/$BACK >/dev/null
  say "restored to $BACK (was $BEFORE)"
}
trap restore EXIT
[ "$(study "ls $CURR 2>/dev/null")" ] || { say "no curriculum"; trap - EXIT; exit 1; }
grep MemAvailable /proc/meminfo
say "taking GAIA offline"
curl -s -m 10 -XPOST localhost:6419/maintenance/enter -H 'content-type: application/json' \
  -d '{"reason":"Prime CodeMind adapter '$V' training (wcxz), approved by Azrael","entered_by":"claude","ttl_seconds":14400}' >/dev/null
docker update --restart=no gaia-core gaia-audio gaia-prime >/dev/null
docker stop gaia-core gaia-audio gaia-prime >/dev/null
for i in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] && break; sleep 3; done
nvidia-smi --query-gpu=memory.used --format=csv,noheader
say "training $TAG ($STEPS steps)"
study "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; TRAIN_LOG=$R/$TAG.log bash /gaia/GAIA_Project/scripts/train_core_multimodal_resilient.sh --base-model $B --text-curriculum $CURR --no-vision --no-audio --lora-r 16 --steps $STEPS --save-steps 100 --steps-warmup 10 --lr 1e-4 --max-seq-length 6144 --version-tag $TAG --skip-merge --target-modules-regex '$TARGETS' --chat-template chatml --chunked-loss --attn-impl sdpa"; rc=$?
say "training exited rc=$rc"
study "grep -E 'Text samples|skipped|max_memory|CUDA out of memory|train_runtime' $R/$TAG.log | tail -6"
if study "ls $A/gemma4_e4b_core_multimodal_$TAG/adapter_model.safetensors" >/dev/null 2>&1; then
  study "rm -rf $A/qwen3_vl_$TAG && mv $A/gemma4_e4b_core_multimodal_$TAG $A/qwen3_vl_$TAG"
fi
say "PRIME_CODEMIND_END rc=$rc"
