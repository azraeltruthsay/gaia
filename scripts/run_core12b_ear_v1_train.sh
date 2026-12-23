#!/usr/bin/env bash
# Core hearing adapter ("ear" LoRA) v1 (idr0.7.2, Azrael approved 2026-12-23).
# Her v2.1 fine-tune damaged her hearing (held-out WER ~0.17-0.25 vs base 0.02,
# idr0.7.1). This trains an adapter on Core v2.1's full weights, from the local
# curriculum core_ear_v1 (gaia-instance/knowledge, not the repo): every target is
# her own sampled answer that code verified. Audio rows are in Gemma 4's stock
# format with the audio after the text and an empty thought channel, exactly as
# the answers were sampled (row "format": "stock_audio_after"); text replay rows
# are her house-format answers, sampled with the no-think block (--house-no-think).
# The manifest's held-out clips are excluded (--exclude-ids-from).
#
# LoRA as the last 12B run (core12b_sycophancy_v2): r16 on the decoder's
# attention and MLP (q/k/v/o/gate/up/down), lr 5e-5, 32-bit paged Adam,
# divergence guard, chunked loss, adapter only (--skip-merge). The audio
# projection (embed_audio) and every tower stay frozen: the regex only matches
# model.language_model.layers.N.{self_attn,mlp}, and nothing goes in
# --modules-to-save. Output: a new adapter dir (refuses to overwrite a finished one).
# Next steps (not here): convert to adapter.gguf (convert_lora_to_gguf.py) and
# run the gates in idr0.7.2 with and without the adapter.
#
# Runs on the host. GAIA goes to MEDITATION (POST :6410/consciousness/training:
# the GPU is freed and nothing wakes a GPU gear) and is put back in the gear she
# was in, whatever happens. RAM: MemAvailable is checked before the load, a
# watchdog stops the run if it falls below a floor (2026-11-07: a 12B run filled
# WSL's RAM and froze it), and the trainer is the kernel's first OOM victim.
# (No ulimit -v: CUDA reserves far more address space than it uses.)
#
#   DRY_RUN=1 bash scripts/run_core12b_ear_v1_train.sh      # render 3 of each kind, no GPU, GAIA untouched
#   bash scripts/run_core12b_ear_v1_train.sh                 # 2 epochs
#   EPOCHS=1 bash scripts/run_core12b_ear_v1_train.sh
set -u
export PATH="$PATH:/usr/lib/wsl/lib"  # nvidia-smi on WSL
ORCH=${ORCH:-http://localhost:6410}
TAG=core12b_ear_v1
K=/knowledge/curricula/core_ear_v1                       # inside gaia-study
A=/models/lora_adapters/gemma4_e4b_core_multimodal_$TAG  # the trainer's adapter dir for --version-tag
R=/shared/training_runs
# 2095 samples (1501 audio + 594 text; 5 text rows are longer than 1024 tokens
# and skipped), batch 1 x grad-accum 4 = 524 steps an epoch.
SAMPLES=${SAMPLES:-2095}
EPOCHS=${EPOCHS:-2}
STEPS=${STEPS:-$(( (SAMPLES * EPOCHS + 3) / 4 ))}
MIN_MEM_GB=${MIN_MEM_GB:-20}   # MemAvailable needed to start (after meditation)
MEM_FLOOR_GB=${MEM_FLOOR_GB:-3} # the watchdog stops the run below this
ARGS=(
  --base-model /models/Gemma4-12B-GAIA-Core-v2.1
  --text-curriculum $K/text.jsonl
  --audio-curriculum-path $K/audio_pairs.jsonl
  --exclude-ids-from $K/manifest.json
  --no-vision
  --lora-r 16
  --target-modules-regex '.*language_model\.layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj.*'
  --save-steps 100
  --save-total-limit 0
  --lr ${LR:-5e-5}
  --steps-warmup 20
  --optim paged_adamw_32bit
  --divergence-guard 2.5
  --version-tag $TAG
  --house-no-think
  --chunked-loss
  --skip-merge
)
printf -v QARGS '%q ' "${ARGS[@]}"
say() { echo "=== $1 $(date -u +%FT%TZ)"; }
study() { docker exec gaia-study bash -lc "$1"; }
mem_gb() { awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo; }
state() { curl -s -m 5 "$ORCH/lifecycle/state" | python3 -c "import sys,json;print(json.load(sys.stdin)['state'])" 2>/dev/null; }

if [ "${DRY_RUN:-0}" = "1" ]; then
  exec docker exec gaia-study bash -lc "cd /gaia/GAIA_Project && python3 scripts/train_core_multimodal.py $QARGS --dry-render ${N:-3}"
fi

study "test -f $K/audio_pairs.jsonl && test -f $K/text.jsonl && test -f $K/manifest.json" \
  || { say "curriculum missing in gaia-study ($K)"; exit 1; }
study "test ! -f $A/adapter_model.safetensors" \
  || { say "$A already holds a finished adapter: not overwriting"; exit 1; }

BEFORE=$(state)
case "$BEFORE" in
  parked) BACK=park;; sleep) BACK=sleep;; deep_sleep) BACK=deep-sleep;;
  focusing) BACK=focusing;; awake|listening) BACK=awake;; meditation) BACK="";;
  *) BACK=focusing;;  # unknown: her resting gear (2)
esac
WATCH=""
restore() {
  [ -n "$WATCH" ] && kill "$WATCH" 2>/dev/null
  if [ -n "$BACK" ]; then
    say "restoring GAIA to $BACK (was $BEFORE)"
    curl -s -m 60 -XPOST "$ORCH/consciousness/$BACK" >/dev/null
    for _ in $(seq 1 48); do [ "$(state)" != "meditation" ] && break; sleep 5; done
    say "GAIA now: $(state)"
  else
    say "GAIA was already in meditation: left there"
  fi
}
trap restore EXIT

say "GAIA $BEFORE -> MEDITATION"
curl -s -m 10 -XPOST "$ORCH/consciousness/training" >/dev/null
for _ in $(seq 1 36); do [ "$(state)" = "meditation" ] && break; sleep 5; done
[ "$(state)" = "meditation" ] || { say "no meditation after 180 s: not training"; exit 1; }
for _ in $(seq 1 30); do
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] && break; sleep 3
done
say "GPU used: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
say "MemAvailable: $(mem_gb) GB (need $MIN_MEM_GB)"
[ "$(mem_gb)" -ge "$MIN_MEM_GB" ] || { say "not enough RAM free: not training"; exit 1; }

( while sleep 10; do
    if [ "$(mem_gb)" -lt "$MEM_FLOOR_GB" ]; then
      say "MemAvailable $(mem_gb) GB < $MEM_FLOOR_GB: stopping the run"
      docker exec gaia-study pkill -f train_core_multimodal_resilient.sh
      docker exec gaia-study pkill -f train_core_multimodal.py
      break
    fi
  done ) &
WATCH=$!

say "training $TAG: $STEPS steps ($EPOCHS epochs of $SAMPLES)"
study "cd /gaia/GAIA_Project && ulimit -c 0 && echo 1000 > /proc/self/oom_score_adj; \
  export MAX_RETRIES=3 TRAIN_LOG=$R/${TAG}_launch.log GAIA_TRAIN_RUN_ID=$TAG; \
  bash scripts/train_core_multimodal_resilient.sh $QARGS --steps $STEPS"; rc=$?
say "training exited rc=$rc"
study "grep -E 'Text samples|Audio samples|Held out|Skipped|Model loaded|train_runtime|CUDA out of memory|COMPLETE|GAVE UP' $R/${TAG}_launch.log | tail -10"
study "ls -la $A" || true
say "CORE12B_EAR_V1_END rc=$rc"
exit $rc
