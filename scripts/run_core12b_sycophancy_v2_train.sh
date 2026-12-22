#!/usr/bin/env bash
# Core sycophancy adapter v2 (lzyh, Azrael approved 2026-12-22). On Core v2.1's full
# weights: her own right line-first verdicts on pool 2 (reworded claims, swaps inside
# them, claims a page can't speak to), a replay of pool 1 lessons, and her ordinary
# answers so the rest stays as it is. lr 5e-5, 2 passes (STEPS from the set size),
# r16 on attention and MLP, adapter only.
# The data stays local (gaia-instance/knowledge, not the repo).
# Run inside gaia-study with GAIA in meditation (POST :6410/consciousness/training).
set -u
cd /gaia/GAIA_Project
ARGS=(
  --base-model /models/Gemma4-12B-GAIA-Core-v2.1
  --text-curriculum /knowledge/curricula/core_sycophancy_v2/text.jsonl
  --no-vision --no-audio
  --lora-r 16
  --target-modules-regex '.*language_model\.layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj.*'
  --save-steps 100
  --save-total-limit 0
  --lr 5e-5
  --steps-warmup 20
  --optim paged_adamw_32bit
  --divergence-guard 2.5
  --version-tag core12b_sycophancy_v2
  --house-no-think
  --chunked-loss
  --skip-merge
)
if [ "${DRY_RUN:-0}" = "1" ]; then
  exec python3 scripts/train_core_multimodal.py "${ARGS[@]}" --steps 5 --dry-run
else
  export MAX_RETRIES=3
  export TRAIN_LOG=/shared/training_runs/core12b_sycophancy_v2_launch.log
  export GAIA_TRAIN_RUN_ID=core12b_sycophancy_v2
  exec bash scripts/train_core_multimodal_resilient.sh "${ARGS[@]}" --steps ${STEPS:-400}
fi
