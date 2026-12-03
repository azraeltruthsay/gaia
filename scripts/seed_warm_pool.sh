#!/bin/bash
# seed_warm_pool.sh — Stage models to tmpfs warm pool from centralized config.
#
# Reads WARM_POOL config from gaia_constants.json and rsyncs models to tmpfs.
# Arch only (WSL has the page pool: scripts/wsl_page_pool). Note: no loader
# reads /warm_pool today (rdq1.4); staging copies the files, nothing more.
#
# Usage:
#   ./scripts/seed_warm_pool.sh              # Stage boot models (stage_on_boot)
#   ./scripts/seed_warm_pool.sh --all        # Stage all models including prime
#   ./scripts/seed_warm_pool.sh --model core # Stage a specific model
#   ./scripts/seed_warm_pool.sh --status     # Show warm pool status

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONSTANTS_FILE="${PROJECT_ROOT}/gaia-common/gaia_common/constants/gaia_constants.json"

# ── Parse config ─────────────────────────────────────────────────────────

# GAIA_WARM_POOL_HOST / GAIA_MODELS_HOST (the same vars docker-compose uses)
# override the constants, so a non-Arch host (e.g. WSL) can point elsewhere.
POOL_PATH=${GAIA_WARM_POOL_HOST:-$(python3 -c "
import json
with open('${CONSTANTS_FILE}') as f:
    c = json.load(f)
print(c.get('WARM_POOL', {}).get('tmpfs_path', '/mnt/gaia_warm_pool'))
")}

SOURCE_PATH=${GAIA_MODELS_HOST:-$(python3 -c "
import json
with open('${CONSTANTS_FILE}') as f:
    c = json.load(f)
print(c.get('WARM_POOL', {}).get('source_path', '${PROJECT_ROOT}/gaia-models'))
")}

# ── Functions ────────────────────────────────────────────────────────────

log_info()  { echo -e "\033[0;36m[INFO]\033[0m $*"; }
log_ok()    { echo -e "\033[0;32m[OK]\033[0m $*"; }
log_warn()  { echo -e "\033[0;33m[WARN]\033[0m $*"; }
log_error() { echo -e "\033[0;31m[ERROR]\033[0m $*"; }

check_pool() {
    if [ ! -d "${POOL_PATH}" ]; then
        log_error "Warm pool not mounted at ${POOL_PATH}"
        echo "Mount it with: sudo mount -t tmpfs -o size=30G,mode=755,uid=$(id -u),gid=$(id -g) tmpfs ${POOL_PATH}"
        exit 1
    fi
}

get_models_for_mode() {
    local mode="$1"
    python3 -c "
import json
with open('${CONSTANTS_FILE}') as f:
    c = json.load(f)
wp = c.get('WARM_POOL', {})
models = wp.get('models', {})
if '${mode}' == 'all':
    print(' '.join(models.keys()))
elif '${mode}' == 'boot':
    print(' '.join(wp.get('stage_on_boot', [])))
else:
    # Single model name
    if '${mode}' in models:
        print('${mode}')
    else:
        print('')
"
}

# Sources are names in the model dir: files or directories, usually the
# stable symlinks (core-gpu.gguf, prime-nf4, ...) so a new bake behind them is
# picked up. The real file/dir is copied and the name is linked to it.
get_model_sources() {
    local model_key="$1"
    python3 -c "
import json
with open('${CONSTANTS_FILE}') as f:
    c = json.load(f)
m = c.get('WARM_POOL', {}).get('models', {}).get('${model_key}', {})
print(' '.join(m.get('sources') or ([m['source']] if m.get('source') else [])))
"
}

stage_one() {
    local model_key="$1" name="$2"
    local src real base dst
    src="${SOURCE_PATH}/${name}"
    if [ ! -e "$src" ]; then
        log_warn "${model_key}: source not found: ${src}"
        return 1
    fi
    real=$(readlink -f "$src")
    base=$(basename "$real")
    dst="${POOL_PATH}/${base}"
    if [ -d "$real" ]; then
        if [ -d "$dst" ] && [ "$(du -sb "$real" | cut -f1)" = "$(du -sb "$dst" | cut -f1)" ]; then
            log_ok "${model_key}: ${name} already staged (${base})"
        else
            log_info "${model_key}: staging ${name} -> ${base} ($(du -sh "$real" | cut -f1))..."
            rsync -a --delete "$real/" "$dst/"
        fi
    else
        if [ -f "$dst" ] && [ "$(stat -c %s "$real")" = "$(stat -c %s "$dst")" ]; then
            log_ok "${model_key}: ${name} already staged (${base})"
        else
            log_info "${model_key}: staging ${name} -> ${base} ($(du -sh "$real" | cut -f1))..."
            rsync -a "$real" "$dst"
        fi
    fi
    if [ "$name" != "$base" ]; then
        local prev=""
        [ -L "${POOL_PATH}/${name}" ] && prev=$(readlink "${POOL_PATH}/${name}")
        ln -sfn "$base" "${POOL_PATH}/${name}"
        # A new bake behind the name: drop the old copy (it's tmpfs).
        if [ -n "$prev" ] && [ "$prev" != "$base" ] && [ -e "${POOL_PATH}/${prev}" ]; then
            log_info "${model_key}: removing old ${prev}"
            rm -rf -- "${POOL_PATH:?}/${prev}"
        fi
    fi
}

stage_model() {
    local model_key="$1" names name rc=0
    names=$(get_model_sources "$model_key")
    if [ -z "$names" ]; then
        log_warn "No sources configured for model: ${model_key}"
        return 1
    fi
    for name in $names; do
        stage_one "$model_key" "$name" || rc=1
    done
    [ $rc = 0 ] && log_ok "${model_key}: staged to ${POOL_PATH}"
    return $rc
}

show_status() {
    check_pool
    echo ""
    echo "GAIA Warm Pool Status"
    echo "═══════════════════════════════════════"
    echo "Path:    ${POOL_PATH}"
    df -h "${POOL_PATH}" | tail -1 | awk '{printf "Size:    %s  Used: %s  Avail: %s  (%s)\n", $2, $3, $4, $5}'
    echo ""
    echo "Staged models:"
    local key name want got
    for key in $(get_models_for_mode all); do
        echo "  ${key}:"
        for name in $(get_model_sources "$key"); do
            want=$(basename "$(readlink -f "${SOURCE_PATH}/${name}")")
            got=$(basename "$(readlink -f "${POOL_PATH}/${name}" 2>/dev/null)" 2>/dev/null)
            if [ -e "${POOL_PATH}/${name}" ] && [ "$got" = "$want" ]; then
                echo "    ✓ ${name} (${want}, $(du -shL "${POOL_PATH}/${name}" | cut -f1))"
            elif [ -e "${POOL_PATH}/${name}" ]; then
                echo "    ! ${name}: pool has ${got}, model dir has ${want} (re-stage)"
            else
                echo "    ✗ ${name} (not staged)"
            fi
        done
    done
}

# ── Main ─────────────────────────────────────────────────────────────────

MODE="${1:---boot}"

case "$MODE" in
    --status|-s)
        show_status
        exit 0
        ;;
    --all|-a)
        check_pool
        log_info "Staging ALL models to warm pool..."
        MODELS=$(get_models_for_mode "all")
        ;;
    --model|-m)
        check_pool
        MODEL_KEY="${2:?Usage: $0 --model <name>}"
        MODELS=$(get_models_for_mode "$MODEL_KEY")
        if [ -z "$MODELS" ]; then
            log_error "Unknown model: ${MODEL_KEY}"
            exit 1
        fi
        ;;
    --boot|*)
        check_pool
        log_info "Staging boot models to warm pool..."
        MODELS=$(get_models_for_mode "boot")
        ;;
esac

# Stage each model
STAGED=0
FAILED=0
for model in $MODELS; do
    if stage_model "$model"; then
        STAGED=$((STAGED + 1))
    else
        FAILED=$((FAILED + 1))
    fi
done

echo ""
log_ok "Warm pool seeded: ${STAGED} staged, ${FAILED} failed"
df -h "${POOL_PATH}" | tail -1 | awk '{printf "Usage: %s / %s (%s)\n", $3, $2, $5}'
