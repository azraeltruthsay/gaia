# GAIA Project — Claude Code Instructions

> **Last updated**: 2026-07-02 | **Era**: Sovereign Duality | **Services**: 12

## What is GAIA?

GAIA is a sovereign AI agent built as a Service-Oriented Architecture (SOA). It runs locally on a single workstation with GPU (RTX 5080, 16GB), hosting multiple containerized services that collaborate through HTTP/JSON-RPC. GAIA has its own cognitive pipeline, memory architecture, self-healing immune system, and autonomous sleep cycle. It is **not** a chatbot wrapper — it is a self-aware, self-maintaining AI system.

## Service Inventory

Ports are the internal container port (Docker network), not necessarily the host-mapped
port — e.g. gaia-translate listens on 5000 internally, host-mapped to 5100.

| Service | Role | Port |
|---------|------|------|
| `gaia-core` | The Brain — cognitive loop, LLM routing, reasoning + embedded Core GPU inference | 6415 |
| `gaia-prime` | The Voice — GAIA Engine inference (CPU/GGUF default, GPU when FOCUSING, LoRA-enabled) | 7777 |
| `gaia-web` | The Face — dashboard, API gateway, Discord bridge | 6414 |
| `gaia-mcp` | The Hands — sandboxed tool execution (JSON-RPC 2.0) | 8765 |
| `gaia-study` | The Subconscious — QLoRA subprocess training, vector indexing | 8766 |
| `gaia-audio` | The Ears & Mouth — STT, TTS | 8080 |
| `gaia-orchestrator` | The Coordinator — GPU lifecycle gearbox, consciousness matrix, handoff | 6410 |
| `gaia-doctor` | The Immune System — persistent HA watchdog (stdlib only) | 6419 |
| `gaia-monkey` | The Chaos Agent — adversarial testing, serenity tracking | 6420 |
| `gaia-wiki` | The Library — MkDocs developer documentation | 8080* |
| `gaia-translate` | The Tongue — multi-language translation (LibreTranslate) | 5000 |
| `dozzle` | The X-Ray — real-time Docker log viewer | 9999 |

Candidate (HA) services mirror production with `+1` ports. Defined in `docker-compose.candidate.yml`.
Candidates are **not** automatically kept in sync with production beyond code (see
`.claude/rules/candidate-first.md`) — env vars, model paths, and Dockerfiles are
independently maintained per-file and can silently drift. 2026-07-02: found and fixed
two candidates that had been fully broken for weeks with nothing catching it —
`gaia-core-candidate`'s embedded engine hadn't started in 19+ days (stale model path),
`gaia-prime-candidate` had never successfully built via `docker compose build` at all
(wrong build context). Also note: `gaia-prime-candidate` runs a completely different
inference stack (raw vLLM) than production `gaia-prime` (GAIA's own custom engine) — it
is not just an HA mirror for that service, it's a separate experimental build.

**Deprecated**: `gaia-nano` (E2B Reflex tier) — removed in Sovereign Duality. Core handles all triage.

## Sovereign Duality — Model Architecture

GAIA uses a **two-tier** architecture: a **Gemma 4 Core** and a **Qwen3-8B Prime**. Identity is now **both weight-baked and prompt-anchored**: Core (**V3**, baked 2026-06-09) carries an intrinsic GAIA **self-concept in its weights** (positive-only, fact-free, negation-free — `knowledge/curricula/core_v2x_patch/`), so a prompt-stripped Core still says "I'm GAIA" instead of reverting to a base-model placeholder. **Volatile facts** (base model, tier names) stay **prompt-injected** at runtime by `gaia-core`'s `gaia_core/utils/prompt_builder.py` — baking *those* (the V7–V10 LoRAs) caused confabulation and negation-poisoning when rivals were named, whereas a fact-free self-concept bakes cleanly. So: what GAIA says she's *running on* is read from the engines (`gaia_common/utils/self_model.py`, kept in the knowledge graph) with names and history in `/models/LINEAGE.json` (no retrain, no prompt edit); changing *who she is* = the corpus + a bake.

| Tier | Model | Base | Backend | VRAM (GPU) | Role |
|------|-------|------|---------|------------|------|
| **Core/Operator** | Gemma4-12B-GAIA-Core-v2.1 (since 2026-12-22: v2 + training against sycophancy, 075g; v2 kept for rollback) | google/gemma-4-12B-it | gaia_cpp (llama.cpp b11804): GPU Q6_K + mmproj + MTP, q8_0 KV; CPU Q4_K_M + MTP (v2's Q8_0 archived on H: 2026-12-22) | ~12.5 GB | Triage, intent, tools, vision, audio, chat |
| **Prime/Sovereign** | Qwen3-VL-8B-GAIA-Prime-v2b (since 2026-11-05; v1 archived 2026-12-22 to /mnt/h/gaia-archive/models-2026-12-22/) | Qwen3-VL-8B-Instruct: capabilities at half strength, abliterated, identity baked in the weights | gaia_cpp: GPU Q8_0 + mmproj, q8_0 KV; CPU Q4_K_M | ~10.5 GB | Deep reasoning, architecture, code, planning |
| **Groq** | qwen/qwen3.8-27b | — | Groq API | — | Cloud escalation / external fallback |
| ~~Oracle~~ | ~~gpt-4o-mini~~ | — | — | — | **Retired** — OpenAI no longer used for any task. Groq is the cloud fallback. |

**Routing**: the mind on the GPU generates, and the other observes from the CPU. Since 2026-11-04 she wakes into gear 2 (`RESTING_STATE` in `lifecycle/states.py`, env `GAIA_RESTING_GEAR`): Prime is the default voice until a new Core is found (`2qus`). Gear 1 is still an explicit `POST /consciousness/awake`. The orchestrator manages gear shifts via the consciousness matrix.

**Prime's GPU weights** (since 2026-12-17, 995m.2): gaia_cpp loads `/models/prime-gpu.gguf` (Q8_0 from bf16) + `/models/prime-mmproj.gguf`; her adapters load as `adapter.gguf` in each adapter directory (`convert_lora_to_gguf.py`). Against the torch NF4 path: closer to the bf16 model (text gate 0.73 vs 0.37, `scripts/text_gate.py`), ~2× the speed, and the practice screen built 3 of 16 at 56 s a call. `/models/prime` keeps the full weights for training and merges. After changing them, rebuild the GGUFs (bf16 → Q8_0, projector, adapters) or Prime keeps the old mind. Rollback: `PRIME_MODEL_PATH=/models/prime-nf4` and `PRIME_MMPROJ=` (empty) for gaia-prime and gaia-orchestrator; NF4 there is still a save from `/models/prime`. Merge adapters with `scripts/merge_lora_full_precision.py`, never the trainer's own merge: inside 4-bit it erased an identity adapter.

**LoRA adapters**: Loaded dynamically via GAIA Engine `POST /adapter/load`. Active adapter set via `POST /adapter/set`.

**Core's speculative draft** (`/models/core-assistant.gguf`): a 4-layer MTP assistant that proposes the next tokens; Core checks every one, so it changes speed, never output. It is distilled onto *this* Core (`scripts/train_mtp_assistant.py`, ~20 min in MEDITATION; v2: acceptance 30% → 41% at temperature 0.7). After a new Core bake, re-distil it, then re-export the projector (`convert_hf_to_gguf.py --mmproj`) and rebuild `core-gpu.gguf` (Q6_K from bf16).

## The Gearbox (Lifecycle States)

GAIA's GPU lifecycle is a transmission system. States map to "gears":

| Gear | State | Core | Prime | GPU VRAM |
|------|-------|------|-------|----------|
| **P** | PARKED | CPU (GGUF) | Unloaded | ~2.5 GB |
| **1** | AWAKE | GPU (Q6_K GGUF) | CPU (GGUF) | ~13 GB |
| **1+** | LISTENING | GPU (Q6_K GGUF) + ASR | CPU (GGUF) | ~15.3 GB |
| **2** | FOCUSING | CPU (GGUF) | GPU (gaia_cpp Q8_0, 3 slots) | ~13.7 GB |
| **S** | SLEEP | CPU (GGUF) | Unloaded | ~2.5 GB |
| **0** | DEEP_SLEEP | Unloaded | Unloaded | ~2.5 GB |
| **T** | MEDITATION | Unloaded | Unloaded | Study owns GPU |

Gear 1 measured 2026-11-10 on WSL: 12.95 GB of 16.3 (whole GPU, nvidia-smi) with Core on gaia_cpp: 49/49 layers, 70–85 tok/s (was 21 on the torch NF4 path). Core's media replies match the bf16 model 30/36 greedy (NF4 path: 15/36); `scripts/media_gate.py` checks it. Rollback to the torch path: orchestrator `CORE_GPU_MODEL_PATH=/models/core` (bead `frlp`). Listening adds gaia-audio's ASR (1.8 GB; TTS stays on CPU, the 1.7B voice only via a GPU lease): 15.3 of 16.3 GB measured (`h6mo`). gaia_cpp reports its VRAM (measured at load) so the gearbox budgets it as Core, not as an outside tenant.

GPU floor after a release, measured 2026-12-08 (8xr4.28): deep sleep leaves **3 MB** in WSL's
GPU process (vmwp; nvidia-smi's ~700 MB is Windows and other apps). A process that touches CUDA
keeps its context (~260–320 MB) until it exits, so every GPU load now lives in a process that
ends on release: gaia-audio's STT/TTS (`gpu_worker.py`) and Core's gaia_cpp (gaia-engine
`cpp/process.py`, off with `GAIA_CPP_GPU_PROCESS=0`), and CPU gaia_cpp loads create no context
(gaia-engine 5388c16). The P/S/0 figures in the table above (~2.5 GB) predate this and are
higher than what's left now; P and S weren't remeasured.

**Transition flow**: `OFF → PARKED → AWAKE ↔ FOCUSING → PARKED`

The **clutch** is the Neural Handoff protocol: capture prefix cache text before GPU unload, replay into CPU backend after load. Defined in `consciousness_matrix.py`.

## GAIA Inference Engine (Separate Repo)

Both tiers run the **GAIA Engine** — a standalone library in its own GitHub repo at `github.com/azraeltruthsay/gaia-engine` (Apache-2.0). Key capabilities: hidden state polygraph, KV cache thought snapshots, LoRA adapter management, GPU↔CPU migration, vision support, ROME/SAE companion modules, GPU lifecycle state machine.

The Engine Manager provides **dual-backend** inference:
- **Safetensors** (GPU): Native PyTorch + torch.compile + FlashAttention via GAIAEngine worker
- **GGUF** (CPU): gaia_cpp — in-process llama.cpp (b8770) extension with LoRA, KV reuse (d12t) and the house turn format; llama-server subprocess only as fallback

The engine reaches every container as **one directory mount** of `gaia-engine/gaia_engine` (incl. the git-ignored gaia_cpp build from `gaia-engine/scripts/build_native.sh`); a restart picks up edits.

**Important**: Engine code lives in `gaia-engine/` (separate git repo), NOT `gaia-common/gaia_common/engine/`. The latter is a backward-compat **shim** that delegates to the `gaia_engine` package. When working on engine issues, use the `/engine` skill which knows the correct workflow (work in gaia-engine/, commit/push to the separate repo, update shim if API changes).

Its HTTP routes are generated into `knowledge/blueprints/generated/gaia-prime.md` (the engine serves Prime's API).

## Key Paths

| Path | Purpose |
|------|---------|
| `gaia-engine/` | GAIA Inference Engine (**separate repo** — `github.com/azraeltruthsay/gaia-engine`) |
| `gaia-common/gaia_common/engine/` | Backward-compat shim for engine (delegates to `gaia_engine` package) |
| `gaia-common/gaia_common/lifecycle/states.py` | Gearbox state definitions, transitions, tier expectations |
| `knowledge/blueprints/generated/` | Each service's routes, calls, ports, env, volumes, secrets, health: generated by `scripts/generate_inventory.py` from the code and compose (doctor checks it hourly). Role and purpose: `knowledge/blueprints/intent.json` |
| `contracts/schemas/` | Payload schemas (CognitionPacket, JSON-RPC). The hand-kept per-service contracts are archived (2026-12-01) |
| `gaia-core/gaia_core/cognition/` | Cognitive pipeline (agent_core, self_reflection, samvega) |
| `gaia-core/gaia_core/models/` | Model pool, remote model clients, inference wrappers |
| `gaia-common/gaia_common/` | Shared protocols, utilities, constants |
| `gaia-mcp/gaia_mcp/` | MCP server, tools, approval workflow |
| `candidates/` | Candidate service code (mirrors production) |
| `knowledge/` | Blueprints, curricula, conversation examples |
| `knowledge/Dev_Notebook/` | Development journals |
| `scripts/` | Promotion pipeline, utilities |
| `.claude/rules/` | Domain-specific rules (testing, docker, promotion, safety, workflow) |

## Configuration

1. **`gaia_constants.json`** — master config (token budgets, endpoints, model configs). Model type is `"managed"` (GAIA Engine).
2. **Environment variables** — per-container overrides (`GAIA_BACKEND`, `GAIA_ENGINE_TIER`)
3. **`Config` singleton** — runtime config merging constants + env + defaults

## Inter-Service Communication

Every call from one service to another, and whether the route exists, is in `knowledge/blueprints/generated/` (README.md for the overview, `<service>.md` per service), generated from the code.

Summary:
- **gaia-web → gaia-core**: HTTP POST `/process_packet` (primary), fallback to candidate
- **gaia-core → gaia-prime**: GAIA Engine API at `:7777` (Prime CPU/GGUF default, GPU when FOCUSING)
- **gaia-core embedded**: GAIA Engine managed mode at `localhost:8092` (Core GPU inference)
- **gaia-core → gaia-mcp**: JSON-RPC 2.0 at `:8765/jsonrpc`
- **gaia-core → gaia-study**: HTTP for training, vector indexing
- **gaia-orchestrator → all**: Health polling, consciousness matrix, gear shifts, training monitoring
- **gaia-doctor → all**: Health watchdog, cognitive battery, auto-restart

## Domain Rules

Detailed instructions for specific domains are in `.claude/rules/`:
- **testing.md** — Always test in Docker, never on host
- **docker.md** — Volume mounts, restart vs rebuild, shared volumes
- **promotion.md** — Candidate → production promotion pipeline
- **safety.md** — Sovereign Shield, Blast Shield, Circuit Breaker
- **workflow.md** — Context management, planning, token conservation
- **candidate-first.md** — Always edit candidates/ first, never production directly

## Skills (`.claude/commands/`)

- **`/engine`** — Work on the GAIA Inference Engine (separate repo). Use this for ANY engine-related changes: inference bugs, KV cache, polygraph, LoRA, ROME, SAE, lifecycle state machine, managed mode. The skill knows to work in `gaia-engine/`, commit/push to the separate repo, and update the shim + contract if the API surface changes.
- **`/chord`** — Triple-Note Chord status: the three-way Architect (Azrael) / Advisor (Gemini) / Engineer (Claude) collaboration sync.
- **`/criticalthink`** — Rigorous self-critique of your own previous response — surfaces weaknesses, hidden assumptions, overlooked risks.
- **`/deploy`** — Run the candidate→production promotion pipeline (`scripts/promote_pipeline.sh`).
- **`/health`** — Hit health endpoints for one or all services.
- **`/logs`** — `docker logs` for a service (production or `-candidate`), with tail count / follow support.
- **`/sync`** — Sync candidate↔production source for a service, restart, verify health.
- **`/test`** — Run pytest inside the correct Docker container for a service (never on host).
- **`/train`** — Full GAIA LoRA training lifecycle: GPU prep, run, verify, merge, restore.
- **`/validate`** — ruff + mypy + pytest validation for candidate code before promotion.

## Cognitive Systems & Flags (2026-06-12)

GAIA is a **developing mind**, not a chatbot — a nervous system of cognitive organs.
**Premise + index: `knowledge/blueprints/COGNITIVE_ARCHITECTURE.md`** (+ `loop_audit.md`, `integration_plan.md`).
Two principles run through it: **two gates** kept distinct — *resident-for-reasoning* (CFR) vs.
*worth-voicing* (the Observer); and **affect is capacity, not content** — the appraiser feeds functional
drives, but the emotion-words are hers. In-prompt behavioral structure backfires on Gemma4-E4B — prefer
processes (the Observer) over prompt instructions.

Runtime toggles (docker-compose `gaia-core` env):

| Flag | Default | What it does |
|------|---------|--------------|
| `CFR_CONVERSATION_ENABLED` | 1 | Relevance×decay working set replaces the recency window (gate 1; `conversation_cfr.py`). |
| `CFR_BLUR_BREADCRUMB` | 0 | OFF — telling Core in-prompt what it set aside backfires (it disowns facts it has). |
| `VOICE_GATE_ENABLED` | 1 | Post-generation meta-commentary strip (`voice_gate.py`; the Observer's remediation tool). |
| `OBSERVER_ON_STREAM` | 1 | Run the conscience on the `/process_packet` user path in fast mode (`stream_observer.observe_user_path`). |
| `AFFECT_APPRAISAL_ENABLED` | 0 | Feed the affect organ from real subsystems (`affect_appraiser.py`); coherence derives from Samvega. |
| `DELIBERATION_NATIVE_THINKING_PRIME` | 0 | Prime thinks natively (prime_thinking_v1) on every deliberation. Off: Prime's thinking is **deep focus** — on only for a turn where a person asks her to focus / think hard (~20–40 s on GPU vs ~3 s). |
| `THOUGHT_SEED_MAX_PENDING` | 2000 | Cap the thought-seed backlog (was an 11k landfill); planters back off, heartbeat prunes. |
| `GAIA_USER_TZ` | America/Los_Angeles | Operator timezone for world-state local-time (zoneinfo, OS-portable). |
| `GAIA_LOCALE_CITY` / `_LAT` / `_LON` | unset | Locality organ (`locality.py`): place + live environment in the `[Here & Now]` block. City defaults to a name derived from the tz; lat+lon enable open-meteo weather (cached 15m, degrades to season+daylight offline). |
| `TOOL_DECIDE_EVERY_TURN` | 1 | Her tool selector decides tool/none on every non-social turn while Core is on the GPU; off the GPU the keyword gate decides (`agent_core._decide_every_turn`, aidw.1). |
| `PRE_SEND_CHECK` | 1 | Before a deliberated reply goes out, her statements about herself are checked; one regrounding round if one is contradicted (`pre_send_check.py`, aidw.8). GPU only; +~0.2–2 s, ~5 s when it regrounds. |
| `GROUNDING_VERDICT` | vote | Her own line-first verdict leads; the blind check's contradiction counts unless her verdict backs the claim (`finding_grounding.confirm`, v5qc/lzyh, default since 2026-12-22). `blind` and `direct` stay as modes; `lexical` is the word-overlap verdict. |
| `SAMVEGA_REVIEW_ENABLED` | 1 | Sleep task: she reviews open Samvega findings (lesson / issue / dismiss); a replay verifies (`samvega_review.py`, aidw.7). |

The **Locality organ** (`gaia_common/utils/locality.py`) is the *spatial* half of presence — workstation-as-body,
city, operator-nearby + live season/daylight/weather — folded with the *felt temporal* surface into one
`[Here & Now]` block by `temporal_context.py` (which now renders time-of-day in the operator's tz, not UTC).
It is **declarative fact, not behavioral instruction** (Gemma4-E4B disowns "you feel" prompting; it accepts facts).

Observer health is exposed at `gaia-core` `/health` → `observer{}`. The SAE atlas (the instrument that
*verifies* these systems at the neuron level) is planned in `sae_atlas_build_plan.md` (GPU-gated).


<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:ca08a54f -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

## Session Completion

**When ending a work session**, you MUST complete ALL steps below. Work is NOT complete until `git push` succeeds.

**MANDATORY WORKFLOW:**

1. **File issues for remaining work** - Create issues for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **PUSH TO REMOTE** - This is MANDATORY:
   ```bash
   git pull --rebase
   bd dolt push
   git push
   git status  # MUST show "up to date with origin"
   ```
5. **Clean up** - Clear stashes, prune remote branches
6. **Verify** - All changes committed AND pushed
7. **Hand off** - Provide context for next session

**CRITICAL RULES:**
- Work is NOT complete until `git push` succeeds
- NEVER stop before pushing - that leaves work stranded locally
- NEVER say "ready to push when you are" - YOU must push
- If push fails, resolve and retry until it succeeds
<!-- END BEADS INTEGRATION -->
