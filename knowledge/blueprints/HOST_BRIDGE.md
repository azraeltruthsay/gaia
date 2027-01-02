# Host bridge: WSL ↔ Windows coordination

Bead `8xr4.28` (spec `8xr4.28.1`). Status: protocol v1, not yet built.

## Why

GAIA runs in WSL2 on a Windows host. Today the two sides cannot tell each other anything:

- WSL can't say "training, don't sleep."
- Windows can't say "sleeping in 10 seconds" or "Update wants to reboot."

On 2026-12-07 a person chose Start > Sleep at 02:11 PST (Kernel-Power 42, "Application API") while CUDA work was live on the GPU; it resumed at 06:19. On resume, gaia-core was stuck: SIGKILL failed, consistent with a process stuck in the GPU driver. WSL had to restart.

## Topology (measured 2026-12-07)

`.wslconfig` sets `networkingMode = mirrored`.

| From → to | Works? |
|---|---|
| Windows → GAIA published port on `127.0.0.1` (e.g. orchestrator `:6410`) | yes |
| Windows → `localhost:6410` | no: timed out (use `127.0.0.1` explicitly) |
| WSL host → a Windows listener on `127.0.0.1` | yes |
| Container → Windows listener (`192.168.100.100`, `host.docker.internal`) | no |

Some high ports are already taken on the Windows side in mirrored mode: 47123 and 47391 both failed to bind.

**Who can see GPU use:**

- **From WSL:** `nvidia-smi` cannot attribute GPU memory.
  - It shows the whole card's use, Windows apps included (13.8 GB on 2026-12-07).
  - It lists no process names.
- **From Windows:** all of WSL's GPU memory appears under the VM worker process `vmwp`.
  - Counter: `\GPU Process Memory(pid_<vmwp>*)\Dedicated Usage`.
  - Measured 12.47 + 0.26 GB, matching GAIA's own figure.

So the orchestrator reports what it believes (`gpu_free`), and the **helper verifies it**: `vmwp` dedicated usage must be under a small threshold before it sleeps the machine.

**Design consequence: the Windows helper is always the caller; GAIA only answers.**

- Nothing listens on Windows.
- No relay is needed.
- Every GAIA port stays bound to `127.0.0.1`, never the LAN.
- If WSL is down, the helper just loses contact. That is the safe direction: nothing in WSL is left to protect, so sleep is allowed.

## Parts

| Part | Where | Bead |
|---|---|---|
| Bridge endpoints (`/host/*`) and the hold ledger | gaia-orchestrator, the GPU and gear authority | 8xr4.28.2 |
| GPU-free suspend gear | orchestrator + every GPU tenant | 8xr4.28.3 |
| Windows helper (`gaia-hostbridge`): wake lock, power events, Update watch, idle sleep, toasts | Windows, a per-user logon task | 8xr4.2 |
| Alarms + status view | gaia-doctor, Mission Control | 8xr4.28.4 |
| `scripts/hostctl`: status and "is it safe to shut down WSL?" for people and Claude seats | WSL host / Windows | 8xr4.28.2 |

## Auth

All mutating routes require the header `X-Host-Bridge-Token`.

- The token lives at `~/.gaia/secrets/host_bridge_token` on the WSL host. It is never committed.
- It reaches the orchestrator as a docker secret.
- The helper reads `/gaia/gaia-instance/secrets/host/host_bridge_token` through `\\wsl.localhost\archlinux\...`. `~/.gaia/secrets` is an absolute symlink, which `\\wsl.localhost` can't follow.

Loopback-only binding already keeps the LAN out. The token keeps out other local software, and above all web pages: a browser can POST to `127.0.0.1` but cannot add a custom header without CORS, which the orchestrator does not grant.

## Protocol v1

JSON over HTTP, prefix `/host`, served by the orchestrator. Times are UTC ISO-8601, durations are seconds.

### Status: `GET /host/status` (no token)

```json
{
  "awake_required": true,
  "holds": [{"id": "h_…", "holder": "gaia-study", "reason": "training run", "expires_at": "…", "system": false}],
  "gear": "AWAKE",
  "gpu_free": false,
  "preparing": null,
  "last_notice": {"kind": "resumed", "at": "…"},
  "requests": [],
  "helper": {"last_seen": "…", "version": "…"}
}
```

`awake_required` is true when any hold is live. The helper turns this into its wake lock.

### Holds: "don't sleep or reboot me now"

| Route | Body | Effect |
|---|---|---|
| `POST /host/holds` | `{holder, reason, ttl_s}` | Returns `{id, expires_at}`. `ttl_s` is at most 3600. |
| `POST /host/holds/{id}/renew` | `{ttl_s}` | Extends the hold. |
| `DELETE /host/holds/{id}` | — | Releases it. |

Rules:

- Every hold expires unless renewed, so a crashed holder can never pin the machine awake.
- The orchestrator also adds **system holds** derived from its own state: MEDITATION/training, and a gear shift in progress. These have no TTL; they end when the state ends.
- Holds persist in `/shared/host_bridge/state.json` and survive an orchestrator restart.

### Notices: "this is about to happen"

`POST /host/notice` with body `{kind, source, deadline_s, detail}`.

| kind | Who sends it | GAIA's response |
|---|---|---|
| `sleep` | helper: idle sleep it is about to perform | Prepares: shifts to the suspend gear unless holds exist |
| `suspending` | helper: user-initiated sleep, `PBT_APMSUSPEND` (about 2 s budget) | Best-effort fast GPU release; no wait |
| `resumed` | helper: `PBT_APMRESUMEAUTOMATIC` | Probes the GPU; restores the gear held before `sleep`; records the gap |
| `reboot` / `wsl_shutdown` | helper or a seat via `hostctl` | Same as `sleep`; reply lists holds |
| `wslconfig_changed` / `update_pending` | helper | Recorded and shown; no action |

The reply is one of:

- `{"reply": "ready"}`: the GPU is free; go ahead.
- `{"reply": "not_yet", "reason": "...", "eta_s": 720, "holds": [...]}`
- `{"reply": "ack"}`: informational notices.

For `sleep`, the helper waits for `ready` up to `deadline_s`, polling `/host/status` until `gpu_free` is true. It then checks `vmwp`'s dedicated GPU usage itself, and only then sleeps the machine. If the deadline passes, it does not sleep, and tries again at the next idle check.

### Sleep consent: "may I sleep the PC?" (8xr4.2)

Before an idle sleep, the helper asks GAIA first. Only a `yes` lets it go on. The tray's "Sleep now" and Start > Sleep don't ask; they send `sleep` without a `consent_id`, as before. All four routes need the token.

| Route | Body / reply |
|---|---|
| `POST /host/sleep-consent` | `{source, idle_s}` → `{id, state, basis, reason, retry_after_s, expires_at, wait_s}` |
| `GET /host/sleep-consent/{id}` | the same shape; 404 if unknown |
| `DELETE /host/sleep-consent/{id}` | withdrawn: the person came back, or the helper gave up. Her sleep tasks go on |
| `POST /host/notice` `kind=sleep` with `consent_id` | the yes is rechecked and used up; a stale one answers `{"reply": "no", reason, retry_after_s}`, never `not_yet` |

`state` is `pending`, `yes` or `no`. The helper polls every 3 s for up to `wait_s` (180 s with Core on the GPU, 600 s otherwise). Timeout, error, 404 or an unknown state all count as no.

How the answer is reached (`gaia_core/cognition/host_sleep.py`, `POST /sleep/host-consent` on gaia-core):

1. **Facts** (`basis: facts`): a live host hold, or any of these, is a no without asking her: a sleep task running, or one about to do real work (eligible, and its last run took 5 s or more); Core or Prime generating for someone; a voice session; training or a gear change; a sleep hold; a conversation in the last 15 minutes; falling asleep; sustained load; her sleep state or conversations unreadable.
2. **Asleep** (`basis: asleep`): facts clear and her asleep: yes, without waking or asking her.
3. **Asked** (`basis: asked`): otherwise she decides, with `rest_request.decide` and what a host sleep means (WSL shuts down first: every process ends and nothing running is kept). The ask goes to Core under `no_wake`: no wake, no gear shift, no idle-timer reset. No usable answer is a no.

A yes lasts 120 s and is used once. From the yes, no new sleep task starts (`/sleep/host-pause`) until the PC wakes (`resumed`), `/host/notice/cancel`, a `DELETE`, or expiry (`/sleep/host-resume`). After a no, the helper waits `retry_after_s`: at least 15 minutes when she said no. Consents are kept in memory; after an orchestrator restart an id is unknown, so it is a no. `preparing` survives a restart in `state.json`, so a later `resumed` still restores the gear.

A Claude seat with unfinished work (a build, a test run, a deploy) takes a host hold (`POST /host/holds`, TTL up to 3600 s).

### Requests: "I need something only Windows can do"

| Route | Who calls it | Body / effect |
|---|---|---|
| `POST /host/requests` | GAIA side: doctor, orchestrator | `{kind: "wsl_restart" or "windows_reboot", reason, evidence}` |
| `GET /host/requests?open=1` | helper | Shows each request as a Windows toast and in its tray menu |
| `POST /host/requests/{id}/resolve` | anyone | `{by, outcome}` |

v1 never executes a request: a person acts on it. Execution through the bridge comes later (8xr4.28.5) and is gated by authority tiers. Claude seats use the ops broker; GAIA uses her own tiers. The two are never merged.

### Helper heartbeat

`POST /host/heartbeat`, every 15 s:

```json
{"version": "...", "idle_s": 0, "on_battery": false, "sleep_mode": "s3|modern_standby",
 "update_reboot_pending": false, "wake_lock_held": true}
```

The doctor alarms when the heartbeat goes missing.

## Helper behaviour (Windows)

- **Wake lock:** holds `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` while GAIA is reachable and (`awake_required` or not `gpu_free`). No holds but a busy GPU is exactly when an unannounced sleep hurts.
- **Owns idle sleep:**
  1. Windows' own idle sleep is blocked by the lock.
  2. When the user is idle past the configured timeout (read from `powercfg`) and there are no holds, the helper sends a `sleep` notice and waits for `ready`.
  3. It then releases the lock and calls `SetSuspendState`.
- **User-initiated sleep, lid close, low battery:**
  - These cannot be delayed.
  - On suspend, the helper sends a `suspending` notice.
  - On resume, it sends `resumed`.
- **If GAIA is unreachable:**
  - After a 5-minute grace period, the helper drops the lock.
  - It shows a "GAIA unreachable" toast.
  - It keeps retrying.
- **Update watch:** reads the RebootRequired state and active hours, and sends `update_pending` days before Windows forces a reboot.
- **Never blocks the person.** `hostctl` and the helper warn; they do not refuse.

## This host (measured 2026-12-07)

- `powercfg /a`: S3 only. No Modern Standby, hibernate off, no battery. AC "sleep after" is **never**, so the idle-sleep path does not fire as configured.
- Sleeps here are people choosing Start > Sleep. The paths that matter:
  - the helper's tray item **"Sleep now (GAIA-safe)"** (the graceful path);
  - the best-effort `suspending` notice for a plain Start > Sleep.
- **Release:** a `sleep` notice frees the GPU in 3–12 s, and `resumed` restores gear 1 in about 5 s.
- **What's left on the GPU:** 571 MB with gaia-audio asleep since morning; 766 MB after audio had been woken and slept again.
- **Helper threshold:** `vmwp_threshold_mb` = 700.
- **Restore never wakes audio unless it was awake before the release.** Waking it unmutes the microphone. A restore did this once, on 2026-12-07.

## Open questions

- **Idle CUDA contexts:** what holds the 571–766 MB left on the GPU? Is it safe across a real sleep? (8xr4.28.3)
