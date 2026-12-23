# GAIA Studio

**Single-Pane-of-Glass Platform Renderer for GAIA** — a standalone cross-platform desktop & web application (`gaia-studio/`) that renders GAIA's entire cognitive, operational, memory, and telemetry stack **without modifying `gaia-web` (`:6414`) or impacting existing GAIA tests**.

## Highlights

- **Single Pane of Glass**: Full multimodal Chat canvas (drag-drop images, voice mic recording, multi-conversation context pooling, autonomous interjections) paired with a resizable Presence & Cognition rail.
- **Circle for Expression — 6 Morphing WebGL Orb-Faces**: `Liquid Aura`, `Prism Halo`, `Neural Nebula`, `Crystalline Lattice`, `Solar Corona`, and `Zen Ring` — manually selectable or **Auto-Morphing** in real time from GAIA's actual telemetry (`gaia-audio` STT/TTS, `<think>` velocity, SAE activations, Affect KG drives, Serenity, Doctor alarms, and Gearbox state) with `Calm / Balanced / Flashy` intensity presets, live glow/texture/hue sliders, and a 2D Canvas ultra-low-VRAM mode.
- **Brain for Detail — Upgraded Neural Mind Map**: 60 fps DPR-scaled Canvas renderer over GAIA's anatomical SVG + 13-region hybrid atlas + per-tier SAE labels + pre-computed structural synapse graph (`/api/activations/synapse_graph`), plus fixed-height hover inspection and a synced live `<think>` thought stream.
- **5 Unified Slide-Over Flyouts** (replacing 10 legacy tabs + 2 standalone pages):
  1. **System (`Command & Architecture`)**: Gearbox, VRAM & GPU Tenants, Consciousness Matrix, Service Health, Interactive D3 Service/Component Blueprint Graph & Docs.
  2. **Immune (`Ops & Immune`)**: Sleep/Wake, Prime Wake Triggers, Doctor Irritations/Alarms/Dissonance, Surgeon Code Diff Approval Queue, Chaos Monkey + Serenity.
  3. **Memory (`Memory & Corpus`)**: Merges **Memory Palace** (People, Lookups, Memories, Conversations, Works, Knowledge Graph), **Knowledge & Curriculum Queue**, **Workspace Files** (read/edit/save), and **World Merges**.
  4. **Audio (`Audio & Voice`)**: Live STT/TTS engine telemetry & sparklines, Host Audio Listener daemon, Discord Voice Auto-Answer whitelist.
  5. **Lab (`Training & Eval`)**: Live QLoRA Training Monitor, Historical Training Runs, Cognitive Battery, Pipeline, and Consent Sovereignty Test Engine.
- **Detachable Secondary Windows**:
  - **Diagnostics Window**: Dual-split multi-service Logs (all 7 services + Generation + Change Log + regex history search) + multi-tab `xterm.js` Container Terminals.
  - **Ambient Presence Orb** (always-on-top floating companion) & **Full Neural Brain Monitor**.
- **Single-Connection Stream Multiplexer**: Local Telemetry Hub (`server/`) subscribes once to `gaia-web` SSE streams & `gaia-audio` WS and fans out over one WebSocket (`/ws/telemetry`) to all windows — eliminating CORS issues and HTTP/1.1 6-connection SSE limits.

---

## Quick Start

### 1. Browser / WireGuard Mode (Works immediately from WSL2, Windows, Linux, or LAN)
```bash
cd /gaia/GAIA_Project/gaia-studio
npm install
npm run build
npm start
# Open http://localhost:6430
# Remote over WireGuard: GAIA_STUDIO_HOST=<wg-address> npm start
```
For live hot-reload development:
```bash
npm run dev
# UI on http://localhost:6431  |  Hub/Proxy on http://localhost:6430
```

### 2. Windows Native Desktop App (targeting GAIA running in WSL2)
From PowerShell on Windows:
```powershell
.\scripts\launch-windows.ps1
```
*(Uses WSL2 localhost forwarding to `http://127.0.0.1:6414` and `http://127.0.0.1:8080` with full native Windows GPU acceleration and multi-monitor windows.)*

Run it from a copy of `gaia-studio` on the Windows side (e.g. `C:\GAIA\gaia-studio`, with its own `npm install`): the WSL `node_modules` hold Linux binaries, and running from a `\\wsl$` path is slow.

#### System tray
The desktop app lives in the tray (notification area) as a small orb whose colour follows GAIA:
cyan awake · violet drowsy/meditating/parked · indigo asleep · ember doctor alarm · grey gaia-web unreachable. Hover for the state, e.g. `GAIA Studio — Awake · 1 alarm`.

- **Left-click** shows/hides the main window. **Right-click** for Orb Companion, Neural Monitor, Diagnostics, Keep on Top, **Start with Windows**, and Quit.
- Closing the main window hides it to the tray; the hub stays connected. Quit from the tray menu.
- Launching Studio again brings the running one forward (single instance).
- *Start with Windows* registers a login item that starts hidden in the tray (`--hidden`).
- `GAIA_STUDIO_TRAY=0` turns the tray off (closing the main window quits, as before).

### 3. Arch Native / GAIA-OS (KDE Plasma Wayland/X11)
```bash
chmod +x scripts/launch-arch.sh
./scripts/launch-arch.sh
```
Install as a desktop entry on Arch:
```bash
cp -f scripts/gaia-studio.desktop ~/.local/share/applications/
```

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `GAIA_WEB_URL` | `http://127.0.0.1:6414` | Upstream `gaia-web` gateway URL |
| `GAIA_AUDIO_URL` | `http://127.0.0.1:8080` | Upstream `gaia-audio` status/control URL |
| `GAIA_STUDIO_PORT` | `6430` | Port for the local Telemetry Hub & web server |
| `GAIA_STUDIO_HOST` | `127.0.0.1` | Bind address. Loopback by default because the server proxies container shells and file writes; set it to the WireGuard address (or `0.0.0.0`) to reach the Studio remotely |
| `GAIA_STUDIO_TRUSTED_ORIGINS` | *(none)* | Extra comma-separated origins allowed to send writes / open WebSockets (cross-site requests are refused) |
| `GAIA_STUDIO_TRAY` | `1` | Desktop app: `0` disables the tray icon and close-to-tray |

Ports 6416/6417 are taken by `gaia-core-candidate` and `gaia-web-candidate`, hence 6430 (hub) and 6431 (Vite dev UI).

**Electron in WSL2:** `npm install` here may skip Electron's binary download (`node_modules/electron/dist` missing). Run `node node_modules/electron/install.js`, or use browser mode from WSL and the Windows launcher for the desktop app.
