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
# Open http://localhost:6416
```
For live hot-reload development:
```bash
npm run dev
# UI on http://localhost:6417  |  Hub/Proxy on http://localhost:6416
```

### 2. Windows Native Desktop App (targeting GAIA running in WSL2)
From PowerShell on Windows:
```powershell
.\scripts\launch-windows.ps1
```
*(Uses WSL2 localhost forwarding to `http://127.0.0.1:6414` and `http://127.0.0.1:8081` with full native Windows GPU acceleration and multi-monitor windows.)*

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
| `GAIA_AUDIO_URL` | `http://127.0.0.1:8081` | Upstream `gaia-audio` status/control URL |
| `GAIA_STUDIO_PORT` | `6416` | Port for the local Telemetry Hub & web server |
| `GAIA_STUDIO_HOST` | `0.0.0.0` | Bind address for web/WireGuard mode |
