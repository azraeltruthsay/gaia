/**
 * GAIA Mission Control — Dashboard JavaScript
 *
 * Alpine.js component architecture:
 *   Stores: Alpine.store('nav'), Alpine.store('header')
 *   Dashboard: chatPanel(), systemPanel(), audioWidget(), voiceWidget(), blueprintPanel()
 *   Commands: hooksPanel()
 *   Files: fileBrowser()
 *   Knowledge: knowledgeBrowser()
 *   Terminal: terminalPanel() + xterm.js
 *   D3 graph + canvas sparklines remain imperative, called from Alpine lifecycle hooks.
 */

// ── Configuration ────────────────────────────────────────────────────────────

const POLL_INTERVAL = 10_000; // system state poll every 10s
const CHAT_TIMEOUT = 300_000; // 5 minute timeout for chat
const HOOKS_POLL_INTERVAL = 15_000; // hooks status poll every 15s

// ── SSE Connection Registry & Cleanup ────────────────────────────────────────
// Browsers limit concurrent HTTP/1.1 connections to ~6 per origin.
// SSE (EventSource) connections hold slots open indefinitely.
// On refresh, old connections linger → new page can't connect → stuck.
// This registry tracks all SSE connections and closes them on unload.
const _sseRegistry = new Map();   // EventSource -> how to reopen it (or null)
function _registerSSE(es, reopen) { _sseRegistry.set(es, reopen || null); return es; }
function _unregisterSSE(es) { _sseRegistry.delete(es); }
function _closeAllSSE() { for (const es of _sseRegistry.keys()) { try { es.close(); } catch {} } _sseRegistry.clear(); }
window.addEventListener('beforeunload', _closeAllSSE);
window.addEventListener('pagehide', _closeAllSSE);
// 2026-12-01: a hidden tab (screen locked, another tab in front) kept its
// streams; the connections dropped or went half-open, reconnects piled onto
// the ~6 per-origin slots, and every request after that queued: the page
// froze until the tab was closed. A hidden page now closes its streams and
// reopens them when it is shown again.
let _sseSuspended = [];
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    const fns = new Set();
    for (const [es, reopen] of _sseRegistry) {
      if (reopen && es.readyState !== EventSource.CLOSED) fns.add(reopen);
      try { es.close(); } catch {}
    }
    _sseRegistry.clear();
    _sseSuspended = [...fns];
  } else {
    const fns = _sseSuspended; _sseSuspended = [];
    for (const fn of fns) { try { fn(); } catch (e) { console.warn('stream resume failed', e); } }
  }
});

// ── Shared Utilities ──────────────────────────────────────────────────────────

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

function formatDuration(seconds) {
  if (!seconds || seconds <= 0) return '--';
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function timeAgo(isoString) {
  if (!isoString) return '';
  const diff = Date.now() - new Date(isoString).getTime();
  const secs = Math.floor(diff / 1000);
  if (secs < 60) return 'just now';
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  return `${days}d ago`;
}

function _genHex8() {
  return Math.random().toString(16).slice(2, 10);
}

function drawSparkline(canvas, values, color) {
  if (!canvas || values.length < 2) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const max = Math.max(...values, 1);
  const step = w / (values.length - 1);
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  values.forEach((v, i) => {
    const x = i * step;
    const y = h - (v / max) * (h - 4) - 2;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  if (values.length > 0) {
    const last = values[values.length - 1];
    ctx.fillStyle = color;
    ctx.font = '9px monospace';
    ctx.fillText(`${Math.round(last)}ms`, w - 40, 10);
  }
}

// ── Alpine Stores ─────────────────────────────────────────────────────────────

document.addEventListener('alpine:init', () => {
  Alpine.store('nav', {
    // ?view=palace links straight to a tab.
    currentView: new URLSearchParams(location.search).get('view') || localStorage.getItem('gaia_active_tab') || 'chat',
    tabs: [
      { id: 'chat', label: 'Chat' },
      { id: 'dashboard', label: 'Dashboard' },
      { id: 'hooks', label: 'Commands' },
      { id: 'files', label: 'Files' },
      { id: 'knowledge', label: 'Knowledge' },
      { id: 'palace', label: 'Palace' },
      { id: 'audio', label: 'Audio' },
      { id: 'terminal', label: 'Terminal' },
      { id: 'consent', label: 'Consent' },
      { id: 'logs', label: 'Logs' },
    ],
    switchView(viewName) {
      localStorage.setItem('gaia_active_tab', viewName);
      this.currentView = viewName;
    },
  });

  Alpine.store('header', {
    serviceCount: '-- services',
    pendingCount: '-- pending',
    pendingWarn: false,
    discordStatus: 'discord: --',
    discordClass: 'badge',
    discordTitle: 'Discord connectivity',
  });

  // Commands view flyout overlays (m610): single-active panel, toggled from the
  // HUD icon rail. status.<id> drives each rail icon's nominal/attention/alarm
  // dot, written by that group's own existing poll routine (see hooksPanel,
  // lifecyclePanel, doctorPanel, chaosPanel, trainingMonitor below).
  Alpine.store('flyout', {
    active: null,
    status: { gearbox: 'nominal', ops: 'nominal', immune: 'nominal', training: 'nominal' },
    _rank: { nominal: 0, attention: 1, alarm: 2 },
    open(id) { this.active = id; },
    close() { this.active = null; },
    toggle(id) { this.active = (this.active === id) ? null : id; },
    // Raise-only write: a second signal source for the same dot (e.g. chaos
    // serenity alongside doctor alarms both feed 'immune') can bump severity
    // up but never silently overwrite a worse state a sibling poll just set.
    escalate(id, severity) {
      if (this._rank[severity] > this._rank[this.status[id]]) this.status[id] = severity;
    },
  });

  // ── Shared Chat Store (Multi-Conversation) ────────────────────────────
  // Single source of truth for all conversations, shared between Chat tab and Dashboard panel.
  const CONV_STORAGE_KEY = 'gaia_conversations';
  const OLD_CHAT_STORAGE_KEY = 'gaia_chat_history';
  const CHAT_MAX_STORED = 200;

  const chatStore = {
    conversations: {},
    activeId: null,
    sending: false,
    sidebarOpen: false,
    sidebarPinned: false,
    _nextMsgId: 0,
    _sseConnected: false,
    _autoSSE: null,

    // Context pool
    contextPool: { summaries: [], lastUpdated: null },

    // ── Getters ──

    getActive() {
      return this.conversations[this.activeId] || null;
    },

    getMessages() {
      const active = this.getActive();
      return active ? active.messages : [];
    },

    getSortedList() {
      return Object.values(this.conversations).sort((a, b) => {
        return new Date(b.updatedAt) - new Date(a.updatedAt);
      });
    },

    // ── Conversation CRUD ──

    createConversation(title) {
      const id = `conv_${_genHex8()}`;
      const sessionId = `web_${_genHex8()}`;
      const now = new Date().toISOString();
      this.conversations[id] = {
        id,
        sessionId,
        title: title || 'New conversation',
        messages: [],
        contextMode: 'pooled',
        joinedFrom: [],
        createdAt: now,
        updatedAt: now,
      };
      this.activeId = id;
      this._save();
      return id;
    },

    switchConversation(id) {
      if (this.conversations[id]) {
        this.activeId = id;
        this._save();
      }
    },

    deleteConversation(id) {
      delete this.conversations[id];
      const remaining = this.getSortedList();
      if (remaining.length > 0) {
        this.activeId = remaining[0].id;
      } else {
        this.createConversation('General');
      }
      this._save();
    },

    renameConversation(id, title) {
      const conv = this.conversations[id];
      if (conv) {
        conv.title = title;
        conv.updatedAt = new Date().toISOString();
        this._save();
      }
    },

    // ── Messages (operate on active conversation) ──

    addMessage(text, type) {
      const active = this.getActive();
      if (!active) return;
      active.messages.push({ text, type, id: this._nextMsgId++, ts: new Date().toISOString() });
      active.updatedAt = new Date().toISOString();
      // Trim to max stored
      if (active.messages.length > CHAT_MAX_STORED) {
        active.messages = active.messages.slice(-CHAT_MAX_STORED);
      }
      this._save();
    },

    addMessageTo(sessionId, text, type) {
      const conv = Object.values(this.conversations).find(c => c.sessionId === sessionId);
      if (!conv) return false;
      conv.messages.push({ text, type, id: this._nextMsgId++, ts: new Date().toISOString() });
      conv.updatedAt = new Date().toISOString();
      if (conv.messages.length > CHAT_MAX_STORED) {
        conv.messages = conv.messages.slice(-CHAT_MAX_STORED);
      }
      this._save();
      return true;
    },

    // aidw.10: she corrected one of her messages in this conversation.
    editMessage(sessionId, containing, newText) {
      if (!sessionId || !containing || !newText) return false;
      const conv = Object.values(this.conversations).find(c => c.sessionId === sessionId);
      if (!conv) return false;
      for (let i = conv.messages.length - 1; i >= 0; i--) {
        const m = conv.messages[i];
        if ((m.type === 'gaia' || m.type === 'gaia-auto') && (m.text || '').includes(containing)) {
          // Keep the "[Core]" / "[Prime]" label the page shows; her history has none.
          const label = (m.text.match(/^\s*\[[^\]\n]{1,40}\]\s*/) || [''])[0];
          m.text = /^\s*\[[^\]\n]{1,40}\]/.test(newText) ? newText : label + newText;
          m.editedAt = new Date().toISOString();
          conv.updatedAt = m.editedAt;
          this._save();
          return true;
        }
      }
      return false;
    },

    clearHistory() {
      const active = this.getActive();
      if (!active) return;
      active.messages = [];
      this._nextMsgId = 0;
      active.updatedAt = new Date().toISOString();
      this._save();
      this.addMessage('Chat history cleared.', 'system');
    },

    // ── Session plumbing ──

    getSessionId() {
      const active = this.getActive();
      return active ? active.sessionId : `web_${_genHex8()}`;
    },

    // ── Context ──

    setContextMode(id, mode) {
      const conv = this.conversations[id];
      if (conv) {
        conv.contextMode = mode;
        this._save();
      }
    },

    joinContext(targetId, srcId) {
      const target = this.conversations[targetId];
      const src = this.conversations[srcId];
      if (!target || !src) return;
      if (!target.joinedFrom.includes(srcId)) {
        target.joinedFrom.push(srcId);
      }
      // Add a system message noting the join
      const prevActive = this.activeId;
      this.activeId = targetId;
      this.addMessage(`Context joined from "${src.title}"`, 'system');
      this.activeId = prevActive;
    },

    addToPool(convId) {
      const conv = this.conversations[convId];
      if (!conv || conv.messages.length === 0) return;
      // Generate a simple summary from recent messages
      const userMsgs = conv.messages.filter(m => m.type === 'user').map(m => m.text);
      const summary = userMsgs.slice(-5).join(' | ').slice(0, 200) || '(empty conversation)';
      this.contextPool.summaries.push({
        conversationId: convId,
        title: conv.title,
        summary,
        addedAt: new Date().toISOString(),
      });
      // Prune to 20 max
      if (this.contextPool.summaries.length > 20) {
        this.contextPool.summaries = this.contextPool.summaries.slice(-20);
      }
      this.contextPool.lastUpdated = new Date().toISOString();
      this._save();
      this.addMessage('Conversation added to context pool.', 'system');
    },

    // ── Auto-title ──

    autoTitle(convId, firstMsg) {
      const conv = this.conversations[convId];
      if (!conv) return;
      let title = firstMsg.trim();
      if (title.length > 40) {
        title = title.slice(0, 37) + '...';
      }
      conv.title = title;
      conv.updatedAt = new Date().toISOString();
      this._save();
    },

    // ── Persistence ──

    _save() {
      try {
        const data = {
          activeId: this.activeId,
          conversations: this.conversations,
          contextPool: this.contextPool,
        };
        localStorage.setItem(CONV_STORAGE_KEY, JSON.stringify(data));
      } catch { /* storage full or unavailable */ }
    },

    _load() {
      try {
        const raw = localStorage.getItem(CONV_STORAGE_KEY);
        if (raw) {
          const data = JSON.parse(raw);
          if (data.conversations && typeof data.conversations === 'object') {
            this.conversations = data.conversations;
            this.activeId = data.activeId || null;
            if (data.contextPool) this.contextPool = data.contextPool;
            // Recalculate _nextMsgId from all messages
            let maxId = 0;
            for (const conv of Object.values(this.conversations)) {
              for (const msg of (conv.messages || [])) {
                if ((msg.id ?? 0) > maxId) maxId = msg.id;
              }
            }
            this._nextMsgId = maxId + 1;
            return true;
          }
        }
      } catch { /* ignore corrupt storage */ }
      return false;
    },

    _migrate() {
      try {
        const raw = localStorage.getItem(OLD_CHAT_STORAGE_KEY);
        if (!raw) return false;
        const saved = JSON.parse(raw);
        if (!Array.isArray(saved) || saved.length === 0) return false;
        const id = `conv_${_genHex8()}`;
        const sessionId = `web_${_genHex8()}`;
        const now = new Date().toISOString();
        this.conversations[id] = {
          id,
          sessionId,
          title: 'General',
          messages: saved,
          contextMode: 'pooled',
          joinedFrom: [],
          createdAt: now,
          updatedAt: now,
        };
        this.activeId = id;
        this._nextMsgId = Math.max(...saved.map(m => m.id ?? 0)) + 1;
        // Remove old key
        localStorage.removeItem(OLD_CHAT_STORAGE_KEY);
        this._save();
        return true;
      } catch { return false; }
    },

    // ── SSE (messages go to active conversation) ──

    connectAutoStream() {
      if (this._sseConnected) return;
      this._sseConnected = true;
      const connect = () => {
        this._autoSSE = _registerSSE(new EventSource('/api/autonomous/stream'),
          () => { this._sseConnected = false; this.connectAutoStream(); });
        this._autoSSE.onmessage = (evt) => {
          try {
            const data = JSON.parse(evt.data);
            if (data.type === 'edit') {
              this.editMessage(data.session_id, data.containing, data.new_text);
              return;
            }
            if (!data.text) return;
            // wtfr: a follow-up for one conversation (a promise kept, a long
            // read finished) goes to that conversation, not whichever is open;
            // one this page doesn't have belongs to another browser.
            if (data.session_id) {
              this.addMessageTo(data.session_id, data.text, 'gaia-auto');
              return;
            }
            this.addMessage(data.text, 'gaia-auto');
          } catch { /* ignore */ }
        };
        this._autoSSE.onerror = () => {
          this._autoSSE.close();
          this._sseConnected = false;
          setTimeout(() => { this._sseConnected = false; this.connectAutoStream(); }, 5000);
        };
      };
      connect();
    },

    async fetchGreeting() {
      try {
        const resp = await fetch('/api/system/sleep');
        if (resp.ok) {
          const data = await resp.json();
          const state = data.state || data.sleep_state || 'unknown';
          if (state === 'ASLEEP' || state === 'DROWSY') {
            this.addMessage("I'm currently resting. Send a message to wake me up.", 'gaia');
          } else {
            this.addMessage("I'm here. What would you like to talk about?", 'gaia');
          }
        }
      } catch { /* Core unreachable */ }
    },
  };

  // Initialize: load existing data, migrate old format, or create first conversation
  const loaded = chatStore._load();
  if (!loaded) {
    const migrated = chatStore._migrate();
    if (!migrated) {
      chatStore.createConversation('General');
      chatStore.addMessage('Mission Control online.', 'system');
      chatStore.fetchGreeting();
    }
  }
  // Ensure there's an active conversation
  if (!chatStore.activeId || !chatStore.conversations[chatStore.activeId]) {
    const list = Object.keys(chatStore.conversations);
    if (list.length > 0) {
      chatStore.activeId = list[0];
    } else {
      chatStore.createConversation('General');
      chatStore.addMessage('Mission Control online.', 'system');
      chatStore.fetchGreeting();
    }
  }
  chatStore.connectAutoStream();

  Alpine.store('chat', chatStore);

  // Resting gear toggle (Azrael, 2026-11-10): the gear she wakes into and
  // returns to. Same setting as !gear1 / !gear2 in chat; shifts now when she's
  // in an everyday gear.
  Alpine.store('gear', {
    resting: null,
    busy: false,
    async load() {
      try {
        const r = await (await fetch('/api/system/lifecycle/resting_gear')).json();
        if (r.gear) this.resting = r.gear;
      } catch (e) { /* gearbox unreachable: leave the toggle unset */ }
    },
    async set(gear) {
      if (this.busy || gear === this.resting) return;
      this.busy = true;
      try {
        const r = await (await fetch('/api/system/lifecycle/resting_gear', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ gear, shift_now: true, set_by: 'web toggle' }),
        })).json();
        if (r.ok) {
          this.resting = r.gear;
          const who = r.gear === '1' ? 'Core on the GPU is her voice' : 'Prime on the GPU is her voice';
          Alpine.store('chat').addMessage(
            `Resting gear ${r.gear}: ${who}.${r.shifting_to ? ' Shifting now.' : ''}`, 'system');
        } else {
          Alpine.store('chat').addMessage(`Couldn't change gear: ${r.error || r.detail || 'unknown error'}`, 'system');
        }
      } catch (e) {
        Alpine.store('chat').addMessage(`Couldn't change gear: ${e.message}`, 'system');
      } finally {
        this.busy = false;
      }
    },
  });
});

// ── Orchestrator Panel Component ──────────────────────────────────────────────

function orchestratorPanel() {
  return {
    tiers: [],
    containers: [],
    lifecycleState: '--',
    vramUsed: 0,
    vramFree: 0,
    vramExternal: 0,
    vramPercent: 0,
    tenant: null,
    actionMsg: '',
    history: [],
    _pollTimer: null,

    get lifecycleClass() {
      const s = this.lifecycleState;
      return s === 'awake' ? 'ok' : s === 'focusing' ? 'warn' : s === 'sleep' ? 'dim' : '';
    },

    consciousnessColor(state) {
      return state === 'conscious' ? '#4caf50' : state === 'subconscious' ? '#ff9800' : '#555';
    },

    init() {
      this._poll();
      this._pollTimer = setInterval(() => this._poll(), 5000);
    },

    destroy() {
      if (this._pollTimer) clearInterval(this._pollTimer);
    },

    async _poll() {
      try {
        // Consciousness matrix
        const matrixResp = await fetch('/api/system/consciousness');
        if (matrixResp.ok) {
          const matrix = await matrixResp.json();
          const vals = Object.values(matrix);
          // Force Alpine reactivity by splicing into the existing array
          this.tiers.splice(0, this.tiers.length, ...vals);
        }
      } catch (e) { console.warn('Orchestrator: consciousness fetch failed', e); }

      try {
        // Lifecycle state (has container details + VRAM + history)
        const lcResp = await fetch('/api/system/lifecycle/state');
        if (lcResp.ok) {
          const lc = await lcResp.json();
          this.lifecycleState = lc.state || '--';
          // Prefer measured (pynvml) figures — the tracked-tier sum hides
          // external tenants like the vLLM candidate.
          const total = (lc.vram_total_mb || 16000);
          this.vramUsed = (lc.vram_actual_used_mb != null) ? lc.vram_actual_used_mb : (lc.vram_used_mb || 0);
          this.vramFree = (lc.vram_actual_free_mb != null) ? lc.vram_actual_free_mb : (lc.vram_free_mb || 0);
          this.vramExternal = lc.vram_external_mb || 0;
          this.tenant = lc.vram_tenant || null;
          this.vramPercent = total > 0 ? Math.round((this.vramUsed / total) * 100) : 0;

          // Container states from tier data
          if (lc.tiers) {
            const cs = Object.entries(lc.tiers).map(([name, t]) => ({
              name,
              device: t.device || 'unknown',
              model_loaded: t.model_loaded || false,
              vram_mb: t.vram_mb || 0,
              healthy: t.healthy || false,
            }));
            this.containers.splice(0, this.containers.length, ...cs);
          }
        }
      } catch (e) { console.warn('Orchestrator: lifecycle fetch failed', e); }

      try {
        // Transition history
        const histResp = await fetch('/api/system/lifecycle/history');
        if (histResp.ok) {
          const data = await histResp.json();
          const hist = (data.history || data || []).slice(-10).reverse();
          this.history.splice(0, this.history.length, ...hist);
        }
      } catch (e) { console.warn('Orchestrator: history fetch failed', e); }
    },

    async transition(target) {
      this.actionMsg = `${target}: requested...`;
      try {
        const resp = await fetch(`/api/system/consciousness/${target}`, { method: 'POST' });
        if (resp.ok) {
          this.actionMsg = `${target}: transition started (gear buttons don't free external VRAM)`;
          setTimeout(() => this._poll(), 1000);
          setTimeout(() => { this.actionMsg = ''; }, 8000);
        } else {
          this.actionMsg = `${target}: failed (${resp.status})`;
        }
      } catch (e) {
        this.actionMsg = `${target}: ${e.message}`;
      }
    },

    async releaseGpu() {
      // Deep-sleep + stop the external VRAM tenant behind a user hold.
      this.actionMsg = 'releasing GPU (stopping external tenant)...';
      try {
        const resp = await fetch('/api/system/lifecycle/release_gpu', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'dashboard release' }),
        });
        const r = await resp.json();
        this.actionMsg = r.ok
          ? `GPU released — ${r.vram_used_mb ?? '?'} MB still resident (STT/desktop)`
          : `release failed: ${r.error || 'unknown'}`;
      } catch (e) {
        this.actionMsg = `release failed: ${e.message}`;
      }
      setTimeout(() => this._poll(), 1000);
    },

    async restoreTenant() {
      this.actionMsg = 'restoring tenant...';
      try {
        const resp = await fetch('/api/system/lifecycle/restore_tenant', { method: 'POST' });
        const r = await resp.json();
        this.actionMsg = r.ok ? `${r.tenant} restarting` : `restore failed: ${r.error || 'unknown'}`;
      } catch (e) {
        this.actionMsg = `restore failed: ${e.message}`;
      }
      setTimeout(() => this._poll(), 1000);
    },
  };
}

// ── Chat Panel Component ──────────────────────────────────────────────────────

function chatPanel() {
  return {
    input: '',
    attachedImages: [],
    attachedAudio: null,           // {file, name, durationLabel}
    _nextAttachId: 1,
    dragOver: false,
    isRecording: false,
    _mediaRecorder: null,
    _recordChunks: [],
    _recordStartedAt: 0,

    init() {
      // Scroll to bottom on init
      this.$nextTick(() => {
        const el = this.$refs.messages;
        if (el) el.scrollTop = el.scrollHeight;
      });
    },

    clearHistory() { Alpine.store('chat').clearHistory(); },

    onFilesChosen(ev) {
      const files = Array.from(ev.target.files || []);
      files.forEach(f => this._addAttachment(f));
      ev.target.value = '';
    },

    onDropFiles(ev) {
      this.dragOver = false;
      const files = Array.from(ev.dataTransfer.files || []);
      files.forEach(f => this._addAttachment(f));
    },

    _addAttachment(file) {
      if (!file.type || !file.type.startsWith('image/')) return;
      if (file.size > 10 * 1024 * 1024) {
        Alpine.store('chat').addMessage(`"${file.name}" exceeds 10MB and was not attached.`, 'system');
        return;
      }
      const reader = new FileReader();
      reader.onload = (e) => {
        this.attachedImages.push({
          id: this._nextAttachId++,
          file,
          name: file.name,
          preview: e.target.result,
        });
      };
      reader.readAsDataURL(file);
    },

    removeAttachment(idx) {
      this.attachedImages.splice(idx, 1);
    },

    async toggleRecord() {
      if (this.isRecording) {
        // Stop
        if (this._mediaRecorder && this._mediaRecorder.state !== 'inactive') {
          this._mediaRecorder.stop();
        }
        return;
      }
      // Start
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        Alpine.store('chat').addMessage('Microphone access is unavailable in this browser.', 'system');
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        // Pick the first MIME the browser supports — preferring WAV-friendly
        // formats. The server accepts ogg/webm/mp3/wav.
        const candidates = [
          'audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/ogg',
          'audio/wav', 'audio/mp4',
        ];
        const mime = candidates.find(m => MediaRecorder.isTypeSupported(m)) || '';
        const opts = mime ? { mimeType: mime } : {};
        this._mediaRecorder = new MediaRecorder(stream, opts);
        this._recordChunks = [];
        this._recordStartedAt = Date.now();
        this._mediaRecorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) this._recordChunks.push(e.data);
        };
        this._mediaRecorder.onstop = () => {
          stream.getTracks().forEach(t => t.stop());
          const elapsedSec = (Date.now() - this._recordStartedAt) / 1000;
          const durationLabel = elapsedSec >= 60
            ? `${Math.floor(elapsedSec / 60)}m${Math.round(elapsedSec % 60)}s`
            : `${elapsedSec.toFixed(1)}s`;
          const blob = new Blob(this._recordChunks, { type: this._mediaRecorder.mimeType || 'audio/webm' });
          const ext = (blob.type.includes('webm') ? 'webm'
                     : blob.type.includes('ogg') ? 'ogg'
                     : blob.type.includes('wav') ? 'wav'
                     : blob.type.includes('mp4') ? 'm4a' : 'webm');
          const file = new File([blob], `recording-${Date.now()}.${ext}`, { type: blob.type });
          this.attachedAudio = { file, name: file.name, durationLabel };
          this.isRecording = false;
        };
        this._mediaRecorder.start();
        this.isRecording = true;
      } catch (err) {
        Alpine.store('chat').addMessage(`Microphone error: ${err.message}`, 'system');
        this.isRecording = false;
      }
    },

    formatTimestamp(ts) {
      if (!ts) return '';
      return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    },

    renderMessage(msg) {
      if ((msg.type === 'gaia' || msg.type === 'gaia-auto') && typeof marked !== 'undefined') {
        return marked.parse(msg.text);
      }
      return escapeHtml(msg.text);
    },

    async send() {
      const store = Alpine.store('chat');
      const text = this.input.trim();
      const images = this.attachedImages.slice();
      const audio = this.attachedAudio;
      if ((!text && images.length === 0 && !audio) || store.sending) return;

      // Auto-title on first user message in a new conversation
      const active = store.getActive();
      const isFirstUserMsg = active && active.messages.filter(m => m.type === 'user').length === 0;

      const userMsgText = text
        || (audio ? `[audio: ${audio.name} (${audio.durationLabel})]`
        : (images.length === 1
            ? `[image: ${images[0].name}]`
            : `[${images.length} images]`));
      const userMsg = { text: userMsgText, type: 'user' };
      if (images.length > 0) {
        userMsg.images = images.map(im => ({ name: im.name, preview: im.preview }));
      }
      store.addMessage(userMsgText, 'user');
      this.input = '';
      this.attachedImages = [];
      this.attachedAudio = null;
      store.sending = true;

      if (isFirstUserMsg && active) {
        store.autoTitle(active.id, userMsgText);
      }

      try {
        let resp;
        if (images.length > 0 || audio) {
          const fd = new FormData();
          fd.append('text', text);
          for (const im of images) fd.append('files', im.file, im.name);
          if (audio) fd.append('files', audio.file, audio.name);
          resp = await fetch('/process_user_input_multipart', {
            method: 'POST',
            headers: { 'X-Session-ID': store.getSessionId() },
            body: fd,
            signal: AbortSignal.timeout(CHAT_TIMEOUT),
          });
        } else {
          resp = await fetch(`/process_user_input?user_input=${encodeURIComponent(text)}`, {
            method: 'POST',
            headers: { 'X-Session-ID': store.getSessionId() },
            signal: AbortSignal.timeout(CHAT_TIMEOUT),
          });
        }
        if (!resp.ok) {
          try {
            const errData = await resp.json();
            store.addMessage(`Error ${resp.status}: ${errData.detail || errData.response || 'unknown'}`, 'system');
          } catch {
            store.addMessage(`Error ${resp.status}`, 'system');
          }
          return;
        }
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let responseText = '';

        const messages = store.getMessages();
        let streamId = store._nextMsgId++;
        messages.push({ text: '', type: 'gaia streaming', id: streamId, ts: new Date().toISOString() });
        store._save();
        let replyDone = false;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop();

          for (const line of lines) {
            if (!line.trim()) continue;
            try {
              const chunk = JSON.parse(line);
              if (chunk.type === 'reply_done') {
                // Her reply is whole; the stream stays open while her other mind
                // reads it. Finish this message and free the input now; a
                // follow-up, if one comes, is a message of its own.
                const msg = messages.find(m => m.id === streamId);
                if (msg) { msg.type = 'gaia'; msg.text = responseText.trim() || '(no response)'; }
                store._save();
                store.sending = false;
                window._synthPrimePulse = false;
                replyDone = true;
                responseText = '';
                continue;
              }
              if (chunk.type === 'retract') {
                // zdrj: what she wrote before a tool call, taken back; the
                // answer with the tool's result follows.
                responseText = '';
                const msg = messages.find(m => m.id === streamId);
                if (msg) msg.text = '';
                continue;
              }
              if (chunk.type === 'status') {
                // She was asleep: say so while she wakes, until her first word
                // replaces it (the bubble sat empty, and looked stuck).
                const msg = messages.find(m => m.id === streamId);
                if (msg && !responseText) {
                  msg.text = chunk.value === 'awake' ? ''
                    : chunk.value === 'waking' ? `GAIA was asleep, waking her up… (${chunk.waited_s || 0}s)`
                    : (chunk.value || '');
                }
                continue;
              }
              if (chunk.type === 'token' && replyDone && !messages.find(m => m.id === streamId && m.type === 'gaia streaming')) {
                streamId = store._nextMsgId++;
                messages.push({ text: '', type: 'gaia streaming', id: streamId, ts: new Date().toISOString() });
              }
              if (chunk.type === 'token') {
                responseText += chunk.value || '';
                const msg = messages.find(m => m.id === streamId);
                if (msg) msg.text = responseText;
                this.$nextTick(() => {
                  const el = this.$refs.messages;
                  if (el) el.scrollTop = el.scrollHeight;
                });
                // Detect which tier is responding and inject synthetic brain activity
                const val = chunk.value || '';
                if (val.includes('Escalating to Prime') || val.includes('[(Thinker) Prime]') || val.includes('[(Sovereign) Prime]')) {
                  // Prime is thinking — pulse the frontal lobe
                  window._synthPrimePulse = true;
                } else if (val.includes('[(Operator) Core]') || val.includes('[Core]')) {
                  window._synthTier = 'core';
                }
                // While Prime is generating, keep pulsing
                if (window._synthPrimePulse) {
                  window._synthPrimeTimer = Date.now();
                }
              } else if (chunk.type === 'final') {
                responseText = chunk.value || responseText;
              } else if (chunk.type === 'error') {
                const msg = messages.find(m => m.id === streamId);
                if (msg) { msg.text = `Error: ${chunk.value || 'unknown'}`; msg.type = 'system'; }
                return;
              }
            } catch { /* skip */ }
          }
        }

        const finalMsg = messages.find(m => m.id === streamId);
        if (finalMsg && finalMsg.type === 'gaia streaming') {
          finalMsg.type = 'gaia';
          finalMsg.text = responseText.trim() || '(no response)';
        }
        store._save();
        // Stop synthetic Prime pulse when response completes
        window._synthPrimePulse = false;
      } catch (err) {
        Alpine.store('chat').addMessage(`Connection error: ${err.message}`, 'system');
      } finally {
        Alpine.store('chat').sending = false;
      }
    },
  };
}

// ── Neural Mind Map Component ─────────────────────────────────────────────────
// Unified brain — all three cognitive tiers mapped to anatomical regions
// Sagittal side-view: Frontal/Prime (left/top), Brain stem/Nano (bottom-right)

// Brain visualization uses a real anatomical SVG (Human-brain.svg from Wikimedia)
// loaded as an <image> element in the SVG, with our neural fibers overlaid.
// Original SVG viewBox: 0 0 1024 732 — we scale to fit our 280x400 viewport.
// Brain regions are positioned to match the anatomical illustration.
const BRAIN_SVG_URL = '/static/brain.svg';
const BRAIN_SVG_VIEWBOX = { w: 1024, h: 732 };  // original dimensions
// Viewport dimensions — all neuron coordinates are relative to this
const VP = { w: 280, h: 225, imgY: 20, imgH: 200 };

// Legacy path data kept as fallback (not rendered when SVG image loads)
const BRAIN_OUTLINE =
  // Frontal pole (bottom-left, rounded)
  'M 32,215 C 28,205 25,192 24,178' +
  // Prefrontal cortex — ascending, slight orbital bulge
  ' C 23,162 25,145 30,128' +
  // Inferior frontal gyrus — small bump
  ' C 33,118 37,108 42,98' +
  // Middle frontal gyrus — gentle undulation ascending
  ' C 48,86 56,74 65,63' +
  // Superior frontal gyrus — reaching the dome
  ' C 74,53 85,44 97,37 C 108,31 120,28 132,26' +
  // Precentral gyrus — bump before central sulcus
  ' C 142,25 150,24 157,26 C 162,28 165,32 167,28' +
  // CENTRAL SULCUS — distinctive notch (key landmark)
  ' C 169,24 172,22 175,25' +
  // Postcentral gyrus — bump after central sulcus
  ' C 178,28 181,32 183,28 C 186,25 190,26 194,28' +
  // Superior parietal — continuing the dome
  ' C 202,32 210,38 217,47' +
  // Parieto-occipital transition — curving back and down
  ' C 224,56 230,68 234,82' +
  // Occipital lobe — narrowing toward back
  ' C 238,98 241,116 243,135 C 244,152 244,168 242,183' +
  // Occipital pole — slight point
  ' C 240,195 236,206 230,215' +
  // Pre-occipital notch — dip before cerebellum junction
  ' C 225,222 218,228 210,232' +
  // Inferior temporal/occipital boundary
  ' C 200,237 188,240 175,242' +
  // Temporal lobe underside — long flat curve forward
  ' C 158,244 140,244 122,242 C 104,240 86,236 72,230' +
  // Temporal pole — rounded front of temporal lobe
  ' C 58,224 46,218 38,212' +
  // Close — connect temporal pole back to frontal pole
  ' C 34,214 32,215 32,215 Z';

// Sylvian fissure — separates temporal from frontal/parietal
// Runs from anterior to posterior, angling upward
const BRAIN_SYLVIAN =
  'M 52,212 C 65,200 82,192 100,188' +
  ' C 120,184 142,184 162,188' +
  ' C 178,192 192,200 205,212';

// Central sulcus — deep groove from dome down toward Sylvian fissure
const BRAIN_CENTRAL_SULCUS =
  'M 171,25 C 169,40 166,58 162,78' +
  ' C 158,98 154,120 150,142' +
  ' C 147,158 144,172 142,185';

// Additional gyri texture — subtle cortical folds
const BRAIN_GYRI = [
  // Precentral sulcus
  'M 148,30 C 145,50 140,72 136,95 C 133,112 130,130 128,148',
  // Superior frontal sulcus
  'M 90,40 C 95,55 100,72 108,88 C 114,102 120,115 125,130',
  // Inferior frontal sulcus
  'M 50,105 C 62,98 78,92 95,90 C 110,88 125,90 138,95',
  // Intraparietal sulcus
  'M 190,32 C 195,50 200,72 205,95 C 208,112 210,130 210,148',
  // Superior temporal sulcus
  'M 62,222 C 80,214 100,208 125,206 C 148,205 170,208 190,216',
  // Parieto-occipital sulcus
  'M 220,52 C 224,72 228,98 230,125 C 232,148 232,170 228,190',
];

// Cerebellum — distinct foliated structure under occipital
const BRAIN_CEREBELLUM =
  'M 210,232 C 225,235 242,248 248,265' +
  ' C 253,280 250,298 240,310' +
  ' C 230,320 216,325 202,322' +
  ' C 188,318 178,308 174,295' +
  ' C 170,278 175,258 190,245' +
  ' C 196,240 204,236 210,232 Z';

// Cerebellum folia — horizontal striations (tree-of-life pattern)
const BRAIN_CEREBELLUM_FOLIA = [
  'M 182,260 C 198,255 220,256 242,264',
  'M 178,275 C 196,270 218,270 244,278',
  'M 178,288 C 196,283 218,284 242,292',
  'M 182,300 C 198,296 218,297 236,305',
  'M 190,310 C 205,307 220,308 232,314',
];

// Brain stem — pons + medulla, descending from center
const BRAIN_STEM =
  // Pons (wider, bulging)
  'M 172,280 C 168,285 165,295 166,308' +
  // Medulla (narrowing)
  ' C 167,322 170,340 172,358' +
  // Slight taper
  ' C 173,368 174,375 172,380' +
  // Return
  ' M 182,280 C 186,290 188,305 186,320' +
  ' C 184,338 180,355 178,370';

// Brain regions mapped to cognitive tiers and transformer layer ranges
// Sovereign Duality brain anatomy: Core=operator (mid+reflex), Prime=sovereign (frontal)
// Brain regions mapped to actual Wikimedia SVG anatomy boundaries
// SVG: 1024x732 scaled to 280x200 viewport, y_offset=20. Brain faces LEFT.
// 13 brain regions mapped to cognitive tiers, SAE domains, and transformer layers.
// Loaded from brain_region_atlas.json; fallback hardcoded below.
// Layout: butcher-diagram sagittal view — Prime=frontal, Core=mid+brainstem
let BRAIN_REGIONS = [
  // PRIME — frontal cortex (left side, higher cognition)
  { name: 'Prefrontal',    tier: 'prime', layerRange: [24, 31], cx: 36,  cy: 108, rx: 14, ry: 28, domains: ['reasoning','architecture'] },
  { name: 'Orbitofrontal', tier: 'prime', layerRange: [16, 24], cx: 30,  cy: 155, rx: 16, ry: 18, domains: ['safety','emotion'] },
  { name: "Broca's Area",  tier: 'prime', layerRange: [8, 16],  cx: 60,  cy: 165, rx: 18, ry: 12, domains: ['creative'] },
  { name: 'Motor Cortex',  tier: 'prime', layerRange: [4, 12],  cx: 88,  cy: 46,  rx: 24, ry: 14, domains: ['code'] },

  // CORE — temporal, parietal, occipital + reflex (triage, tools, vision, audio)
  { name: 'Somatosensory', tier: 'core',  layerRange: [0, 8],   cx: 165, cy: 42,  rx: 18, ry: 12, domains: ['identity'] },
  { name: 'Parietal',      tier: 'core',  layerRange: [8, 16],  cx: 148, cy: 48,  rx: 26, ry: 14, domains: ['architecture','reasoning'] },
  { name: "Wernicke's Area",tier:'core',  layerRange: [14, 22], cx: 145, cy: 155, rx: 20, ry: 12, domains: ['identity'] },
  { name: 'Temporal',      tier: 'core',  layerRange: [0, 10],  cx: 108, cy: 155, rx: 40, ry: 11, domains: ['emotion','factual'] },
  { name: 'Occipital',     tier: 'core',  layerRange: [18, 24], cx: 222, cy: 88,  rx: 18, ry: 28, domains: ['factual'] },
  { name: 'Visual Cortex', tier: 'core',  layerRange: [22, 24], cx: 232, cy: 135, rx: 14, ry: 22, domains: [] },

  // CORE (reflex) — brainstem, cerebellum, thalamus (triage & routing, formerly Nano)
  { name: 'Thalamus',      tier: 'core',  layerRange: [8, 16],  cx: 140, cy: 120, rx: 16, ry: 14, domains: ['time','architecture'] },
  { name: 'Cerebellum',    tier: 'core',  layerRange: [16, 23], cx: 205, cy: 178, rx: 36, ry: 18, domains: ['code'] },
  { name: 'Brain Stem',    tier: 'core',  layerRange: [0, 8],   cx: 152, cy: 192, rx: 16, ry: 20, domains: ['time','identity'] },
];

// Tier idle colors — anatomically coded
const TIER_IDLE_COLORS = {
  core:  '#90caf9',  // light blue — operator (triage + tools + reflex)
  prime: '#ce93d8',  // light purple — sovereign (deep reasoning)
  study: '#ffd54f',  // warm gold — learning/training
};

// Concept color palette — distinct hues for named features
const CONCEPT_PALETTE = [
  '#f44336', '#e91e63', '#9c27b0', '#673ab7', '#3f51b5',
  '#2196f3', '#00bcd4', '#009688', '#4caf50', '#8bc34a',
  '#cddc39', '#ffeb3b', '#ffc107', '#ff9800', '#ff5722',
  '#ef5350', '#ab47bc', '#5c6bc0', '#26a69a', '#66bb6a',
];
const _conceptColorMap = {};  // label -> color
let _conceptColorIdx = 0;
function _getConceptColor(label) {
  if (!label || label.startsWith('neuron_') || label.startsWith('feature_')) return null;
  if (_conceptColorMap[label]) return _conceptColorMap[label];
  _conceptColorMap[label] = CONCEPT_PALETTE[_conceptColorIdx % CONCEPT_PALETTE.length];
  _conceptColorIdx++;
  return _conceptColorMap[label];
}

// ── Region Edge Curves ──────────────────────────────────────────────────
// Each region has a 'start' edge (input, lower-left) and 'end' edge (output, upper-right).
// Defined as anchor points along the actual brain SVG anatomy.
// Neurons interpolate between these anchors.
// Coordinates are in viewport units (280x225) — scale with the SVG.

// Region edge curves — LONG sweeping arcs across each brain region.
// Extracted from cerebrum outline (path2179) via svgpathtools.
// Start edge = one boundary of the region, end edge = opposite boundary.
// Neurons arc from start to end, spanning the full region width.
const REGION_EDGES = {
  // PRIME — Frontal lobe (left side of brain)
  'Prefrontal': {
    // Top of dome → mid-frontal (sweeps from top-right to left)
    start: [[135.7,33.0],[152.8,34.2],[171.0,35.6],[186.2,40.1]],
    end:   [[28.6,77.0],[19.0,89.6],[11.6,104.5],[10.6,121.3]],
  },
  'Motor Cortex': {
    // Upper dome → descending frontal
    start: [[135.7,33.0],[152.8,34.2],[171.0,35.6],[186.2,40.1]],
    end:   [[54.7,55.0],[39.3,64.4],[28.6,77.0],[19.0,89.6]],
  },
  // CORE — Temporal, Parietal, Occipital
  'Temporal': {
    // Lower frontal boundary → temporal-occipital (sweeps along bottom)
    start: [[39.8,170.9],[58.5,171.2],[76.7,175.0],[88.0,187.4],[101.4,194.4]],
    end:   [[121.0,191.9],[135.0,184.3],[149.3,176.8],[163.5,172.7],[183.7,170.6]],
  },
  'Parietal': {
    // Upper back → dome top (sweeps across the top)
    start: [[215.9,54.5],[201.6,45.3],[186.2,40.1],[171.0,35.6]],
    end:   [[152.8,34.2],[135.7,33.0],[119.2,35.3],[102.5,37.1]],
  },
  'Occipital': {
    // Bottom-right → upper-right (sweeps up the back of the brain)
    start: [[183.7,170.6],[198.0,165.7],[214.4,163.3],[230.6,161.5],[248.2,160.5]],
    end:   [[260.0,136.1],[259.0,119.7],[255.0,104.5],[248.0,91.2],[230.3,65.3]],
  },
  // NANO — Cerebellum and Brain Stem (from separate SVG paths)
  'Cerebellum': {
    start: [[150.7,176.1],[154.2,188.6],[161.8,193.5],[174.8,200.5],[186.5,204.3]],
    end:   [[204.7,160.8],[219.6,160.1],[236.5,160.1],[243.9,169.2],[241.7,179.4]],
  },
  'Brain Stem': {
    start: [[141.6,178.3],[147.4,189.8],[157.0,195.8]],
    end:   [[165.7,204.3],[173.8,214.5],[184.3,208.4]],
  },
  // NEW REGIONS — added for 13-region butcher diagram
  'Orbitofrontal': {
    // Lower frontal — ventral surface, below prefrontal
    start: [[13.2,137.6],[18.0,154.1],[29.0,165.3]],
    end:   [[39.8,170.9],[29.0,165.3],[18.0,154.1]],
  },
  "Broca's Area": {
    // Inferior frontal, along lower Sylvian fissure
    start: [[39.8,170.9],[58.5,171.2],[76.7,175.0]],
    end:   [[88.0,187.4],[76.7,175.0],[58.5,171.2]],
  },
  'Somatosensory': {
    // Postcentral strip — just behind Motor Cortex
    start: [[186.2,40.1],[171.0,35.6],[152.8,34.2]],
    end:   [[152.8,34.2],[148.0,40.0],[145.0,48.0]],
  },
  "Wernicke's Area": {
    // Posterior temporal-parietal junction
    start: [[121.0,148.0],[135.0,155.0],[149.3,160.0]],
    end:   [[163.5,162.0],[149.3,155.0],[135.0,148.0]],
  },
  'Visual Cortex': {
    // Below and behind Occipital
    start: [[248.2,160.5],[245.0,148.0],[240.0,138.0]],
    end:   [[235.0,128.0],[230.0,140.0],[228.0,155.0]],
  },
  'Thalamus': {
    // Deep internal — small elliptical relay hub
    start: [[125.0,112.0],[132.0,118.0],[140.0,120.0]],
    end:   [[148.0,122.0],[155.0,118.0],[155.0,112.0]],
  },
};

// Interpolate a point along an edge curve at parameter t (0-1)
function _interpEdge(edge, t) {
  const n = edge.length - 1;
  const idx = t * n;
  const i = Math.min(Math.floor(idx), n - 1);
  const frac = idx - i;
  return [
    edge[i][0] + (edge[i + 1][0] - edge[i][0]) * frac,
    edge[i][1] + (edge[i + 1][1] - edge[i][1]) * frac,
  ];
}

// Inset a point toward a reference point (brain interior) by distance px
function _insetPoint(x, y, refX, refY, dist) {
  const dx = refX - x;
  const dy = refY - y;
  const len = Math.sqrt(dx * dx + dy * dy) || 1;
  return [x + (dx / len) * dist, y + (dy / len) * dist];
}

// Generate neurons by interpolating along region edge curves.
// Each neuron starts on the region start edge and aims toward its causal target region.
// The path between start and end is a deterministic lightning bolt.
function _generateNeurons(tier, count) {
  const neurons = [];
  const tierRegions = BRAIN_REGIONS.filter(r => (r.tiers || [r.tier]).includes(tier));
  if (tierRegions.length === 0) return neurons;
  const perRegion = Math.ceil(count / tierRegions.length);
  let seed = tier === 'nano' ? 42 : tier === 'core' ? 137 : 271;
  function rand() { seed = (seed * 16807 + 0) % 2147483647; return (seed - 1) / 2147483646; }

  for (const region of tierRegions) {
    const edges = REGION_EDGES[region.name];
    if (!edges) continue;

    // Determine causal target region center
    const targetName = CAUSAL_DIRECTIONS[region.name] || null;
    const target = targetName ? _regionCenterMap[targetName] : null;

    for (let i = 0; i < perRegion; i++) {
      // Distribute evenly along the edge curves, with tiny jitter
      const t = perRegion > 1 ? i / (perRegion - 1) : 0.5;
      const jitter = (rand() - 0.5) * 0.02; // ±1% jitter along curve
      const tClamped = Math.max(0, Math.min(1, t + jitter));

      const [x1, y1] = _interpEdge(edges.start, tClamped);
      const [sx2, sy2] = _interpEdge(edges.end, tClamped); // synapse position (on edge)

      // Inset the neuron endpoint 4px toward the brain center (interior)
      const SYNAPSE_MARGIN = 4;

      let x2, y2;
      if (target) {
        // Aim endpoint toward the causal target region center
        // Use original end-edge point, but shift it toward target cx,cy
        const [ex, ey] = _insetPoint(sx2, sy2, region.cx, region.cy, SYNAPSE_MARGIN);
        // Blend: 60% original endpoint + 40% toward target center
        x2 = ex * 0.6 + target.cx * 0.4;
        y2 = ey * 0.6 + target.cy * 0.4;
      } else {
        // No causal target — aim generally upward (lower y = anatomically higher)
        const [ex, ey] = _insetPoint(sx2, sy2, region.cx, region.cy, SYNAPSE_MARGIN);
        x2 = ex;
        y2 = ey - 8; // nudge upward
      }

      const dx = x2 - x1;
      const dy = y2 - y1;
      const fiberLen = Math.sqrt(dx * dx + dy * dy);
      const r = (v) => Math.round(v * 10) / 10;

      // Lightning bolt parameters scale with fiber length
      const segments = Math.max(5, Math.min(8, Math.round(fiberLen / 8)));
      const boltJitter = Math.max(2, fiberLen * 0.08);
      const boltSeed = seed + i * 7 + 31; // unique per neuron
      const boltPath = _lightningPath(x1, y1, x2, y2, segments, boltJitter, boltSeed);

      // Direction angle for arrowhead (from penultimate to last point)
      const angle = Math.atan2(y2 - y1, x2 - x1);

      neurons.push({
        x: r((x1 + x2) / 2), y: r((y1 + y2) / 2),
        x1: r(x1), y1: r(y1), x2: r(x2), y2: r(y2),
        ox1: r(x1), oy1: r(y1), ox2: r(x2), oy2: r(y2),
        // Synapse anchor — on the SVG edge, just outside the neuron endpoint
        synX: r(sx2), synY: r(sy2),
        fiberLen: r(fiberLen),
        boltPath: boltPath,
        boltSegments: segments,
        boltJitter: boltJitter,
        boltSeed: boltSeed,
        angle: angle,
        region: region.name,
        targetRegion: targetName || null,
        tier: tier,
        layerRange: (region.layerRanges && region.layerRanges[tier]) || region.layerRange,
        id: null,
      });
    }
  }
  return neurons;
}

// Neuron counts — match observed unique neurons per tier
// Fewer neurons for long sweeping arcs with clear spacing
const TIER_NEURON_COUNTS = { core: 40, prime: 50 };

// Brightness multiplier by consciousness state
// GPU (Conscious) = full brightness, CPU (Subconscious) = noticeably dimmer
const CONSCIOUSNESS_BRIGHTNESS = {
  conscious: 1.0,
  subconscious: 0.35,
  unconscious: 0.08,
};

// Normalize activation strength across tiers so they look equal
const TIER_STRENGTH_SCALE = {
  core: 1.0,   // Core (Operator) is baseline
  prime: 1.2,  // Prime (Sovereign) fires less often — boost slightly
};

// Generate SVG path data for a quadratic bezier curve
function _fiberPath(x1, y1, cpx, cpy, x2, y2) {
  return `M ${x1},${y1} Q ${cpx},${cpy} ${x2},${y2}`;
}

// Generate SVG path for an arcing connection between two points
function _arcPath(x1, y1, x2, y2, curvature) {
  const mx = (x1 + x2) / 2;
  const my = (y1 + y2) / 2;
  const dx = x2 - x1;
  const dy = y2 - y1;
  // Control point perpendicular to the line between points
  const cpx = mx - dy * curvature;
  const cpy = my + dx * curvature;
  return `M ${x1},${y1} Q ${cpx},${cpy} ${x2},${y2}`;
}

// Generate a jagged lightning-bolt SVG path between two points.
// segments: number of line pieces (5-8 typical)
// jitter: max perpendicular offset in pixels
// seed: deterministic randomness so each neuron keeps its shape
function _lightningPath(x1, y1, x2, y2, segments, jitter, seed) {
  let s = seed;
  function rand() { s = (s * 16807 + 0) % 2147483647; return (s - 1) / 2147483646; }

  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.sqrt(dx * dx + dy * dy) || 1;
  // Unit perpendicular vector
  const perpX = -dy / len;
  const perpY = dx / len;

  const r = (v) => Math.round(v * 10) / 10;
  let path = `M ${r(x1)},${r(y1)}`;
  for (let i = 1; i < segments; i++) {
    const t = i / segments;
    // Point along the main line
    const bx = x1 + dx * t;
    const by = y1 + dy * t;
    // Offset perpendicular by random jitter
    const offset = (rand() - 0.5) * 2 * jitter;
    path += ` L ${r(bx + perpX * offset)},${r(by + perpY * offset)}`;
  }
  path += ` L ${r(x2)},${r(y2)}`;
  return path;
}

// Causal connectivity directions — which region drives which
const CAUSAL_DIRECTIONS = {
  // Core (reflex): Brain Stem → Thalamus → Cerebellum
  'Brain Stem': 'Thalamus',
  'Thalamus': 'Cerebellum',
  // Core (operator): Somatosensory → Parietal → Wernicke's Area
  'Somatosensory': 'Parietal',
  'Parietal': "Wernicke's Area",
  // Prime: Motor Cortex → Broca's Area → Orbitofrontal → Prefrontal
  'Motor Cortex': "Broca's Area",
  "Broca's Area": 'Orbitofrontal',
  'Orbitofrontal': 'Prefrontal',
  // Cross-region defaults
  'Temporal': 'Occipital',
  'Occipital': 'Visual Cortex',
  'Cerebellum': 'Brain Stem',  // loop back
  'Visual Cortex': 'Occipital',
};

// Lookup table: region name → {cx, cy} for causal target aiming
const _regionCenterMap = {};
for (const reg of BRAIN_REGIONS) {
  _regionCenterMap[reg.name] = { cx: reg.cx, cy: reg.cy };
}

function mindMapPanel() {
  return {
    live: true,
    hoveredFeature: null,
    hoveredRegion: null,    // {name, tier, function, domains[], features[]} on region hover
    activeConcepts: [],     // [{label, color, strength}] — for dynamic legend
    tierConsciousness: { core: 'unconscious', prime: 'unconscious' },
    _es: null,
    _svg: null,
    _neurons: [],           // all neurons, all tiers, single array
    _neuronsByTier: {},     // tier -> [neuron refs] for fast lookup
    _activeNeurons: new Map(), // neuronId -> {label, strength, ...}
    _featureLabels: { core: {}, prime: {} },  // per-tier {idx: label} (separate SAEs)
    _colorScale: null,
    _reconnectTimer: null,
    _synapses: [],           // [{id, x, y, strength, pairKey, neuronA, neuronB, lastActive, tier}]
    _maxSynapses: 40,       // cap

    async init() {
      this._colorScale = d3.scaleLinear()
        .domain([0, 5, 15])
        .range(['#4fc3f7', '#ffa726', '#e94560'])
        .clamp(true);

      // Load the data-derived brain-region atlas (domains = cognitive signals,
      // per-region discriminative features, corrected 42/36-layer ranges) BEFORE
      // generating neurons, so region geometry + layer mapping come from the
      // committed SAE atlas (hybrid map, GAIA_Project-7jz), not the hardcoded
      // fallback. Silently keeps the fallback if the fetch fails.
      await this._loadRegionAtlas();

      // Generate neurons for all tiers into a single array with global IDs
      const allNeurons = [];
      this._neuronsByTier = {};
      for (const tier of ['core', 'prime']) {
        const tierNeurons = _generateNeurons(tier, TIER_NEURON_COUNTS[tier]);
        this._neuronsByTier[tier] = [];
        for (const n of tierNeurons) {
          n.id = allNeurons.length;
          allNeurons.push(n);
          this._neuronsByTier[tier].push(n);
        }
      }
      this._neurons = allNeurons;

      this._loadAtlas();
      this._pollConsciousness();
      this.$nextTick(() => {
        this._initBrain();
        if (this.live) this._connect();
      });
    },

    async _pollConsciousness() {
      // Poll consciousness matrix from orchestrator every 5s
      const poll = async () => {
        try {
          const resp = await fetch('/api/system/consciousness');
          if (resp.ok) {
            const matrix = await resp.json();
            for (const t of ['core', 'prime']) {
              if (matrix[t] && matrix[t].actual) {
                this.tierConsciousness[t] = matrix[t].actual;
              }
            }
          }
        } catch {
          // Fallback: infer from recent activations
          for (const t of ['core', 'prime']) {
            let hasRecent = false;
            for (const [, info] of this._activeNeurons) {
              if (info.tier === t && (Date.now() - info.timestamp) < 15000) {
                hasRecent = true;
                break;
              }
            }
            if (hasRecent && this.tierConsciousness[t] === 'unconscious') {
              this.tierConsciousness[t] = 'conscious'; // assume GPU if active
            }
          }
        }
        setTimeout(poll, 5000);
      };
      poll();
    },

    destroy() {
      if (this._es) { _unregisterSSE(this._es); this._es.close(); this._es = null; }
      if (this._reconnectTimer) clearTimeout(this._reconnectTimer);
    },

    _initBrain() {
      const container = document.getElementById('mindmap-unified');
      if (!container) return;

      const svg = d3.select(container).append('svg')
        .attr('width', '100%')
        .attr('height', '100%')
        .attr('viewBox', '0 0 280 225')
        .attr('preserveAspectRatio', 'xMidYMid meet');

      // Zoom + pan
      const zoomG = svg.append('g').attr('class', 'zoom-group');
      svg.call(d3.zoom()
        .scaleExtent([0.5, 6])
        .on('zoom', (event) => zoomG.attr('transform', event.transform))
      ).on('dblclick.zoom', () => {
        svg.transition().duration(300).call(
          d3.zoom().scaleExtent([0.5, 6]).transform, d3.zoomIdentity);
      });

      // Glow filters — one per tier for color-coded glow
      const defs = svg.append('defs');
      for (const tier of ['core', 'prime']) {
        const filter = defs.append('filter').attr('id', 'neuron-glow-' + tier)
          .attr('x', '-100%').attr('y', '-100%').attr('width', '300%').attr('height', '300%');
        filter.append('feGaussianBlur').attr('stdDeviation', 4).attr('result', 'glow');
        filter.append('feMerge').selectAll('feMergeNode')
          .data(['glow', 'SourceGraphic']).enter()
          .append('feMergeNode').attr('in', d => d);
      }

      // Arrowhead markers — one per tier color (idle) + generic active
      for (const tier of ['core', 'prime']) {
        defs.append('marker')
          .attr('id', 'arrow-' + tier)
          .attr('viewBox', '0 0 6 6')
          .attr('refX', 5).attr('refY', 3)
          .attr('markerWidth', 4).attr('markerHeight', 4)
          .attr('orient', 'auto')
          .append('path')
          .attr('d', 'M 0 0 L 6 3 L 0 6 Z')
          .attr('fill', TIER_IDLE_COLORS[tier]);
      }

      // Brain anatomy — load real anatomical SVG as background image
      // The SVG (1024x732) is scaled to fit our viewBox (280x400)
      // We apply CSS filters to make it a dim wireframe-style backdrop
      zoomG.append('image')
        .attr('class', 'brain-image')
        .attr('href', BRAIN_SVG_URL)
        .attr('x', 0).attr('y', 20)
        .attr('width', 280)
        .attr('height', 280 * (BRAIN_SVG_VIEWBOX.h / BRAIN_SVG_VIEWBOX.w))
        .attr('preserveAspectRatio', 'xMidYMid meet')
        .attr('opacity', 0.25);

      // Region hover layer (7jz): faint hit-areas surfacing each region's
      // data-assigned cognitive signals + discriminative features at rest.
      // Drawn BELOW pathways/synapses/neurons so live-neuron hover still wins
      // on top; the region catches hovers over its empty background.
      const cmp = this;
      zoomG.append('g').attr('class', 'region-layer')
        .selectAll('ellipse.region-hit')
        .data(BRAIN_REGIONS.filter(r => r.cx != null && (r.domains || []).length))
        .enter()
        .append('ellipse')
        .attr('class', 'region-hit')
        .attr('cx', d => d.cx).attr('cy', d => d.cy)
        .attr('rx', d => d.rx).attr('ry', d => d.ry)
        .attr('fill', d => TIER_IDLE_COLORS[d.tier] || '#90caf9')
        .attr('fill-opacity', 0.05)
        .attr('stroke', d => TIER_IDLE_COLORS[d.tier] || '#90caf9')
        .attr('stroke-opacity', 0.22)
        .attr('stroke-width', 0.4)
        .style('cursor', 'pointer')
        .on('mouseover', function (evt, d) {
          d3.select(this).attr('fill-opacity', 0.14).attr('stroke-opacity', 0.55);
          cmp.hoveredRegion = {
            name: d.name,
            tier: (d.tier || '').toUpperCase(),
            function: d.function || '',
            domains: d.domains || [],
            features: (d.features || []).slice(0, 5),
          };
        })
        .on('mouseout', function () {
          d3.select(this).attr('fill-opacity', 0.05).attr('stroke-opacity', 0.22);
          cmp.hoveredRegion = null;
        });

      // Pathway layer (below neurons)
      zoomG.append('g').attr('class', 'pathways');

      // Synapse layer
      zoomG.append('g').attr('class', 'synapses');

      // Neuron layer — each neuron is a BUNDLE: start dot + end dot + arc (on activation)
      const neuronGroup = zoomG.append('g').attr('class', 'neuron-group');
      const self = this;

      // Create a group per neuron containing soma dot, lightning bolt path, and arrowhead
      const neuronGs = neuronGroup.selectAll('g.neuron-bundle')
        .data(this._neurons, d => d.id)
        .enter()
        .append('g')
        .attr('class', d => 'neuron-bundle tier-' + d.tier);

      // Start dot — neuron soma, clearly visible when idle
      neuronGs.append('circle')
        .attr('class', 'neuron-start')
        .attr('cx', d => d.x1).attr('cy', d => d.y1)
        .attr('r', 1.8)
        .attr('fill', d => TIER_IDLE_COLORS[d.tier])
        .attr('opacity', 0.2);

      // Lightning bolt path — very faint when idle, bright on activation
      neuronGs.append('path')
        .attr('class', 'neuron-arc')
        .attr('d', d => d.boltPath)
        .attr('fill', 'none')
        .attr('stroke', d => TIER_IDLE_COLORS[d.tier])
        .attr('stroke-width', 0.3)
        .attr('stroke-linejoin', 'bevel')
        .attr('stroke-linecap', 'butt')
        .attr('opacity', 0.04);  // faint idle — barely visible neural network structure

      // End arrowhead — small triangle pointing in direction of travel
      neuronGs.append('polygon')
        .attr('class', 'neuron-end-arrow')
        .attr('points', d => {
          const size = 2.5;
          const a = d.angle;
          // Triangle pointing in direction of travel
          const tipX = d.x2;
          const tipY = d.y2;
          const baseL_X = tipX - Math.cos(a - 0.5) * size;
          const baseL_Y = tipY - Math.sin(a - 0.5) * size;
          const baseR_X = tipX - Math.cos(a + 0.5) * size;
          const baseR_Y = tipY - Math.sin(a + 0.5) * size;
          const r = (v) => Math.round(v * 10) / 10;
          return `${r(tipX)},${r(tipY)} ${r(baseL_X)},${r(baseL_Y)} ${r(baseR_X)},${r(baseR_Y)}`;
        })
        .attr('fill', d => TIER_IDLE_COLORS[d.tier])
        .attr('opacity', 0);  // invisible when idle

      // Synapse anchor dot — on the brain edge, just outside the end point
      // Dim by default, glows when connected neurons are active
      neuronGs.append('circle')
        .attr('class', 'synapse-anchor')
        .attr('cx', d => d.synX || d.x2)
        .attr('cy', d => d.synY || d.y2)
        .attr('r', 0.8)
        .attr('fill', '#ffffff')
        .attr('opacity', 0.06);

      // Connection line from end point to synapse anchor — hidden until active
      neuronGs.append('line')
        .attr('class', 'synapse-link')
        .attr('x1', d => d.x2).attr('y1', d => d.y2)
        .attr('x2', d => d.synX || d.x2).attr('y2', d => d.synY || d.y2)
        .attr('stroke', '#ffffff')
        .attr('stroke-width', 0.3)
        .attr('opacity', 0);

      // Mouseover on the neuron group (dots + arc)
      neuronGs.on('mouseover', function(evt, d) {
          const active = self._activeNeurons.get(d.id);
          self.hoveredFeature = active ? {
            label: active.label,
            strength: active.strength,
            tier: d.tier.toUpperCase(),
            region: d.region,
            idx: d.id,
          } : {
            label: 'neuron_' + d.id,
            strength: 0,
            tier: d.tier.toUpperCase(),
            region: d.region,
            idx: d.id,
          };
        })
        .on('mouseout', function() {
          self.hoveredFeature = null;
        });

      // No text labels on the brain — color legend key is in the HTML above

      // Idle label (shown until first activity)
      zoomG.append('text')
        .attr('class', 'idle-label')
        .attr('x', 140).attr('y', 115)
        .attr('text-anchor', 'middle')
        .attr('fill', 'var(--text-dim)')
        .attr('font-size', '10px')
        .attr('opacity', 0.5)
        .text('waiting for activity...');

      this._svg = svg;
    },

    _connect() {
      if (this._es) { _unregisterSSE(this._es); this._es.close(); this._es = null; }
      // Show ALL neural activity — don't filter by session
      this._es = _registerSSE(new EventSource('/api/activations/stream'),
        () => { if (this.live) this._connect(); });

      this._es.onmessage = (evt) => {
        try {
          const data = JSON.parse(evt.data);
          if (data.tier) {
            this._updateTier(data.tier, data);
          }
        } catch { /* skip malformed */ }
      };

      this._es.onerror = () => {
        if (this._es) { _unregisterSSE(this._es); this._es.close(); }
        this._es = null;
        if (this.live) {
          this._reconnectTimer = setTimeout(() => this._connect(), 3000);
        }
      };

      // Synthetic Prime pulse: when chat detects Prime escalation,
      // generate fake activation events to light up the frontal lobe
      const synthCheck = () => {
        if (!this.live) { this._synthRunning = false; return; }
        if (window._synthPrimePulse && window._synthPrimeTimer &&
            (Date.now() - window._synthPrimeTimer) < 30000) {
          // Generate synthetic Prime activation
          const primeNeurons = this._neuronsByTier['prime'] || [];
          if (primeNeurons.length > 0) {
            // Pick a random subset of Prime neurons to light up
            const numToLight = Math.min(8, primeNeurons.length);
            const features = [];
            for (let i = 0; i < numToLight; i++) {
              const idx = Math.floor(Math.random() * primeNeurons.length);
              features.push({
                idx: primeNeurons[idx].id,
                strength: 8 + Math.random() * 6,
                label: 'thinking',
                layer: 24,
              });
            }
            this._updateTier('prime', { tier: 'prime', features });
          }
        } else if (window._synthPrimePulse) {
          // Prime stopped generating — clear the pulse
          window._synthPrimePulse = false;
        }
        setTimeout(synthCheck, 500); // pulse every 500ms while Prime is active
      };
      // One loop, however many times the stream reconnects: each reconnect
      // used to start another, and a locked screen retrying every 3 s stacked
      // hundreds of them (2026-12-01).
      if (!this._synthRunning) {
        this._synthRunning = true;
        synthCheck();
      }
    },

    _mapFeatureToNeuron(feature, tier) {
      const neurons = this._neuronsByTier[tier];
      if (!neurons || neurons.length === 0) return null;
      const layer = feature.layer != null ? feature.layer : 0;

      // Find neurons in the matching brain region for this layer
      const candidates = neurons.filter(n =>
        layer >= n.layerRange[0] && layer <= n.layerRange[1]
      );

      if (candidates.length === 0) {
        return neurons[feature.idx % neurons.length];
      }

      return candidates[feature.idx % candidates.length];
    },

    _updateTier(tier, data) {
      if (!data.features || !Array.isArray(data.features)) return;

      const svg = this._svg;
      if (!svg) return;

      // Hide idle label on first activity
      svg.select('.idle-label').attr('opacity', 0);

      const colorScale = this._colorScale;
      const neurons = this._neuronsByTier[tier];
      if (!neurons || neurons.length === 0) return;
      const activeMap = this._activeNeurons;
      const idleColor = TIER_IDLE_COLORS[tier] || TIER_IDLE_COLORS['core'];

      // Track which neurons are active this frame
      const frameActiveIds = new Set();
      const frameActiveRegions = new Map();
      const frameFeaturesByIdx = new Map();

      for (const feat of data.features) {
        const label = feat.label || (this._featureLabels[tier] && this._featureLabels[tier][feat.idx]) || ('feature_' + feat.idx);
        const neuron = this._mapFeatureToNeuron(feat, tier);
        if (!neuron) continue;

        frameActiveIds.add(neuron.id);
        activeMap.set(neuron.id, {
          label: label,
          strength: feat.strength,
          layer: feat.layer,
          featureIdx: feat.idx,
          tier: tier,
          timestamp: Date.now(),
        });

        const regionList = frameActiveRegions.get(neuron.region) || [];
        regionList.push(neuron.id);
        frameActiveRegions.set(neuron.region, regionList);

        const idxList = frameFeaturesByIdx.get(feat.idx) || [];
        idxList.push({ neuronId: neuron.id, layer: feat.layer, strength: feat.strength });
        frameFeaturesByIdx.set(feat.idx, idxList);
      }

      // Temporal co-occurrence tracker
      if (!this._cooccurrence) this._cooccurrence = new Map();
      const coMap = this._cooccurrence;
      const activeIds = Array.from(frameActiveIds);
      for (let i = 0; i < activeIds.length; i++) {
        for (let j = i + 1; j < activeIds.length; j++) {
          const key = Math.min(activeIds[i], activeIds[j]) + '-' + Math.max(activeIds[i], activeIds[j]);
          coMap.set(key, (coMap.get(key) || 0) + 1);
        }
      }
      if (coMap.size > 500) {
        for (const [k, v] of coMap) {
          if (v <= 1) coMap.delete(k);
          else coMap.set(k, Math.floor(v * 0.8));
        }
      }

      // Update neuron bundle visuals for this tier (dots + arc)
      const bundleSel = svg.select('g.neuron-group').selectAll('g.tier-' + tier);
      const self = this;

      bundleSel.each(function(d) {
        const g = d3.select(this);
        const startDot = g.select('.neuron-start');
        const arrow = g.select('.neuron-end-arrow');
        const arc = g.select('.neuron-arc');
        const active = activeMap.get(d.id);

        const synAnchor = g.select('.synapse-anchor');
        const synLink = g.select('.synapse-link');

        if (frameActiveIds.has(d.id) && active) {
          // Normalize strength across tiers so they look equally bright
          const rawStr = active.strength;
          const str = rawStr * (TIER_STRENGTH_SCALE[tier] || 1.0);
          const width = Math.min(2.5, 1.0 + str * 0.08);
          const conceptColor = _getConceptColor(active.label);
          const activeColor = conceptColor || colorScale(str);
          // Brightness scales by consciousness state
          const cState = self.tierConsciousness[tier] || 'unconscious';
          const brightness = CONSCIOUSNESS_BRIGHTNESS[cState] || 0.1;
          const glowFilter = str > 10 && brightness > 0.5 ? `url(#neuron-glow-${tier})` : null;

          // Light up soma dot
          startDot.transition().duration(200)
            .attr('r', 3).attr('fill', activeColor).attr('opacity', 0.95 * brightness)
            .attr('filter', glowFilter);

          // Light up arrowhead — pulse when signal arrives (delayed)
          arrow.transition().duration(200).delay(350)
            .attr('fill', activeColor).attr('opacity', 0.9 * brightness)
            .attr('filter', glowFilter);

          // Light up synapse anchor + connection line
          synAnchor.transition().duration(200)
            .attr('r', 1.5).attr('fill', '#ffffff').attr('opacity', 0.7 * brightness);
          synLink.transition().duration(200)
            .attr('stroke', activeColor).attr('opacity', 0.5);

          // Lightning bolt path — traveling pulse via stroke-dasharray animation
          // Calculate approximate path length for dash animation
          const pathLen = d.fiberLen * 1.2; // lightning is ~20% longer than straight line
          arc
            .attr('d', d.boltPath)
            .attr('stroke', activeColor)
            .attr('stroke-width', width)
            .attr('filter', glowFilter)
            .attr('stroke-dasharray', pathLen)
            .attr('stroke-dashoffset', pathLen)
            .attr('opacity', 0.8 * brightness)
            .transition().duration(400).ease(d3.easeLinear)
            .attr('stroke-dashoffset', 0);

        } else if (active && (Date.now() - active.timestamp) < 3000) {
          // Longer decay (3s) so activations stay visible
          const elapsed = Date.now() - active.timestamp;
          const decay = 1 - (elapsed / 3000);
          const str = active.strength * decay;
          const decayColor = _getConceptColor(active.label) || colorScale(str);

          // Fade soma dot back
          startDot.transition().duration(500)
            .attr('r', 1.8 + 1.2 * decay).attr('fill', decayColor).attr('opacity', 0.2 + 0.6 * decay)
            .attr('filter', null);
          // Fade arrowhead
          arrow.transition().duration(500)
            .attr('fill', decayColor).attr('opacity', 0.6 * decay)
            .attr('filter', null);
          synAnchor.transition().duration(500)
            .attr('r', 0.8).attr('opacity', 0.06 + 0.4 * decay);
          synLink.transition().duration(500)
            .attr('opacity', 0.3 * decay);

          // Fade lightning bolt away
          arc.transition().duration(600)
            .attr('stroke-dasharray', 'none')
            .attr('stroke-dashoffset', 0)
            .attr('opacity', 0.5 * decay)
            .attr('filter', null);

          if (decay <= 0.05) activeMap.delete(d.id);

        } else {
          // Idle — soma faint, lightning barely visible, arrowhead invisible
          if (activeMap.has(d.id)) activeMap.delete(d.id);
          startDot.transition().duration(600)
            .attr('r', 1.8).attr('fill', idleColor).attr('opacity', 0.2)
            .attr('filter', null);
          arrow.transition().duration(600)
            .attr('fill', idleColor).attr('opacity', 0)
            .attr('filter', null);
          arc.transition().duration(800)
            .attr('d', d.boltPath)
            .attr('stroke', idleColor)
            .attr('stroke-width', 0.3)
            .attr('stroke-dasharray', 'none')
            .attr('stroke-dashoffset', 0)
            .attr('opacity', 0.04)
            .attr('filter', null);
          synAnchor.transition().duration(600)
            .attr('r', 0.8).attr('opacity', 0.06);
          synLink.transition().duration(400)
            .attr('opacity', 0);
        }
      });

      // Draw pathways (cross-tier pathways now visible in the unified brain)
      this._drawPathways(tier, frameActiveRegions, frameFeaturesByIdx, neurons);

      // Update and render synapses from co-occurrence data
      this._updateSynapses();
      this._renderSynapses();

      // Update active concepts legend — show currently-firing named features
      const conceptMap = new Map();
      for (const [nid, info] of activeMap) {
        if (info.label && !info.label.startsWith('neuron_') && !info.label.startsWith('feature_')) {
          const color = _getConceptColor(info.label);
          if (color) {
            const existing = conceptMap.get(info.label);
            if (!existing || info.strength > existing.strength) {
              conceptMap.set(info.label, { label: info.label, color, strength: info.strength });
            }
          }
        }
      }
      this.activeConcepts = Array.from(conceptMap.values())
        .sort((a, b) => b.strength - a.strength)
        .slice(0, 12);
    },

    _updateSynapses() {
      const coMap = this._cooccurrence;
      if (!coMap) return;
      const neurons = this._neurons;
      const synapses = this._synapses;

      // Create synapses for strong co-occurrences
      for (const [key, count] of coMap) {
        if (count < 3) continue; // need at least 3 co-firings
        const parts = key.split('-');
        const idA = parseInt(parts[0], 10);
        const idB = parseInt(parts[1], 10);
        const nA = neurons[idA];
        const nB = neurons[idB];
        if (!nA || !nB) continue;

        let existing = synapses.find(s => s.pairKey === key);
        if (existing) {
          existing.strength = Math.min(1, count / 15);
          existing.lastActive = Date.now();
          // Update position as midpoint of current neuron anchors
          existing.x = (nA.x + nB.x) / 2;
          existing.y = (nA.y + nB.y) / 2;
        } else if (synapses.length < this._maxSynapses) {
          synapses.push({
            id: 'syn-' + key,
            // Position synapse at the midpoint of the synapse anchors (on the edge)
            // This places synapses on the brain outline between connected neurons
            x: ((nA.synX || nA.x2) + (nB.synX || nB.x2)) / 2,
            y: ((nA.synY || nA.y2) + (nB.synY || nB.y2)) / 2,
            strength: Math.min(1, count / 15),
            pairKey: key,
            neuronA: idA,
            neuronB: idB,
            lastActive: Date.now(),
            tier: nA.tier,
            coCount: count,
          });
        }
      }

      // Remove weak/old synapses
      this._synapses = synapses.filter(s =>
        (Date.now() - s.lastActive) < 10000 && coMap.get(s.pairKey) > 1
      );

      // Keep strongest if over cap
      if (this._synapses.length > this._maxSynapses) {
        this._synapses.sort((a, b) => b.strength - a.strength);
        this._synapses = this._synapses.slice(0, this._maxSynapses);
      }
    },

    _renderSynapses() {
      const svg = this._svg;
      if (!svg) return;
      const self = this;

      const synSel = svg.select('g.synapses').selectAll('circle.synapse')
        .data(this._synapses, d => d.id);

      synSel.exit()
        .transition().duration(500)
        .attr('r', 0)
        .attr('opacity', 0)
        .remove();

      synSel.enter().append('circle')
        .attr('class', 'synapse')
        .attr('cx', d => d.x)
        .attr('cy', d => d.y)
        .attr('r', 0)
        .attr('fill', '#ffffff')
        .attr('opacity', 0)
        .on('mouseover', function(evt, d) {
          const nA = self._neurons[d.neuronA];
          const nB = self._neurons[d.neuronB];
          const activeA = self._activeNeurons.get(d.neuronA);
          const activeB = self._activeNeurons.get(d.neuronB);
          const labelA = activeA ? activeA.label : ('neuron_' + d.neuronA);
          const labelB = activeB ? activeB.label : ('neuron_' + d.neuronB);
          self.hoveredFeature = {
            type: 'synapse',
            label: 'Synapse',
            tier: d.tier.toUpperCase(),
            region: 'Functional connectivity',
            strength: d.strength,
            idx: d.pairKey,
            neuronLabels: labelA + ' \u2194 ' + labelB,
            coCount: d.coCount || 0,
          };
        })
        .on('mouseout', function() {
          self.hoveredFeature = null;
        })
        .transition().duration(300)
        .attr('r', d => 2 + d.strength * 3)
        .attr('opacity', d => 0.3 + d.strength * 0.5);

      // Update existing synapses
      synSel
        .attr('cx', d => d.x)
        .attr('cy', d => d.y)
        .transition().duration(200)
        .attr('r', d => 2 + d.strength * 3)
        .attr('opacity', d => 0.3 + d.strength * 0.5);
    },

    _drawPathways(tier, frameActiveRegions, frameFeaturesByIdx, neurons) {
      const svg = this._svg;
      const colorScale = this._colorScale;
      const activeMap = this._activeNeurons;
      const coMap = this._cooccurrence || new Map();
      const pathways = [];

      // ── Type 1: Cross-layer depth pathways (solid) ──
      for (const [featIdx, entries] of frameFeaturesByIdx) {
        if (entries.length < 2) continue;
        entries.sort((a, b) => a.layer - b.layer);
        for (let i = 0; i < entries.length - 1; i++) {
          const nA = this._neurons.find(n => n.id === entries[i].neuronId);
          const nB = this._neurons.find(n => n.id === entries[i + 1].neuronId);
          if (nA && nB && nA.id !== nB.id) {
            pathways.push({
              x1: nA.x, y1: nA.y, x2: nB.x, y2: nB.y,
              strength: (entries[i].strength + entries[i + 1].strength) / 2,
              key: 'depth-' + tier + '-' + featIdx + '-' + entries[i].layer + '-' + entries[i + 1].layer,
              type: 'depth',
            });
          }
        }
      }

      // ── Type 2: Same-token co-activation (dotted) ──
      const regionNames = Array.from(frameActiveRegions.keys());
      for (let i = 0; i < regionNames.length; i++) {
        for (let j = i + 1; j < regionNames.length; j++) {
          const idsA = frameActiveRegions.get(regionNames[i]);
          const idsB = frameActiveRegions.get(regionNames[j]);
          let bestA = null, bestStrA = 0;
          for (const id of idsA) {
            const a = activeMap.get(id);
            if (a && a.strength > bestStrA) { bestStrA = a.strength; bestA = id; }
          }
          let bestB = null, bestStrB = 0;
          for (const id of idsB) {
            const a = activeMap.get(id);
            if (a && a.strength > bestStrB) { bestStrB = a.strength; bestB = id; }
          }
          if (bestA != null && bestB != null) {
            const nA = this._neurons.find(n => n.id === bestA);
            const nB = this._neurons.find(n => n.id === bestB);
            if (nA && nB) {
              const coKey = Math.min(bestA, bestB) + '-' + Math.max(bestA, bestB);
              const coCount = coMap.get(coKey) || 0;
              const temporalBoost = Math.min(1.0, coCount / 10);
              pathways.push({
                x1: nA.x, y1: nA.y, x2: nB.x, y2: nB.y,
                strength: (bestStrA + bestStrB) / 2,
                key: 'coactive-' + tier + '-' + regionNames[i] + '-' + regionNames[j],
                type: 'coactive',
                temporalBoost: temporalBoost,
              });
            }
          }
        }
      }

      // ── D3 update — scoped to this tier's pathways (curved arcs) ──
      const allPathSel = svg.select('g.pathways').selectAll('path.pathway-' + tier)
        .data(pathways, d => d.key);

      allPathSel.exit()
        .transition().duration(500)
        .attr('opacity', 0)
        .remove();

      // Curvature: depth paths arc upward, coactive paths arc slightly
      const enter = allPathSel.enter().append('path')
        .attr('class', d => 'pathway pathway-' + tier + ' ' + d.type)
        .attr('d', d => _arcPath(d.x1, d.y1, d.x2, d.y2, d.type === 'depth' ? 0.3 : 0.15))
        .attr('fill', 'none')
        .attr('stroke-linecap', 'round')
        .attr('stroke-dasharray', d => d.type === 'coactive' ? '4,4' : 'none');

      enter.filter(d => d.type === 'depth')
        .attr('stroke', '#ffffff')
        .attr('stroke-width', 2.5)
        .attr('opacity', 0.8)
        .transition().duration(400)
        .attr('stroke', d => colorScale(d.strength))
        .attr('stroke-width', 1.5)
        .attr('opacity', 0.5);

      enter.filter(d => d.type === 'coactive')
        .attr('stroke', '#8899aa')
        .attr('stroke-width', 0.8)
        .attr('opacity', 0)
        .transition().duration(300)
        .attr('opacity', d => 0.15 + (d.temporalBoost || 0) * 0.4);

      allPathSel
        .attr('d', d => _arcPath(d.x1, d.y1, d.x2, d.y2, d.type === 'depth' ? 0.3 : 0.15))
        .attr('stroke', d => d.type === 'depth' ? colorScale(d.strength) : '#8899aa')
        .attr('stroke-width', d => d.type === 'depth' ? 1.5 : 0.8)
        .attr('opacity', d => {
          if (d.type === 'depth') return 0.6;
          return 0.2 + (d.temporalBoost || 0) * 0.4;
        });
    },

    async _loadAtlas() {
      // Core and Prime are separately trained SAEs — feature indices are NOT
      // comparable across tiers, so labels are fetched + stored PER TIER and
      // looked up by (tier, idx) in _updateTier. Endpoint returns
      // { tier, layers: { "<L>": { features: { "<idx>": label } } } } sourced
      // from /shared/atlas/<tier>/layer_<L>_labels.json.
      const byTier = { core: {}, prime: {} };
      await Promise.all(['core', 'prime'].map(async (tier) => {
        try {
          const resp = await fetch('/api/activations/atlas?tier=' + tier);
          if (!resp.ok) return;
          const data = await resp.json();
          const flat = (data && data.labels) ? { ...data.labels } : {};
          if (data && data.layers && typeof data.layers === 'object') {
            for (const L of Object.keys(data.layers)) {
              const feats = data.layers[L] && data.layers[L].features;
              if (feats) Object.assign(flat, feats);
            }
          }
          byTier[tier] = flat;
        } catch { /* this tier's labels unavailable — fallback below */ }
      }));
      this._featureLabels = byTier;
    },

    // Load the committed hybrid brain-region atlas and replace BRAIN_REGIONS with
    // its data-derived regions (signals + discriminative features + real layer
    // ranges). Names/coordinates match the anatomy so REGION_EDGES still key in.
    async _loadRegionAtlas() {
      try {
        const resp = await fetch('/static/brain_region_atlas.json');
        if (!resp.ok) return;
        const data = await resp.json();
        if (!data || !Array.isArray(data.regions) || data.regions.length === 0) return;
        BRAIN_REGIONS = data.regions.map(r => ({
          name: r.name, tier: r.tier, tiers: r.tiers || [r.tier],
          layerRange: r.layerRange || [0, 0], layerRanges: r.layerRanges || null,
          cx: r.cx, cy: r.cy, rx: r.rx, ry: r.ry,
          domains: r.domains || [],
          features: r.features || [],
          function: r.function || '',
        }));
        // Rebuild the region-center lookup (const object — mutate, don't reassign).
        for (const k of Object.keys(_regionCenterMap)) delete _regionCenterMap[k];
        for (const reg of BRAIN_REGIONS) _regionCenterMap[reg.name] = { cx: reg.cx, cy: reg.cy };
      } catch { /* keep hardcoded fallback */ }
    },

    toggleLive() {
      this.live = !this.live;
      if (this.live) {
        this._connect();
      } else {
        if (this._es) { _unregisterSSE(this._es); this._es.close(); this._es = null; }
        if (this._reconnectTimer) { clearTimeout(this._reconnectTimer); this._reconnectTimer = null; }
      }
    },
  };
}

// ── System State Panel Component ──────────────────────────────────────────────

const SERVICE_LABELS = {
  'gaia-core': 'Core',
  'gaia-web': 'Web',
  'gaia-orchestrator': 'Orchestrator',
  'gaia-prime': 'Prime',
  'gaia-mcp': 'MCP',
  'gaia-study': 'Study',
  'gaia-core-candidate': 'Core (cand.)',
  'discord': 'Discord',
};

function systemPanel() {
  return {
    services: [],
    sleepState: '--',
    sleepStateClass: '',
    gpuOwner: '--',
    alignment: '--',
    alignmentClass: '',
    cogMonitorText: '--',
    cogMonitorClass: '',
    registryText: '--',
    registryClass: '',
    registryDetail: '',
    graphData: null,
    currentGraphView: 'service',
    currentComponentServiceId: null,
    maintenanceActive: false,
    graphTitle: 'Service Graph',
    showGraphBack: false,
    _pollTimer: null,

    init() {
      this.poll();
      this.loadGraph();
      this._pollTimer = setInterval(() => this.poll(), POLL_INTERVAL);
      this._resizeHandler = () => this.handleResize();
      window.addEventListener('resize', this._resizeHandler);
    },

    destroy() {
      if (this._pollTimer) clearInterval(this._pollTimer);
      if (this._resizeHandler) window.removeEventListener('resize', this._resizeHandler);
    },

    serviceLabel(id) {
      return SERVICE_LABELS[id] || id;
    },

    statusClass(status) {
      if (status === 'online' || status === 'ready') return 'ok';
      if (status === 'offline' || status === 'not_started' || status === 'not_available') return 'error';
      if (status === 'connecting' || status === 'timeout') return 'warn';
      if (typeof status === 'string' && status.startsWith('error')) return 'error';
      return '';
    },

    async poll() {
      await Promise.all([this.pollServices(), this.pollSleep(), this.pollOrchestrator(), this.pollAlignment(), this.pollCognitiveMonitor(), this.pollRegistry(), this.pollMaintenance()]);
    },

    async pollServices() {
      try {
        const resp = await fetch('/api/system/services');
        if (resp.ok) {
          this.services = await resp.json();
          const header = Alpine.store('header');
          const discord = this.services.find(s => s.id === 'discord');
          if (discord) {
            header.discordStatus = `discord: ${discord.status}`;
            header.discordClass = `badge badge-${this.statusClass(discord.status)}`;
            if (discord.discord?.latency_ms) {
              header.discordTitle = `Discord: ${discord.discord.user || '?'} (${discord.discord.latency_ms}ms)`;
            }
          }
        }
      } catch {
        this.services = [];
      }
    },

    async pollSleep() {
      try {
        const resp = await fetch('/api/system/sleep');
        if (resp.ok) {
          const data = await resp.json();
          const state = data.state || data.sleep_state || 'unknown';
          const stateMap = { active: 'ok', asleep: 'warn', drowsy: 'warn', waking: 'ok' };
          this.sleepState = state;
          this.sleepStateClass = stateMap[state] || '';
          if (data.gpu_owner) this.gpuOwner = data.gpu_owner;
        }
      } catch { /* sleep endpoint unavailable */ }
    },

    async pollOrchestrator() {
      try {
        const resp = await fetch('/api/system/status');
        if (resp.ok) {
          const data = await resp.json();
          if (data.gpu_owner && this.gpuOwner === '--') {
            this.gpuOwner = data.gpu_owner;
          }
        }
      } catch { /* orchestrator unavailable */ }
    },

    async pollAlignment() {
      try {
        const resp = await fetch('/api/system/cognitive/status');
        if (resp.ok) {
          const data = await resp.json();
          this.alignment = data.alignment || 'UNKNOWN';
          const cls = { 'SELF_ALIGNED': 'ok', 'ALIGNED': 'ok', 'PARTIAL': 'warn', 'UNTRAINED': 'error', 'UNKNOWN': '' };
          this.alignmentClass = cls[this.alignment] || '';
        }
      } catch { this.alignment = '--'; }
    },

    async pollCognitiveMonitor() {
      try {
        const resp = await fetch('/api/system/cognitive/monitor');
        if (resp.ok) {
          const data = await resp.json();
          if (data.cognitive_initialized) {
            // New-style response from /cognitive/monitor
            this.cogMonitorText = data.turn_semaphore_locked ? 'thinking' : 'ready';
            this.cogMonitorClass = 'ok';
          } else if (data.last_result) {
            // Legacy cognitive battery response
            const lr = data.last_result;
            if (lr.status === 'pass') { this.cogMonitorText = 'pass'; this.cogMonitorClass = 'ok'; }
            else if (lr.status === 'skipped') { this.cogMonitorText = 'skipped'; this.cogMonitorClass = 'warn'; }
            else { this.cogMonitorText = `fail (${data.consecutive_failures || 0})`; this.cogMonitorClass = 'error'; }
          } else {
            this.cogMonitorText = 'pending';
            this.cogMonitorClass = '';
          }
        }
      } catch { this.cogMonitorText = '--'; this.cogMonitorClass = ''; }
    },

    async pollRegistry() {
      try {
        const resp = await fetch('/api/system/registry/validation');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        if (data.status === 'not_compiled' || data.status === 'not_checked') {
          this.registryText = 'not compiled';
          this.registryClass = 'warn';
          this.registryDetail = '';
        } else if (data.status === 'clean') {
          this.registryText = `${data.services_covered} svc · ${data.edges} edges`;
          this.registryClass = 'ok';
          this.registryDetail = '';
        } else if (data.status === 'warnings') {
          const orphanCount = data.orphaned_outbound || 0;
          this.registryText = `${data.services_covered} svc · ${data.edges} edges`;
          this.registryClass = orphanCount > 5 ? 'warn' : 'ok';
          this.registryDetail = orphanCount > 0 ? `${orphanCount} missing routes` : '';
        } else if (data.status === 'error') {
          this.registryText = 'error';
          this.registryClass = 'error';
          this.registryDetail = '';
        } else {
          this.registryText = data.status || 'unknown';
          this.registryClass = '';
          this.registryDetail = '';
        }
      } catch { this.registryText = '--'; this.registryClass = ''; this.registryDetail = ''; }
    },

    async pollMaintenance() {
      try {
        const resp = await fetch('/api/system/maintenance/status');
        if (resp.ok) {
          const data = await resp.json();
          this.maintenanceActive = data.active || false;
        }
      } catch { /* maintenance endpoint unavailable */ }
    },

    async toggleMaintenance() {
      const endpoint = this.maintenanceActive
        ? '/api/system/maintenance/exit'
        : '/api/system/maintenance/enter';
      try {
        const r = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'dashboard', entered_by: 'dashboard' }),
        });
        if (r.ok) {
          this.maintenanceActive = !this.maintenanceActive;
        }
      } catch { /* maintenance toggle failed */ }
    },

    // ── Graph ──────────────────────────────────────────────────────────

    async loadGraph() {
      try {
        const resp = await fetch('/api/blueprints/graph?include_candidates=true');
        if (!resp.ok) return;
        this.graphData = await resp.json();
        this.renderGraph(this.graphData);
        this.updateStatusBar(this.graphData);
      } catch { /* graph not available */ }
    },

    updateStatusBar(data) {
      const header = Alpine.store('header');
      header.serviceCount = `${data.blueprint_count} services`;
      header.pendingCount = `${data.pending_review_count} pending`;
      header.pendingWarn = data.pending_review_count > 0;
    },

    handleResize() {
      if (this.currentGraphView === 'component' && this.currentComponentServiceId) {
        this.loadComponentGraph(this.currentComponentServiceId);
      } else if (this.graphData) {
        this.renderGraph(this.graphData);
      }
    },

    backToServiceGraph() {
      this.currentGraphView = 'service';
      this.currentComponentServiceId = null;
      this.graphTitle = 'Service Graph';
      this.showGraphBack = false;
      if (this.graphData) this.renderGraph(this.graphData);
    },

    renderGraph(data) {
      const container = this.$refs.graphContainer;
      const svgEl = this.$refs.graphSvg;
      if (!container || !svgEl) return;
      const svg = d3.select(svgEl);
      svg.selectAll('*').remove();

      const width = container.clientWidth;
      const height = container.clientHeight;
      svg.attr('viewBox', `0 0 ${width} ${height}`);

      if (!data.nodes || data.nodes.length === 0) return;

      const g = svg.append('g').attr('class', 'graph-root');
      const zoom = d3.zoom()
        .scaleExtent([0.3, 5])
        .on('zoom', (event) => g.attr('transform', event.transform));
      svg.call(zoom);
      svg.on('dblclick.zoom', () => {
        svg.transition().duration(500).call(zoom.transform, d3.zoomIdentity);
      });

      const nodeMap = {};
      const nodes = data.nodes.map(n => {
        const node = { ...n };
        nodeMap[n.id] = node;
        return node;
      });

      const links = (data.edges || [])
        .filter(e => nodeMap[e.from_service] && nodeMap[e.to_service])
        .map(e => ({
          source: e.from_service, target: e.to_service,
          transport_type: e.transport_type, status: e.status,
          description: e.description, has_fallback: e.has_fallback,
        }));

      // Role-based color and grouping — cognitive hierarchy
      const roleGroups = {
        'gaia-core':         { role: 'cognitive', color: '#7c4dff', label: 'core (operator)',  ring: 0 },
        'gaia-prime':        { role: 'cognitive', color: '#ce93d8', label: 'prime (sovereign)', ring: 1 },
        'gaia-orchestrator': { role: 'control',   color: '#ffd54f', label: 'orchestrator', ring: 1 },
        'gaia-web':          { role: 'interface',  color: '#4caf50', label: 'web',          ring: 2 },
        'gaia-mcp':          { role: 'tools',      color: '#26a69a', label: 'mcp',          ring: 1 },
        'gaia-study':        { role: 'learning',   color: '#ff9800', label: 'study',        ring: 2 },
        'gaia-doctor':       { role: 'immune',     color: '#ef5350', label: 'doctor',       ring: 2 },
        'gaia-monkey':       { role: 'immune',     color: '#ff5722', label: 'monkey',       ring: 2 },
        'gaia-audio':        { role: 'sensory',    color: '#29b6f6', label: 'audio',        ring: 2 },
        'gaia-translate':    { role: 'sensory',    color: '#66bb6a', label: 'translate',    ring: 2 },
        'gaia-wiki':         { role: 'support',    color: '#78909c', label: 'wiki',         ring: 2 },
        'dozzle':            { role: 'support',    color: '#546e7a', label: 'dozzle',       ring: 2 },
      };

      // Assign initial positions by ring (concentric layout seed)
      const cx = width / 2, cy = height / 2;
      const ringRadii = [0, width * 0.18, width * 0.32, width * 0.42];
      let ringCounters = [0, 0, 0, 0];
      const ringTotals = [0, 0, 0, 0];
      nodes.forEach(n => { const rg = roleGroups[n.id]; if (rg) ringTotals[rg.ring]++; });

      nodes.forEach(n => {
        const rg = roleGroups[n.id] || { ring: 3, color: '#78909c' };
        n._role = rg;
        const ring = rg.ring;
        const total = Math.max(ringTotals[ring], 1);
        const angle = (ringCounters[ring] / total) * 2 * Math.PI - Math.PI / 2;
        ringCounters[ring]++;
        n.x = cx + ringRadii[ring] * Math.cos(angle);
        n.y = cy + ringRadii[ring] * Math.sin(angle);
      });

      // Uniform node size — clean, readable
      const nodeRadius = d => d._role?.ring === 0 ? 28 : d._role?.ring === 1 ? 22 : 16;

      const sim = d3.forceSimulation(nodes)
        .force('link', d3.forceLink(links).id(d => d.id).distance(d => {
          // Longer links for cross-ring connections
          const sr = roleGroups[d.source.id || d.source]?.ring || 2;
          const tr = roleGroups[d.target.id || d.target]?.ring || 2;
          return sr === tr ? 80 : 120;
        }))
        .force('charge', d3.forceManyBody().strength(-500))
        .force('center', d3.forceCenter(cx, cy).strength(0.05))
        .force('collision', d3.forceCollide(d => nodeRadius(d) + 12))
        .force('radial', d3.forceRadial(d => ringRadii[d._role?.ring || 2], cx, cy).strength(0.6));

      let tooltip = d3.select('.tooltip');
      if (tooltip.empty()) {
        tooltip = d3.select('body').append('div').attr('class', 'tooltip').style('display', 'none');
      }

      const edgeStyleMap = {
        http_rest: '', websocket: '6,3', event: '4,4',
        sse: '2,2', mcp: '1,3', direct_call: '8,4', grpc: '3,6',
      };

      const link = g.append('g').selectAll('line').data(links).join('line')
        .attr('class', d => `graph-edge ${d.status}`)
        .attr('stroke-dasharray', d => edgeStyleMap[d.transport_type] || '')
        .attr('stroke-width', d => d.has_fallback ? 2 : 1)
        .attr('opacity', 0.4)
        .on('mouseover', (event, d) => {
          d3.select(event.target).attr('opacity', 0.9).attr('stroke-width', 3);
          tooltip.style('display', 'block')
            .html(`<strong>${d.source.id || d.source} → ${d.target.id || d.target}</strong><br>${d.transport_type} · ${d.description || ''}`)
            .style('left', `${event.pageX + 10}px`)
            .style('top', `${event.pageY - 10}px`);
        })
        .on('mouseout', (event, d) => {
          d3.select(event.target).attr('opacity', 0.4).attr('stroke-width', d.has_fallback ? 2 : 1);
          tooltip.style('display', 'none');
        });

      const node = g.append('g').selectAll('g').data(nodes).join('g')
        .attr('class', 'graph-node')
        .call(d3.drag()
          .on('start', (event, d) => { if (!event.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
          .on('drag', (event, d) => { d.fx = event.x; d.fy = event.y; })
          .on('end', (event, d) => { if (!event.active) sim.alphaTarget(0); })
        )
        .on('click', (event, d) => {
          window.dispatchEvent(new CustomEvent('select-blueprint', { detail: { id: d.id } }));
        });

      node.append('circle')
        .attr('r', nodeRadius)
        .attr('fill', d => d._role?.color || '#78909c')
        .attr('stroke', d => d.genesis ? '#e94560' : 'rgba(255,255,255,0.15)')
        .attr('stroke-width', d => d.genesis ? 2 : 1)
        .attr('stroke-dasharray', d => d.genesis ? '3,3' : '')
        .attr('opacity', 0.9);

      // Label inside the circle for readability
      node.append('text')
        .attr('dy', 4)
        .attr('text-anchor', 'middle')
        .attr('fill', '#fff')
        .attr('font-size', d => d._role?.ring === 0 ? '10px' : '8px')
        .attr('font-weight', d => d._role?.ring === 0 ? '700' : '400')
        .text(d => (d._role?.label || d.id.replace('gaia-', '')));

      // Status indicator dot — small circle at top-right
      node.append('circle')
        .attr('cx', d => nodeRadius(d) * 0.65)
        .attr('cy', d => -nodeRadius(d) * 0.65)
        .attr('r', 4)
        .attr('fill', d => d.blueprint_status === 'live' ? '#4caf50' : d.blueprint_status === 'candidate' ? '#ffa726' : '#555')
        .attr('stroke', '#1a1a2e')
        .attr('stroke-width', 1.5);

      sim.on('tick', () => {
        link
          .attr('x1', d => d.source.x).attr('y1', d => d.source.y)
          .attr('x2', d => d.target.x).attr('y2', d => d.target.y);
        node.attr('transform', d => `translate(${d.x},${d.y})`);
      });
    },

    // ── Component Graph (drill-down) ────────────────────────────────────

    async loadComponentGraph(serviceId) {
      try {
        const resp = await fetch(`/api/blueprints/${serviceId}/components`);
        if (!resp.ok) return;
        const data = await resp.json();
        if (!data.components || data.components.length === 0) return;
        this.currentGraphView = 'component';
        this.currentComponentServiceId = serviceId;
        this.graphTitle = `${serviceId} — Architecture`;
        this.showGraphBack = true;
        this.renderComponentGraph(data);
      } catch { /* component graph not available */ }
    },

    renderComponentGraph(data) {
      const container = this.$refs.graphContainer;
      const svgEl = this.$refs.graphSvg;
      if (!container || !svgEl) return;
      const svg = d3.select(svgEl);
      svg.selectAll('*').remove();

      const width = container.clientWidth;
      const height = container.clientHeight;
      svg.attr('viewBox', `0 0 ${width} ${height}`);

      if (!data.components || data.components.length === 0) return;

      const g = svg.append('g').attr('class', 'graph-root');
      const zoom = d3.zoom()
        .scaleExtent([0.3, 5])
        .on('zoom', (event) => g.attr('transform', event.transform));
      svg.call(zoom);
      svg.on('dblclick.zoom', () => {
        svg.transition().duration(500).call(zoom.transform, d3.zoomIdentity);
      });

      const nodeMap = {};
      const nodes = data.components.map(c => {
        const node = { ...c };
        nodeMap[c.id] = node;
        return node;
      });

      const links = (data.edges || [])
        .filter(e => nodeMap[e.from_component] && nodeMap[e.to_component])
        .map(e => ({
          source: e.from_component, target: e.to_component,
          label: e.label, transport: e.transport, data_flow: e.data_flow,
        }));

      const sim = d3.forceSimulation(nodes)
        .force('link', d3.forceLink(links).id(d => d.id).distance(110))
        .force('charge', d3.forceManyBody().strength(-400))
        .force('center', d3.forceCenter(width / 2, height / 2))
        .force('collision', d3.forceCollide(35));

      let tooltip = d3.select('.tooltip');
      if (tooltip.empty()) {
        tooltip = d3.select('body').append('div').attr('class', 'tooltip').style('display', 'none');
      }

      const link = g.append('g').selectAll('line').data(links).join('line')
        .attr('class', 'component-edge')
        .on('mouseover', (event, d) => {
          tooltip.style('display', 'block')
            .html(`<strong>${d.label}</strong>${d.data_flow ? `<br>Data: ${d.data_flow}` : ''}`)
            .style('left', `${event.pageX + 10}px`)
            .style('top', `${event.pageY - 10}px`);
        })
        .on('mouseout', () => tooltip.style('display', 'none'));

      const edgeLabels = g.append('g').selectAll('text').data(links).join('text')
        .attr('class', 'component-edge-label')
        .text(d => d.data_flow ? d.data_flow.substring(0, 24) : '');

      const colorScale = d3.scaleOrdinal()
        .range(['#5c6bc0', '#7986cb', '#4fc3f7', '#4dd0e1', '#4db6ac', '#81c784', '#aed581']);

      const node = g.append('g').selectAll('g').data(nodes).join('g')
        .attr('class', 'component-node')
        .call(d3.drag()
          .on('start', (event, d) => { if (!event.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
          .on('drag', (event, d) => { d.fx = event.x; d.fy = event.y; })
          .on('end', (event, d) => { if (!event.active) sim.alphaTarget(0); /* keep d.fx/d.fy — node stays where dropped */ })
        )
        .on('click', (event, d) => {
          event.stopPropagation();
          window.dispatchEvent(new CustomEvent('show-component-detail', { detail: d }));
        });

      const compRadius = d => 12 + Math.log2(Math.max(d.interface_count || 1, 1)) * 6;

      node.append('circle')
        .attr('r', compRadius)
        .attr('fill', d => colorScale(d.id))
        .attr('stroke', d => d3.color(colorScale(d.id)).darker(0.5))
        .attr('stroke-width', 2)
        .attr('opacity', 0.9);

      node.append('text')
        .attr('dy', d => compRadius(d) + 14)
        .text(d => d.label);

      sim.on('tick', () => {
        link
          .attr('x1', d => d.source.x).attr('y1', d => d.source.y)
          .attr('x2', d => d.target.x).attr('y2', d => d.target.y);
        edgeLabels
          .attr('x', d => (d.source.x + d.target.x) / 2)
          .attr('y', d => (d.source.y + d.target.y) / 2 - 4);
        node.attr('transform', d => `translate(${d.x},${d.y})`);
      });
    },
  };
}

// ── Audio Widget Component ────────────────────────────────────────────────────

function audioWidget() {
  return {
    state: 'idle',
    muted: false,
    gpuMode: 'idle',
    vramUsed: 0,
    vramBudget: 5600,
    transcriptLog: [],
    eventLog: [],
    sttLatencies: [],
    ttsLatencies: [],
    _ws: null,
    _nextId: 0,
    _pollTimer: null,

    init() {
      this.connectWs();
      this._pollTimer = setInterval(() => this.pollStatus(), 5000);
    },

    destroy() {
      if (this._ws) { this._ws.close(); this._ws = null; }
      if (this._pollTimer) clearInterval(this._pollTimer);
    },

    get vramPercent() {
      return Math.min(100, (this.vramUsed / this.vramBudget) * 100);
    },

    get stateClass() {
      return `audio-state-badge state-${this.state}`;
    },

    get muteLabel() {
      return this.muted ? 'Unmute' : 'Mute';
    },

    addLogEntry(log, text, type, timestamp) {
      const timeStr = timestamp ? new Date(timestamp).toLocaleTimeString() : new Date().toLocaleTimeString();
      log.push({ text, type, time: timeStr, id: this._nextId++ });
      if (log.length > 50) log.splice(0, log.length - 50);
    },

    handleEvent(evt) {
      const { event_type, detail, latency_ms, timestamp } = evt;
      let logType = '';
      if (event_type.startsWith('stt')) logType = 'stt';
      else if (event_type.startsWith('tts')) logType = 'tts';
      else if (event_type.startsWith('gpu')) logType = 'gpu';
      else if (event_type === 'error') logType = 'error';

      const eventText = `[${event_type}] ${detail}${latency_ms > 0 ? ` (${Math.round(latency_ms)}ms)` : ''}`;
      this.addLogEntry(this.eventLog, eventText, logType, timestamp);

      if (event_type === 'stt_complete' && detail) {
        this.addLogEntry(this.transcriptLog, detail, 'stt', timestamp);
      }

      if (event_type === 'stt_start') this.state = 'transcribing';
      else if (event_type === 'tts_start') this.state = 'synthesizing';
      else if (event_type === 'stt_complete' || event_type === 'tts_complete') this.state = 'idle';
      else if (event_type === 'mute') { this.state = 'muted'; this.muted = true; }
      else if (event_type === 'unmute') { this.state = 'idle'; this.muted = false; }

      if (event_type === 'stt_complete' && latency_ms > 0) {
        this.sttLatencies.push(latency_ms);
        if (this.sttLatencies.length > 20) this.sttLatencies.shift();
        this.$nextTick(() => drawSparkline(this.$refs.sttSparkline, this.sttLatencies, '#4fc3f7'));
      }
      if (event_type === 'tts_complete' && latency_ms > 0) {
        this.ttsLatencies.push(latency_ms);
        if (this.ttsLatencies.length > 20) this.ttsLatencies.shift();
        this.$nextTick(() => drawSparkline(this.$refs.ttsSparkline, this.ttsLatencies, '#ffa726'));
      }
    },

    handleSnapshot(snap) {
      this.state = snap.state || 'idle';
      this.gpuMode = snap.gpu_mode || 'idle';
      this.vramUsed = snap.vram_used_mb || 0;
      this.muted = snap.muted || false;
      if (snap.stt_latencies) {
        this.sttLatencies = snap.stt_latencies.slice(-20);
        this.$nextTick(() => drawSparkline(this.$refs.sttSparkline, this.sttLatencies, '#4fc3f7'));
      }
      if (snap.tts_latencies) {
        this.ttsLatencies = snap.tts_latencies.slice(-20);
        this.$nextTick(() => drawSparkline(this.$refs.ttsSparkline, this.ttsLatencies, '#ffa726'));
      }
      if (snap.events) {
        for (const e of snap.events.slice(-20)) this.handleEvent(e);
      }
    },

    connectWs() {
      if (this._ws && this._ws.readyState <= 1) return;
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = `${proto}//${location.hostname}:8081/status/ws`;
      try {
        this._ws = new WebSocket(url);
        this._ws.onopen = () => this.addLogEntry(this.eventLog, 'WebSocket connected', '', null);
        this._ws.onmessage = (msg) => {
          try {
            const data = JSON.parse(msg.data);
            if (data.state !== undefined) this.handleSnapshot(data);
            else if (data.event_type && data.event_type !== 'keepalive') this.handleEvent(data);
          } catch { /* ignore parse errors */ }
        };
        this._ws.onclose = () => { this._ws = null; setTimeout(() => this.connectWs(), 5000); };
        this._ws.onerror = () => { this._ws = null; };
      } catch {
        setTimeout(() => this.pollStatus(), 2000);
      }
    },

    async pollStatus() {
      if (this._ws && this._ws.readyState === 1) return;
      try {
        const resp = await fetch(`http://${location.hostname}:8081/status`);
        if (resp.ok) this.handleSnapshot(await resp.json());
      } catch {
        this.state = 'idle';
        this.gpuMode = 'offline';
      }
    },

    async toggleMute() {
      const action = this.muted ? 'unmute' : 'mute';
      try {
        await fetch(`http://${location.hostname}:8081/${action}`, { method: 'POST' });
      } catch {
        this.addLogEntry(this.eventLog, `Failed to ${action}`, 'error', null);
      }
    },
  };
}

// ── Voice Widget Component ────────────────────────────────────────────────────

function voiceWidget() {
  return {
    state: 'disconnected',
    channelName: '--',
    duration: '--',
    connected: false,
    users: [],
    _statusTimer: null,
    _usersTimer: null,

    init() {
      this.pollStatus();
      this.loadUsers();
      this._statusTimer = setInterval(() => this.pollStatus(), POLL_INTERVAL);
      this._usersTimer = setInterval(() => this.loadUsers(), 30000);
    },

    destroy() {
      if (this._statusTimer) clearInterval(this._statusTimer);
      if (this._usersTimer) clearInterval(this._usersTimer);
    },

    get stateClass() {
      return 'voice-state-badge state-' + this.state;
    },

    async pollStatus() {
      try {
        const resp = await fetch('/api/voice/status');
        if (!resp.ok) return;
        const data = await resp.json();
        this.state = data.state || 'disconnected';
        this.channelName = data.channel_name || '--';
        this.duration = formatDuration(data.duration_seconds);
        this.connected = data.connected || false;
      } catch {
        this.state = 'disconnected';
      }
    },

    async loadUsers() {
      try {
        const resp = await fetch('/api/voice/users');
        if (!resp.ok) return;
        this.users = await resp.json();
      } catch { /* voice API not available */ }
    },

    async toggleWhitelist(userId, currentlyWhitelisted) {
      try {
        if (currentlyWhitelisted) {
          await fetch(`/api/voice/whitelist/${userId}`, { method: 'DELETE' });
        } else {
          await fetch('/api/voice/whitelist', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ user_id: userId }),
          });
        }
        await this.loadUsers();
      } catch { /* silently fail */ }
    },

    async disconnect() {
      try {
        await fetch('/api/voice/disconnect', { method: 'POST' });
        await this.pollStatus();
      } catch { /* silently fail */ }
    },
  };
}

// ── Audio Listener Panel Component ────────────────────────────────────────────

const AL_POLL_INTERVAL = 3000;

function audioListenerPanel() {
  return {
    status: null,
    mode: 'passive',
    saveAudio: true,
    compress: true,
    ingestSource: '',
    actionLog: [],
    _pollTimer: null,
    _nextId: 0,

    init() {
      this.$watch('$store.nav.currentView', (view) => {
        if (view === 'audio') {
          this.pollStatus();
          if (!this._pollTimer) {
            this._pollTimer = setInterval(() => this.pollStatus(), AL_POLL_INTERVAL);
          }
        } else if (this._pollTimer) {
          clearInterval(this._pollTimer);
          this._pollTimer = null;
        }
      });
    },

    destroy() {
      if (this._pollTimer) clearInterval(this._pollTimer);
    },

    get isCapturing() {
      return this.status?.capturing === true;
    },

    get isRunning() {
      return this.status?.running === true;
    },

    get statusBadge() {
      if (!this.status) return 'offline';
      if (this.status.capturing) return 'capturing';
      if (this.status.running) return 'idle';
      return 'offline';
    },

    get statusBadgeClass() {
      return 'al-badge al-badge-' + this.statusBadge;
    },

    get backend() {
      return this.status?.backend || '--';
    },

    get uptime() {
      return this.status?.uptime_seconds ? formatDuration(this.status.uptime_seconds) : '--';
    },

    get chunks() {
      return this.status?.transcript_buffer_size ?? 0;
    },

    get recordingFile() {
      if (!this.status?.recording_file) return '--';
      const parts = this.status.recording_file.split('/');
      return parts[parts.length - 1] || '--';
    },

    get transcriptLog() {
      return this.status?.transcript_log || [];
    },

    get transcriptText() {
      return this.transcriptLog.join('\n');
    },

    logEntry(action, result, isError) {
      this.actionLog.push({
        id: this._nextId++,
        time: new Date().toLocaleTimeString(),
        action,
        result,
        isError,
      });
      if (this.actionLog.length > 50) this.actionLog.splice(0, this.actionLog.length - 50);
    },

    async pollStatus() {
      try {
        const resp = await fetch('/api/audio/listener/status');
        if (resp.ok) {
          this.status = await resp.json();
        }
      } catch {
        this.status = null;
      }
    },

    async startListener() {
      this.logEntry('start', 'sending...', false);
      try {
        const resp = await fetch('/api/audio/listener/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mode: this.mode,
            save_audio: this.saveAudio,
            compress: this.compress,
          }),
        });
        const data = await resp.json();
        if (resp.ok) {
          this.logEntry('start', `ok (mode=${this.mode}, save=${this.saveAudio}, compress=${this.compress})`, false);
        } else {
          this.logEntry('start', `Error ${resp.status}: ${data.error || 'unknown'}`, true);
        }
      } catch (err) {
        this.logEntry('start', `Connection error: ${err.message}`, true);
      }
      setTimeout(() => this.pollStatus(), 1000);
    },

    async stopListener() {
      this.logEntry('stop', 'sending...', false);
      try {
        const resp = await fetch('/api/audio/listener/stop', { method: 'POST' });
        const data = await resp.json();
        if (resp.ok) {
          this.logEntry('stop', 'ok', false);
        } else {
          this.logEntry('stop', `Error ${resp.status}: ${data.error || 'unknown'}`, true);
        }
      } catch (err) {
        this.logEntry('stop', `Connection error: ${err.message}`, true);
      }
      setTimeout(() => this.pollStatus(), 1000);
    },

    clearTranscript() {
      // Clear is local-only (transcript log comes from daemon status)
      if (this.status) {
        this.status.transcript_log = [];
      }
    },

    async ingestTranscript() {
      const text = this.transcriptText;
      if (!text.trim()) {
        this.logEntry('ingest', 'No transcript to send', true);
        return;
      }
      const source = this.ingestSource.trim() || 'Audio Listener';
      this.logEntry('ingest', `sending ${text.length} chars...`, false);
      try {
        const resp = await fetch('/api/audio/listener/ingest', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ transcript: text, source }),
        });
        const data = await resp.json();
        if (resp.ok) {
          this.logEntry('ingest', `ok (${data.chars} chars sent to gaia-core)`, false);
        } else {
          this.logEntry('ingest', `Error ${resp.status}: ${data.error || 'unknown'}`, true);
        }
      } catch (err) {
        this.logEntry('ingest', `Connection error: ${err.message}`, true);
      }
    },
  };
}

// ── Blueprint Panel Component ─────────────────────────────────────────────────

function blueprintPanel() {
  return {
    blueprints: [],
    selectedId: null,
    detailHtml: '',

    init() {
      this.loadList();
    },

    async loadList() {
      try {
        const resp = await fetch('/api/blueprints');
        if (!resp.ok) return;
        this.blueprints = (await resp.json()).sort((a, b) => a.id.localeCompare(b.id));
      } catch {
        this.blueprints = [];
      }
    },

    async selectBlueprint(serviceId) {
      this.selectedId = serviceId;
      this.detailHtml = '<em>Loading...</em>';
      try {
        const resp = await fetch(`/api/blueprints/${serviceId}/markdown`);
        if (resp.ok) {
          const md = await resp.text();
          this.detailHtml = (typeof marked !== 'undefined') ? marked.parse(md) : escapeHtml(md);
        } else {
          this.detailHtml = `<em>Error ${resp.status}</em>`;
        }
      } catch (err) {
        this.detailHtml = `<em>Failed: ${err.message}</em>`;
      }
      // Trigger component graph in system panel
      window.dispatchEvent(new CustomEvent('load-component-graph', { detail: { id: serviceId } }));
    },

    showComponentDetail(comp) {
      const srcList = (comp.source_files || []).map(f => `<li><code>${escapeHtml(f)}</code></li>`).join('');
      const classList = (comp.key_classes || []).map(c => `<li><code>${escapeHtml(c)}</code></li>`).join('');
      const funcList = (comp.key_functions || []).map(f => `<li><code>${escapeHtml(f)}</code></li>`).join('');
      const ifaceList = [
        ...(comp.exposes_interfaces || []).map(i => `<li>exposes: <code>${escapeHtml(i)}</code></li>`),
        ...(comp.consumes_interfaces || []).map(i => `<li>consumes: <code>${escapeHtml(i)}</code></li>`),
      ].join('');

      this.detailHtml = `
        <div class="component-detail">
          <h4>${escapeHtml(comp.label)}</h4>
          <p class="comp-desc">${escapeHtml(comp.description)}</p>
          ${classList ? `<h4>Key Classes</h4><ul>${classList}</ul>` : ''}
          ${funcList ? `<h4>Key Functions</h4><ul>${funcList}</ul>` : ''}
          ${srcList ? `<h4>Source Files</h4><ul>${srcList}</ul>` : ''}
          ${ifaceList ? `<h4>Interfaces</h4><ul>${ifaceList}</ul>` : ''}
        </div>
      `;
    },
  };
}

// ── Lifecycle Mission Control Component ───────────────────────────────────────

function lifecyclePanel() {
  return {
    state: 'unknown',
    tiers: {},
    transitions: [],
    history: [],
    vramUsed: 0,
    vramTotal: 15833,
    vramSegments: [],
    externalMb: 0,
    tenant: null,
    vramTenants: [],
    gpuHolders: [],
    singleHolderOk: true,
    freePct: 100,
    transitioning: false,
    transPhase: '',
    lastResult: null,
    _poll: null,

    init() {
      this.refresh();
      this._poll = setInterval(() => this.refresh(), 5000);
    },

    destroy() {
      if (this._poll) clearInterval(this._poll);
    },

    async refresh() {
      try {
        const resp = await fetch('/api/system/lifecycle/state');
        if (!resp.ok) return;
        const data = await resp.json();
        this.state = data.state || 'unknown';
        this.tiers = data.tiers || {};
        // Measured VRAM (pynvml) beats the tracked-tier sum — external
        // tenants (vLLM candidate, STT, desktop) are invisible to tiers.
        let usedSum = 0;
        for (const info of Object.values(this.tiers)) {
          if (info.vram_mb > 0) usedSum += info.vram_mb;
        }
        this.vramTotal = data.vram_total_mb || 15833;
        const actual = data.vram_actual_used_mb;
        this.vramUsed = (actual != null) ? actual : (data.vram_used_mb || usedSum);
        this.externalMb = data.vram_external_mb || 0;
        this.tenant = data.vram_tenant || null;
        this.vramTenants = data.vram_tenants || [];
        this.gpuHolders = data.gpu_holders || [];
        this.singleHolderOk = data.gpu_single_holder_ok !== false;
        this.freePct = Math.max(0, ((this.vramTotal - this.vramUsed) / this.vramTotal) * 100);

        // Build VRAM segments: tracked tiers + one external segment
        const segs = [];
        for (const [tier, info] of Object.entries(this.tiers)) {
          if (info.vram_mb > 0) {
            segs.push({
              tier,
              mb: info.vram_mb,
              pct: (info.vram_mb / this.vramTotal) * 100,
            });
          }
        }
        if (this.externalMb > 0) {
          segs.push({
            tier: 'external',
            mb: this.externalMb,
            pct: (this.externalMb / this.vramTotal) * 100,
          });
        }
        this.vramSegments = segs;

        // Check for transitioning state
        if (data.state === 'transitioning') {
          this.transitioning = true;
          this.transPhase = data.transition_phase || 'working';
        } else {
          this.transitioning = false;
        }

        // Fetch available transitions
        const tResp = await fetch('/api/system/lifecycle/transitions');
        if (tResp.ok) this.transitions = await tResp.json();

        // Fetch history
        const hResp = await fetch('/api/system/lifecycle/history');
        if (hResp.ok) this.history = await hResp.json();

        // m610: rail status dot — invariant violation or mid-transition = attention
        Alpine.store('flyout').status.gearbox =
          !this.singleHolderOk ? 'alarm' : (this.transitioning ? 'attention' : 'nominal');
      } catch { /* silent */ }
    },

    async doTransition(trigger, target) {
      this.transitioning = true;
      this.transPhase = 'requesting';
      this.lastResult = null;
      try {
        const body = { trigger, reason: 'dashboard' };
        if (target) body.target = target;
        const resp = await fetch('/api/system/lifecycle/transition', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        this.lastResult = await resp.json();
      } catch (e) {
        this.lastResult = { ok: false, error: e.message };
      }
      this.transitioning = false;
      this.refresh();
    },

    async reconcile() {
      this.transitioning = true;
      this.transPhase = 'reconciling';
      try {
        const resp = await fetch('/api/system/lifecycle/reconcile', { method: 'POST' });
        this.lastResult = await resp.json();
      } catch (e) {
        this.lastResult = { ok: false, error: e.message };
      }
      this.transitioning = false;
      this.refresh();
    },

    async releaseGpu() {
      // Deep-sleep + stop the external tenant behind a user hold.
      this.transitioning = true;
      this.transPhase = 'releasing GPU';
      try {
        const resp = await fetch('/api/system/lifecycle/release_gpu', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'dashboard release' }),
        });
        const r = await resp.json();
        this.lastResult = { ok: r.ok, from_state: '', to_state: r.state || 'deep_sleep',
                            error: r.error || null };
      } catch (e) {
        this.lastResult = { ok: false, error: e.message };
      }
      this.transitioning = false;
      this.refresh();
    },

    async restoreTenant() {
      this.transitioning = true;
      this.transPhase = 'restoring tenant';
      try {
        const resp = await fetch('/api/system/lifecycle/restore_tenant', { method: 'POST' });
        const r = await resp.json();
        this.lastResult = { ok: r.ok, from_state: '', to_state: r.tenant || '', error: r.error || null };
      } catch (e) {
        this.lastResult = { ok: false, error: e.message };
      }
      this.transitioning = false;
      this.refresh();
    },

    async engageTenant(name) {
      this.transitioning = true;
      this.transPhase = 'engaging ' + name;
      try {
        const resp = await fetch(`/api/system/lifecycle/tenant/${name}/start`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'dashboard engage' }),
        });
        const r = await resp.json();
        this.lastResult = { ok: r.ok, from_state: '', to_state: name, error: r.error || null };
      } catch (e) {
        this.lastResult = { ok: false, error: e.message };
      }
      this.transitioning = false;
      this.refresh();
    },

    async stopTenant(name) {
      this.transitioning = true;
      this.transPhase = 'stopping ' + name;
      try {
        const resp = await fetch(`/api/system/lifecycle/tenant/${name}/stop`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'dashboard disengage' }),
        });
        const r = await resp.json();
        this.lastResult = { ok: r.ok, from_state: '', to_state: name, error: r.error || null };
      } catch (e) {
        this.lastResult = { ok: false, error: e.message };
      }
      this.transitioning = false;
      this.refresh();
    },

    async cancelInference(tier) {
      try {
        const resp = await fetch(`/api/system/inference/${tier}/cancel`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ respawn: true }),
        });
        this.lastResult = await resp.json();
      } catch (e) {
        this.lastResult = { ok: false, error: e.message };
      }
      this.refresh();
    },

    transitionLabel(t) {
      const labels = {
        wake_signal: 'Wake',
        idle_timeout: 'Sleep',
        voice_join: 'Listen',
        voice_leave: 'Stop Listening',
        escalation_needed: 'Focus (Prime)',
        task_complete: 'Relax (Core)',
        training_scheduled: 'Meditate (Train)',
        training_complete: 'Wake from Training',
        extended_idle: 'Deep Sleep',
        preempt: 'Preempt Training',
      };
      if (t.trigger === 'user_request') {
        const target = t.target || t.targets?.[0] || '';
        const tLabels = {
          awake: 'Wake',
          focusing: 'Focus (Prime)',
          sleep: 'Sleep',
          deep_sleep: 'Deep Sleep',
          meditation: 'Meditate',
          listening: 'Listen',
        };
        return tLabels[target] || target;
      }
      return labels[t.trigger] || t.trigger;
    },
  };
}


// ── Hooks / Commands Panel Component ──────────────────────────────────────────

function hooksPanel() {
  return {
    sleepState: '--',
    sleepCycle: '--',
    sleepUptime: '--',
    autoSleepEnabled: true,
    sleepThreshold: 30,
    wakeDiscordTyping: true,
    wakeWorkstationActivity: false,
    gpuOwner: '--',
    gpuVram: '--',
    codexQuery: '',
    codexResults: [],
    codexSearching: false,
    codexSearched: false,
    actionLog: [],
    _pollTimer: null,
    _nextId: 0,

    init() {
      this.$watch('$store.nav.currentView', (view) => {
        if (view === 'hooks') {
          this.refreshAll();
          if (!this._pollTimer) {
            this._pollTimer = setInterval(() => this.refreshAll(), HOOKS_POLL_INTERVAL);
          }
        } else if (this._pollTimer) {
          clearInterval(this._pollTimer);
          this._pollTimer = null;
        }
      });
    },

    destroy() {
      if (this._pollTimer) clearInterval(this._pollTimer);
    },

    logEntry(action, result, isError) {
      this.actionLog.push({
        id: this._nextId++,
        time: new Date().toLocaleTimeString(),
        action,
        result,
        isError,
      });
      if (this.actionLog.length > 50) this.actionLog.splice(0, this.actionLog.length - 50);
    },

    async refreshSleep() {
      try {
        const [statusResp, configResp] = await Promise.all([
          fetch('/api/hooks/sleep/status'),
          fetch('/api/hooks/sleep/config'),
        ]);
        if (statusResp.ok) {
          const data = await statusResp.json();
          this.sleepState = data.state || data.sleep_state || 'unknown';
          this.sleepCycle = data.cycle_count != null ? `#${data.cycle_count}` : (data.phase || '--');
          const up = data.seconds_in_state || data.uptime_seconds || data.uptime;
          this.sleepUptime = up != null ? formatDuration(up) : '--';
          if (data.auto_sleep_enabled != null) this.autoSleepEnabled = data.auto_sleep_enabled;
          if (data.idle_threshold_minutes != null) this.sleepThreshold = data.idle_threshold_minutes;
        }
        if (configResp.ok) {
          const cfg = await configResp.json();
          if (cfg.auto_sleep_enabled != null) this.autoSleepEnabled = cfg.auto_sleep_enabled;
          if (cfg.idle_threshold_minutes != null) this.sleepThreshold = cfg.idle_threshold_minutes;
        }
      } catch {
        this.sleepState = 'unreachable';
      }
    },

    async toggleAutoSleep(enabled) {
      this.logEntry('sleep/toggle', `auto-sleep → ${enabled}`, false);
      try {
        const resp = await fetch('/api/hooks/sleep/toggle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled }),
        });
        const data = await resp.json();
        if (resp.ok) {
          this.autoSleepEnabled = data.auto_sleep_enabled;
          this.logEntry('sleep/toggle', JSON.stringify(data).substring(0, 120), false);
        } else {
          this.logEntry('sleep/toggle', `Error ${resp.status}: ${data.error || 'unknown'}`, true);
        }
      } catch (e) {
        this.logEntry('sleep/toggle', `Failed: ${e.message}`, true);
      }
    },

    async forceSleep() {
      this.logEntry('sleep/deep', 'entering deep sleep — unloading all models...', false);
      try {
        const resp = await fetch('/api/hooks/sleep/deep', { method: 'POST' });
        const data = await resp.json();
        if (resp.ok) {
          this.logEntry('sleep/deep', JSON.stringify(data).substring(0, 150), false);
          this.sleepState = data.state || 'asleep';
        } else {
          this.logEntry('sleep/deep', `Error ${resp.status}: ${data.error || 'unknown'}`, true);
        }
      } catch (e) {
        this.logEntry('sleep/deep', `Failed: ${e.message}`, true);
      }
    },

    async refreshGpu() {
      try {
        const resp = await fetch('/api/hooks/gpu/status');
        if (resp.ok) {
          const data = await resp.json();
          // gpu/status returns: gpu_state, gpu_prime_loaded, gpu_prime_status, prime_reachable
          this.gpuOwner = data.owner || data.gpu_owner || data.gpu_state || 'unknown';
          const used = data.vram_used_mb || data.used_mb;
          const total = data.vram_total_mb || data.total_mb;
          if (used != null && total != null) {
            this.gpuVram = `${Math.round(used)} / ${Math.round(total)} MB`;
          } else {
            // Build description from available fields
            const parts = [];
            if (data.gpu_prime_loaded) parts.push('Prime loaded');
            if (data.gpu_prime_status) parts.push(data.gpu_prime_status);
            if (data.prime_reachable === false) parts.push('unreachable');
            this.gpuVram = parts.length > 0 ? parts.join(', ') : '--';
          }
        }
      } catch {
        this.gpuOwner = 'unreachable';
      }
    },

    async refreshWakeConfig() {
      try {
        const resp = await fetch('/api/hooks/sleep/wake-config');
        if (resp.ok) {
          const data = await resp.json();
          if (data.discord_typing != null) this.wakeDiscordTyping = data.discord_typing;
          if (data.workstation_activity != null) this.wakeWorkstationActivity = data.workstation_activity;
        }
      } catch { /* ignore */ }
    },

    async toggleWakeTrigger(trigger, enabled) {
      this.logEntry('sleep/wake-toggle', `${trigger} → ${enabled}`, false);
      try {
        const resp = await fetch('/api/hooks/sleep/wake-toggle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ trigger, enabled }),
        });
        const data = await resp.json();
        if (resp.ok && data.wake_config) {
          this.wakeDiscordTyping = data.wake_config.discord_typing ?? this.wakeDiscordTyping;
          this.wakeWorkstationActivity = data.wake_config.workstation_activity ?? this.wakeWorkstationActivity;
          this.logEntry('sleep/wake-toggle', JSON.stringify(data).substring(0, 120), false);
        } else {
          this.logEntry('sleep/wake-toggle', `Error ${resp.status}: ${data.error || 'unknown'}`, true);
        }
      } catch (e) {
        this.logEntry('sleep/wake-toggle', `Failed: ${e.message}`, true);
      }
    },

    async refreshAll() {
      await Promise.all([this.refreshSleep(), this.refreshGpu(), this.refreshWakeConfig()]);
      // m610: rail status dot — unreachable sleep/GPU state = attention
      Alpine.store('flyout').status.ops =
        (this.gpuOwner === 'unreachable') ? 'attention' : 'nominal';
    },

    async action(endpoint) {
      this.logEntry(endpoint, 'sending...', false);
      try {
        const resp = await fetch(`/api/hooks/${endpoint}`, { method: 'POST' });
        const data = await resp.json();
        if (resp.ok) {
          this.logEntry(endpoint, JSON.stringify(data).substring(0, 120), false);
        } else {
          this.logEntry(endpoint, `Error ${resp.status}: ${data.error || data.detail || 'unknown'}`, true);
        }
      } catch (err) {
        this.logEntry(endpoint, `Connection error: ${err.message}`, true);
      }
      setTimeout(() => this.refreshAll(), 1000);
    },

    async codexSearch() {
      const query = this.codexQuery.trim();
      if (!query) return;
      this.codexSearching = true;
      this.codexResults = [];
      this.logEntry('codex/search', `query: "${query}"`, false);
      try {
        const resp = await fetch('/api/hooks/codex/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, top_k: 5 }),
        });
        if (!resp.ok) {
          const err = await resp.json();
          this.logEntry('codex/search', `Error ${resp.status}`, true);
          this.codexSearching = false;
          this.codexSearched = true;
          return;
        }
        const data = await resp.json();
        const results = data.results || data;
        this.codexResults = Array.isArray(results) ? results : [];
        this.logEntry('codex/search', `${this.codexResults.length} results`, false);
      } catch (err) {
        this.logEntry('codex/search', `Connection error: ${err.message}`, true);
        this.codexResults = [];
      }
      this.codexSearching = false;
      this.codexSearched = true;
    },
  };
}

// ── Changelog Panel ──────────────────────────────────────────────────────

function changelogPanel() {
  return {
    entries: [],
    serviceFilter: '',
    typeFilter: '',

    async init() {
      await this.load();
    },

    async load() {
      try {
        const params = new URLSearchParams();
        if (this.serviceFilter) params.set('service', this.serviceFilter);
        if (this.typeFilter) params.set('type', this.typeFilter);
        params.set('limit', '100');
        const r = await fetch('/api/changelog?' + params.toString());
        if (r.ok) {
          const data = await r.json();
          this.entries = data.entries || [];
        }
      } catch (e) {}
    },

    typeIcon(type) {
      const icons = { feat: '+', fix: '!', refactor: '~', promote: '^', docs: '#', config: '%', manual: '*' };
      return icons[type] || '?';
    },
  };
}

// ── Chaos Monkey Panel ────────────────────────────────────────────────────

function chaosPanel() {
  return {
    config: { mode: 'triggered', drill_types: ['container', 'code'], schedule_interval_hours: 6 },
    serenity: { serene: false, score: 0, threshold: 5.0 },
    injecting: false,
    lastResult: '',

    async init() {
      await this.loadConfig();
      await this.loadSerenity();
      // Refresh serenity every 30s
      setInterval(() => this.loadSerenity(), 30000);
    },

    async loadConfig() {
      try {
        const r = await fetch('/api/chaos/config');
        if (r.ok) this.config = await r.json();
      } catch (e) {}
    },

    async saveConfig() {
      try {
        await fetch('/api/chaos/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(this.config),
        });
      } catch (e) {}
    },

    async loadSerenity() {
      try {
        const r = await fetch('/api/chaos/serenity');
        if (r.ok) this.serenity = await r.json();
        // m610: rail status dot — raise-only, doctorPanel's poll owns the reset
        if (this.serenity && this.serenity.serene === false) {
          Alpine.store('flyout').escalate('immune', 'attention');
        }
      } catch (e) {}
    },

    async injectChaos() {
      if (this.injecting) return;
      this.injecting = true;
      this.lastResult = '';
      try {
        const r = await fetch('/api/chaos/inject', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ drill_types: this.config.drill_types }),
        });
        const data = await r.json();
        if (data.error) {
          this.lastResult = 'Error: ' + data.error;
        } else {
          const results = data.drill_results || [];
          const summary = results.map(r => `${r.service}: ${r.status}`).join(', ');
          this.lastResult = summary || (data.drill_type ? `${data.drill_type} drill completed` : 'Done');
          await this.loadSerenity();
        }
      } catch (e) {
        this.lastResult = 'Request failed: ' + e.message;
      } finally {
        this.injecting = false;
      }
    },
  };
}

// ── Cognitive Battery Panel ────────────────────────────────────────────────

function cognitivePanel() {
  return {
    running: false,
    alignment: 'UNKNOWN',
    lastRun: {},
    failures: [],
    bySection: {},
    selectedSection: '',
    showResults: false,
    _timer: null,

    async init() {
      await this.pollStatus();
      this._timer = setInterval(() => this.pollStatus(), 15000);
    },

    destroy() {
      if (this._timer) clearInterval(this._timer);
    },

    async pollStatus() {
      try {
        const r = await fetch('/api/system/cognitive/status');
        if (r.ok) {
          const data = await r.json();
          this.running = data.running || false;
          this.alignment = data.alignment || 'UNKNOWN';
          if (data.last_run) this.lastRun = data.last_run;
        }
      } catch {}
      // If we have results, fetch full details for failures/sections
      if (this.lastRun.total && !this.bySection.architecture) {
        await this.fetchResults();
      }
    },

    async fetchResults() {
      try {
        const r = await fetch('/api/system/cognitive/results');
        if (r.ok) {
          const data = await r.json();
          this.failures = data.failures || [];
          this.bySection = data.by_section || {};
          this.alignment = data.alignment || this.alignment;
          if (data.summary) this.lastRun = data.summary;
        }
      } catch {}
    },

    async runBattery() {
      if (this.running) return;
      this.running = true;
      this.showResults = false;
      try {
        const body = {};
        if (this.selectedSection) body.section = this.selectedSection;
        await fetch('/api/system/cognitive/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        // Poll more frequently while running
        const pollUntilDone = setInterval(async () => {
          await this.pollStatus();
          if (!this.running) {
            clearInterval(pollUntilDone);
            await this.fetchResults();
          }
        }, 5000);
      } catch (e) {
        this.running = false;
      }
    },
  };
}


// ── Training Pipeline Panel ───────────────────────────────────────────────

function pipelinePanel() {
  return {
    pipelineStatus: '--',
    currentStage: '',
    alignmentStatus: '',
    pipelineRunning: false,
    dryRun: false,
    _timer: null,

    async init() {
      await this.poll();
      this._timer = setInterval(() => this.poll(), 15000);
    },

    destroy() {
      if (this._timer) clearInterval(this._timer);
    },

    async poll() {
      try {
        const r = await fetch('/api/system/pipeline/status');
        if (r.ok) {
          const data = await r.json();
          this.alignmentStatus = data.alignment_status || '';
          // Find current/latest stage
          const stages = data.stages || {};
          let running = Object.entries(stages).find(([_, s]) => s.status === 'running');
          if (running) {
            this.pipelineStatus = 'Running';
            this.pipelineRunning = true;
            this.currentStage = running[0];
          } else {
            this.pipelineRunning = false;
            let completed = Object.entries(stages).filter(([_, s]) => s.status === 'completed');
            if (completed.length > 0) {
              this.pipelineStatus = 'Completed';
              this.currentStage = completed[completed.length - 1][0];
            } else {
              this.pipelineStatus = data.status || 'Idle';
              this.currentStage = '';
            }
          }
        }
      } catch {
        this.pipelineStatus = '--';
      }
    },

    async runPipeline() {
      if (this.pipelineRunning) return;
      this.pipelineRunning = true;
      this.pipelineStatus = 'Starting...';
      try {
        const opts = {};
        if (this.dryRun) opts.dry_run = true;
        const r = await fetch('/api/system/pipeline/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(opts),
        });
        const data = await r.json();
        if (data.ok) {
          this.pipelineStatus = 'Running';
          // Poll more frequently while running
          if (this._timer) clearInterval(this._timer);
          this._timer = setInterval(() => this.poll(), 5000);
        } else {
          this.pipelineStatus = data.error || 'Failed';
          this.pipelineRunning = false;
        }
      } catch (e) {
        this.pipelineStatus = 'Error: ' + e.message;
        this.pipelineRunning = false;
      }
    },

    async runSmoke() {
      if (this.pipelineRunning) return;
      this.pipelineRunning = true;
      this.pipelineStatus = 'Starting smoke...';
      try {
        const r = await fetch('/api/system/pipeline/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ stage: 'COGNITIVE_SMOKE' }),
        });
        const data = await r.json();
        if (data.ok) {
          this.pipelineStatus = 'Running (smoke)';
          if (this._timer) clearInterval(this._timer);
          this._timer = setInterval(() => this.poll(), 5000);
        } else {
          this.pipelineStatus = data.error || 'Failed';
          this.pipelineRunning = false;
        }
      } catch (e) {
        this.pipelineStatus = 'Error: ' + e.message;
        this.pipelineRunning = false;
      }
    },
  };
}


// ── Doctor & Immunity Panel ─────────────────────────────────────────────────

function doctorPanel() {
  return {
    // Status from /status polling
    irritations: [],
    irritationCount: 0,
    alarms: [],
    alarmCount: 0,
    maintenanceActive: false,
    remediations: [],
    serenityScore: 0,
    serenityThreshold: 5.0,
    dissonanceCount: 0,
    dissonanceFiles: [],

    // Surgeon state
    surgeonApprovalRequired: false,
    surgeonQueue: [],
    surgeonHistory: [],

    // UI toggles
    showIrritations: false,
    showRemediations: false,
    showDissonance: false,
    showSurgeonHistory: false,
    expandedRepair: null,

    _timer: null,

    async init() {
      await this.pollDoctor();
      this._timer = setInterval(() => this.pollDoctor(), 10000);
    },

    destroy() {
      if (this._timer) clearInterval(this._timer);
    },

    async pollDoctor() {
      // Parallel fetch: doctor status + maintenance + surgeon config + surgeon queue + irritations + dissonance
      const fetches = await Promise.allSettled([
        fetch('/api/system/doctor/status'),     // 0: full doctor status (alarms, remediations, serenity, maintenance)
        fetch('/api/system/maintenance/status'), // 1: maintenance
        fetch('/api/system/surgeon/config'),     // 2: surgeon config
        fetch('/api/system/surgeon/queue'),      // 3: surgeon queue
        fetch('/api/system/irritations'),        // 4: irritations
        fetch('/api/system/dissonance'),         // 5: dissonance
      ]);

      // [0] Doctor status — alarms, remediations, serenity, maintenance
      if (fetches[0].status === 'fulfilled' && fetches[0].value.ok) {
        try {
          const data = await fetches[0].value.json();
          // Serenity
          if (data.serenity) {
            this.serenityScore = data.serenity.score ?? data.serenity.total ?? 0;
            this.serenityThreshold = data.serenity.threshold ?? 5.0;
          }
          // Alarms
          this.alarms = data.active_alarms || [];
          this.alarmCount = this.alarms.length;
          // Remediations
          this.remediations = data.recent_remediations || [];
          // Maintenance
          this.maintenanceActive = data.maintenance_mode || false;
        } catch {}
      }

      // [1] Maintenance (fallback / authoritative)
      if (fetches[1].status === 'fulfilled' && fetches[1].value.ok) {
        try {
          const data = await fetches[1].value.json();
          this.maintenanceActive = data.active || false;
        } catch {}
      }

      // [2] Surgeon config
      if (fetches[2].status === 'fulfilled' && fetches[2].value.ok) {
        try {
          const data = await fetches[2].value.json();
          this.surgeonApprovalRequired = data.approval_required || false;
        } catch {}
      }

      // [3] Surgeon queue
      if (fetches[3].status === 'fulfilled' && fetches[3].value.ok) {
        try {
          const data = await fetches[3].value.json();
          this.surgeonQueue = data.queue || [];
        } catch {}
      }

      // [4] Irritations
      if (fetches[4].status === 'fulfilled' && fetches[4].value.ok) {
        try {
          const data = await fetches[4].value.json();
          const list = data.irritations || [];
          this.irritationCount = list.length;
          if (this.showIrritations) {
            this.irritations = list.slice(-20);
          }
        } catch {}
      }

      // [5] Dissonance — response has vital_divergent + standard_divergent arrays
      if (fetches[5].status === 'fulfilled' && fetches[5].value.ok) {
        try {
          const data = await fetches[5].value.json();
          const diverged = data.diverged || [
            ...(data.vital_divergent || []),
            ...(data.standard_divergent || []),
          ];
          this.dissonanceCount = diverged.length;
          if (this.showDissonance) {
            this.dissonanceFiles = diverged.slice(0, 20);
          }
        } catch {}
      }

      // m610: rail status dot — authoritative reset each poll (chaosPanel's
      // serenity check only escalates, never overwrites this with 'nominal')
      Alpine.store('flyout').status.immune =
        (this.alarmCount > 0) ? 'alarm' : (this.irritationCount > 0 ? 'attention' : 'nominal');
    },

    async toggleIrritations() {
      this.showIrritations = !this.showIrritations;
      if (this.showIrritations && this.irritations.length === 0) {
        try {
          const r = await fetch('/api/system/irritations');
          if (r.ok) {
            const data = await r.json();
            this.irritations = (data.irritations || []).slice(-20);
          }
        } catch {}
      }
    },

    async toggleDissonance() {
      this.showDissonance = !this.showDissonance;
      if (this.showDissonance && this.dissonanceFiles.length === 0) {
        try {
          const r = await fetch('/api/system/dissonance');
          if (r.ok) {
            const data = await r.json();
            const diverged = data.diverged || [
              ...(data.vital_divergent || []),
              ...(data.standard_divergent || []),
            ];
            this.dissonanceFiles = diverged.slice(0, 20);
          }
        } catch {}
      }
    },

    async toggleMaintenance() {
      const endpoint = this.maintenanceActive
        ? '/api/system/maintenance/exit'
        : '/api/system/maintenance/enter';
      try {
        const r = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'dashboard', entered_by: 'dashboard' }),
        });
        if (r.ok) {
          const data = await r.json();
          this.maintenanceActive = !this.maintenanceActive;
        }
      } catch {}
    },

    async toggleSurgeonApproval() {
      try {
        const r = await fetch('/api/system/surgeon/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ approval_required: !this.surgeonApprovalRequired }),
        });
        if (r.ok) {
          const data = await r.json();
          this.surgeonApprovalRequired = data.approval_required;
        }
      } catch {}
    },

    async approveRepair(repairId) {
      try {
        const r = await fetch('/api/system/surgeon/approve', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repair_id: repairId }),
        });
        if (r.ok) {
          // Remove from queue, refresh
          this.surgeonQueue = this.surgeonQueue.filter(p => p.repair_id !== repairId);
          this.expandedRepair = null;
          await this.fetchSurgeonHistory();
        }
      } catch {}
    },

    async rejectRepair(repairId) {
      try {
        const r = await fetch('/api/system/surgeon/reject', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repair_id: repairId }),
        });
        if (r.ok) {
          this.surgeonQueue = this.surgeonQueue.filter(p => p.repair_id !== repairId);
          this.expandedRepair = null;
          await this.fetchSurgeonHistory();
        }
      } catch {}
    },

    async toggleSurgeonHistory() {
      this.showSurgeonHistory = !this.showSurgeonHistory;
      if (this.showSurgeonHistory) {
        await this.fetchSurgeonHistory();
      }
    },

    async fetchSurgeonHistory() {
      try {
        const r = await fetch('/api/system/surgeon/history');
        if (r.ok) {
          const data = await r.json();
          this.surgeonHistory = (data.history || []).slice(-20);
        }
      } catch {}
    },
  };
}


// ── Training Monitor Panel ──────────────────────────────────────────────────

function trainingMonitor() {
  return {
    state: 'idle',
    step: 0,
    totalSteps: 0,
    loss: null,
    avgLoss: null,
    elapsed: 0,
    eta: 0,
    speed: 0,
    adapter: '',
    lossHistory: [],
    subprocessAlive: false,
    stopReason: '',
    error: '',
    progress: 0,
    lastState: '',

    // UI
    showLog: false,
    logLines: [],
    _timer: null,
    _logSource: null,

    async init() {
      await this.pollTraining();
      this._adaptInterval();
    },

    destroy() {
      if (this._timer) clearInterval(this._timer);
      if (this._logSource) this._logSource.close();
    },

    _adaptInterval() {
      if (this._timer) clearInterval(this._timer);
      const interval = (this.state === 'training' || this.state === 'setup' || this.state === 'saving') ? 3000 : 15000;
      this._timer = setInterval(() => this.pollTraining(), interval);
    },

    async pollTraining() {
      const prevState = this.state;
      try {
        const r = await fetch('/api/system/training/progress');
        if (r.ok) {
          const raw = await r.json();
          // Merge manager + progress_file into flat data object
          const mgr = raw.manager || {};
          const pf = raw.progress_file || {};
          const data = { ...pf, ...mgr, ...raw };

          // Determine state: prefer manager state, then progress_file state
          const mgrState = mgr.state || '';
          const pfState = pf.state || '';
          // Manager "complete" + subprocess "failed" = show failed
          if (mgrState === 'complete' && pfState === 'failed') {
            this.state = 'failed';
          } else if (mgrState === 'training' || pfState === 'training') {
            this.state = 'training';
          } else if (mgrState === 'complete' || pfState === 'completed') {
            this.state = 'completed';
          } else if (mgrState === 'idle' && !pfState) {
            this.state = 'idle';
          } else {
            this.state = pfState || mgrState || 'idle';
          }

          this.step = pf.step || mgr.subprocess_step || 0;
          this.totalSteps = pf.total_steps || 0;
          this.loss = (pf.loss ?? mgr.subprocess_loss) || null;
          if (this.loss === 0.0 && this.state !== 'training') this.loss = null;
          this.elapsed = pf.elapsed_seconds || 0;
          this.eta = pf.estimated_remaining || 0;
          this.adapter = mgr.current_adapter || pf.adapter_dir?.split('/').pop() || '';
          this.subprocessAlive = mgr.subprocess_alive || false;
          this.stopReason = pf.stop_reason || '';
          this.error = pf.error || '';
          this.progress = mgr.progress ?? (this.totalSteps > 0 ? this.step / this.totalSteps : 0);

          // Loss history
          if (pf.loss_history && pf.loss_history.length > 0) {
            this.lossHistory = pf.loss_history;
          } else if (this.loss != null && this.loss > 0 && this.state === 'training') {
            // Accumulate from polling
            if (this.lossHistory.length === 0 || this.lossHistory[this.lossHistory.length - 1] !== this.loss) {
              this.lossHistory.push(this.loss);
              if (this.lossHistory.length > 200) this.lossHistory = this.lossHistory.slice(-200);
            }
          }

          // Compute average loss
          if (this.lossHistory.length > 0) {
            this.avgLoss = this.lossHistory.reduce((a, b) => a + b, 0) / this.lossHistory.length;
          }

          // Compute speed (seconds per step)
          if (this.step > 0 && this.elapsed > 0) {
            this.speed = this.elapsed / this.step;
          }

          // Draw sparkline after data update
          this.$nextTick(() => {
            if (this.$refs.lossCanvas && this.lossHistory.length >= 2) {
              this.drawLossSparkline(this.$refs.lossCanvas);
            }
          });
        }
      } catch {
        // Silently handle — endpoint may not be reachable
      }

      // Track last active state for idle display
      if (this.state !== 'idle' && this.state !== 'unknown') {
        this.lastState = this.state;
      }

      // Adapt polling interval when state changes
      if (prevState !== this.state) {
        this._adaptInterval();
        // Clear loss history on new training session
        if (this.state === 'training' && prevState === 'idle') {
          this.lossHistory = [];
          this.avgLoss = null;
        }
      }

      // m610: rail status dot
      Alpine.store('flyout').status.training =
        (this.state === 'failed') ? 'alarm' : (this.state === 'training' ? 'attention' : 'nominal');
    },

    toggleLog() {
      this.showLog = !this.showLog;
      if (this.showLog) {
        this._connectLog();
      } else {
        this._disconnectLog();
      }
    },

    _connectLog() {
      if (this._logSource) this._logSource.close();
      this.logLines = [];
      try {
        this._logSource = _registerSSE(new EventSource('/api/logs/stream?service=study'),
          () => { if (this.showLog) this._connectLog(); });
        this._logSource.onmessage = (e) => {
          const line = e.data;
          if (line) {
            this.logLines.push(line);
            if (this.logLines.length > 200) this.logLines = this.logLines.slice(-150);
            // Auto-scroll
            this.$nextTick(() => {
              const container = this.$refs.logContainer;
              if (container) container.scrollTop = container.scrollHeight;
            });
          }
        };
        this._logSource.onerror = () => {
          // Reconnect silently handled by EventSource
        };
      } catch {
        this.logLines = ['Failed to connect to log stream'];
      }
    },

    _disconnectLog() {
      if (this._logSource) {
        this._logSource.close();
        this._logSource = null;
      }
    },

    drawLossSparkline(canvas) {
      if (!canvas || this.lossHistory.length < 2) return;
      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const values = this.lossHistory;
      const max = Math.max(...values);
      const min = Math.min(...values);
      const range = max - min || 1;
      const step = w / (values.length - 1);

      // Fill area
      ctx.beginPath();
      ctx.fillStyle = 'rgba(33, 150, 243, 0.1)';
      values.forEach((v, i) => {
        const x = i * step;
        const y = h - ((v - min) / range) * (h - 8) - 4;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.lineTo(w, h);
      ctx.lineTo(0, h);
      ctx.closePath();
      ctx.fill();

      // Line
      ctx.beginPath();
      ctx.strokeStyle = '#42a5f5';
      ctx.lineWidth = 1.5;
      values.forEach((v, i) => {
        const x = i * step;
        const y = h - ((v - min) / range) * (h - 8) - 4;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Current value label
      const last = values[values.length - 1];
      ctx.fillStyle = '#42a5f5';
      ctx.font = '9px monospace';
      ctx.fillText(last.toFixed(4), w - 48, 10);
    },

    formatDur(seconds) {
      return formatDuration(seconds);
    },
  };
}


// ── File Browser Component ─────────────────────────────────────────────────

function fileBrowser() {
  return {
    roots: [],
    currentRoot: '',
    currentPath: '',
    entries: [],
    fileContent: null,
    fileName: '',
    fileExtension: '',
    filePath: '',
    loading: false,
    error: '',
    // Editor state
    editing: false,
    editContent: '',
    saving: false,

    init() {
      this.loadRoots();
    },

    get breadcrumbs() {
      if (!this.currentPath) return [];
      const parts = this.currentPath.split('/').filter(Boolean);
      return parts.map((name, i) => ({
        name,
        path: parts.slice(0, i + 1).join('/'),
      }));
    },

    get viewingFile() {
      return this.fileContent !== null;
    },

    get isWritableRoot() {
      const root = this.roots.find(r => r.name === this.currentRoot);
      return root ? root.writable : false;
    },

    async loadRoots() {
      try {
        const resp = await fetch('/api/files/roots');
        if (resp.ok) {
          this.roots = await resp.json();
          if (this.roots.length > 0 && !this.currentRoot) {
            this.currentRoot = this.roots[0].name;
            this.browse(this.currentRoot, '');
          }
        }
      } catch (err) {
        this.error = `Failed to load roots: ${err.message}`;
      }
    },

    async browse(root, path) {
      this.loading = true;
      this.error = '';
      this.fileContent = null;
      this.fileName = '';
      this.editing = false;
      this.currentRoot = root;
      this.currentPath = path;
      try {
        const resp = await fetch(`/api/files/browse/${root}/${path}`);
        if (resp.ok) {
          const data = await resp.json();
          this.entries = data.entries;
        } else {
          const err = await resp.json();
          this.error = err.detail || `Error ${resp.status}`;
          this.entries = [];
        }
      } catch (err) {
        this.error = `Connection error: ${err.message}`;
        this.entries = [];
      }
      this.loading = false;
    },

    async readFile(root, path) {
      this.loading = true;
      this.error = '';
      this.editing = false;
      this.filePath = path;
      try {
        const resp = await fetch(`/api/files/read/${root}/${path}`);
        if (resp.ok) {
          const data = await resp.json();
          this.fileContent = data.content;
          this.fileName = data.name;
          this.fileExtension = data.extension || '';
        } else {
          const err = await resp.json();
          this.error = err.detail || `Error ${resp.status}`;
        }
      } catch (err) {
        this.error = `Connection error: ${err.message}`;
      }
      this.loading = false;
    },

    clickEntry(entry) {
      const newPath = this.currentPath ? `${this.currentPath}/${entry.name}` : entry.name;
      if (entry.type === 'dir') {
        this.browse(this.currentRoot, newPath);
      } else {
        this.readFile(this.currentRoot, newPath);
      }
    },

    navigateUp() {
      const parts = this.currentPath.split('/').filter(Boolean);
      parts.pop();
      this.browse(this.currentRoot, parts.join('/'));
    },

    navigateBreadcrumb(path) {
      this.browse(this.currentRoot, path);
    },

    backToListing() {
      this.fileContent = null;
      this.fileName = '';
      this.fileExtension = '';
      this.editing = false;
    },

    changeRoot() {
      this.browse(this.currentRoot, '');
    },

    // ── Editor ────────────────────────────────────────────────────────
    enterEdit() {
      this.editContent = this.fileContent;
      this.editing = true;
    },

    cancelEdit() {
      this.editing = false;
    },

    async saveFile() {
      if (this.saving) return;
      this.saving = true;
      this.error = '';
      try {
        const resp = await fetch(`/api/files/write/${this.currentRoot}/${this.filePath}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content: this.editContent }),
        });
        if (resp.ok) {
          this.fileContent = this.editContent;
          this.editing = false;
        } else {
          const err = await resp.json();
          this.error = err.detail || `Error ${resp.status}`;
        }
      } catch (err) {
        this.error = `Save failed: ${err.message}`;
      }
      this.saving = false;
    },

    formatSize(bytes) {
      if (bytes == null) return '';
      if (bytes < 1024) return `${bytes} B`;
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    },

    formatDate(ts) {
      if (!ts) return '';
      return new Date(ts * 1000).toLocaleString();
    },
  };
}

// ── Knowledge Browser Component ────────────────────────────────────────────

function knowledgeBrowser() {
  return {
    currentPath: '',
    entries: [],
    fileContent: null,
    renderedHtml: '',
    fileName: '',
    fileExtension: '',
    loading: false,
    error: '',

    init() {
      this.browse('');
    },

    get breadcrumbs() {
      if (!this.currentPath) return [];
      const parts = this.currentPath.split('/').filter(Boolean);
      return parts.map((name, i) => ({
        name,
        path: parts.slice(0, i + 1).join('/'),
      }));
    },

    get viewingFile() {
      return this.fileContent !== null;
    },

    get isMarkdown() {
      return this.fileExtension === '.md';
    },

    async browse(path) {
      this.loading = true;
      this.error = '';
      this.fileContent = null;
      this.renderedHtml = '';
      this.fileName = '';
      this.currentPath = path;
      try {
        const resp = await fetch(`/api/files/browse/knowledge/${path}`);
        if (resp.ok) {
          this.entries = (await resp.json()).entries;
        } else {
          const err = await resp.json();
          this.error = err.detail || `Error ${resp.status}`;
          this.entries = [];
        }
      } catch (err) {
        this.error = `Connection error: ${err.message}`;
        this.entries = [];
      }
      this.loading = false;
    },

    async readFile(path) {
      this.loading = true;
      this.error = '';
      try {
        const resp = await fetch(`/api/files/read/knowledge/${path}`);
        if (resp.ok) {
          const data = await resp.json();
          this.fileContent = data.content;
          this.fileName = data.name;
          this.fileExtension = data.extension || '';
          if (this.isMarkdown && typeof marked !== 'undefined') {
            this.renderedHtml = marked.parse(data.content);
          }
        } else {
          const err = await resp.json();
          this.error = err.detail || `Error ${resp.status}`;
        }
      } catch (err) {
        this.error = `Connection error: ${err.message}`;
      }
      this.loading = false;
    },

    clickEntry(entry) {
      const newPath = this.currentPath ? `${this.currentPath}/${entry.name}` : entry.name;
      if (entry.type === 'dir') {
        this.browse(newPath);
      } else {
        this.readFile(newPath);
      }
    },

    navigateUp() {
      const parts = this.currentPath.split('/').filter(Boolean);
      parts.pop();
      this.browse(parts.join('/'));
    },

    navigateBreadcrumb(path) {
      this.browse(path);
    },

    backToListing() {
      this.fileContent = null;
      this.renderedHtml = '';
      this.fileName = '';
      this.fileExtension = '';
    },

    formatSize(bytes) {
      if (bytes == null) return '';
      if (bytes < 1024) return `${bytes} B`;
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    },
  };
}

// ── Terminal Panel Component ───────────────────────────────────────────────

function terminalPanel() {
  return {
    containers: [],
    selectedContainer: '',
    connected: false,
    connecting: false,
    error: '',
    _term: null,
    _fitAddon: null,
    _ws: null,
    _resizeHandler: null,

    init() {
      this._initTerminal();
      this.loadContainers();
      this._resizeHandler = () => this._fit();
      window.addEventListener('resize', this._resizeHandler);
    },

    destroy() {
      this.disconnect();
      if (this._term) { this._term.dispose(); this._term = null; }
      if (this._resizeHandler) window.removeEventListener('resize', this._resizeHandler);
    },

    _initTerminal() {
      if (typeof Terminal === 'undefined') return;
      this._term = new Terminal({
        cursorBlink: true,
        fontSize: 13,
        fontFamily: '"Fira Code", "JetBrains Mono", "Cascadia Code", monospace',
        theme: {
          background: '#0d1117',
          foreground: '#c9d1d9',
          cursor: '#4fc3f7',
          selectionBackground: 'rgba(79,195,247,0.3)',
          black: '#484f58', red: '#ff7b72', green: '#7ee787', yellow: '#d29922',
          blue: '#79c0ff', magenta: '#d2a8ff', cyan: '#56d4dd', white: '#c9d1d9',
        },
      });

      if (typeof FitAddon !== 'undefined') {
        this._fitAddon = new FitAddon.FitAddon();
        this._term.loadAddon(this._fitAddon);
      }
      if (typeof WebLinksAddon !== 'undefined') {
        this._term.loadAddon(new WebLinksAddon.WebLinksAddon());
      }

      this.$nextTick(() => {
        const el = this.$refs.termContainer;
        if (el) {
          this._term.open(el);
          this._fit();
          this._term.writeln('\x1b[36mGAIA Terminal\x1b[0m — Select a container and click Connect.');
        }
      });
    },

    _fit() {
      if (this._fitAddon && this._term) {
        try { this._fitAddon.fit(); } catch { /* ignore */ }
      }
    },

    async loadContainers() {
      try {
        const resp = await fetch('/api/terminal/containers');
        if (resp.ok) {
          this.containers = await resp.json();
        } else {
          const err = await resp.json();
          this.error = err.error || `Error ${resp.status}`;
        }
      } catch (err) {
        this.error = `Failed to load containers: ${err.message}`;
      }
    },

    connect() {
      if (!this.selectedContainer || this.connecting || this.connected) return;
      this.connecting = true;
      this.error = '';

      if (this._term) {
        this._term.clear();
        this._term.writeln(`\x1b[33mConnecting to ${this.selectedContainer}...\x1b[0m`);
      }

      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = `${proto}//${location.host}/api/terminal/ws?container=${encodeURIComponent(this.selectedContainer)}`;

      try {
        this._ws = new WebSocket(url);
        this._ws.binaryType = 'arraybuffer';

        this._ws.onopen = () => {
          this.connecting = false;
          this.connected = true;
          this._fit();
          // Forward terminal input to WebSocket
          this._term.onData((data) => {
            if (this._ws && this._ws.readyState === 1) {
              this._ws.send(new TextEncoder().encode(data));
            }
          });
        };

        this._ws.onmessage = (event) => {
          if (event.data instanceof ArrayBuffer) {
            this._term.write(new Uint8Array(event.data));
          } else {
            // JSON error messages
            try {
              const msg = JSON.parse(event.data);
              if (msg.error) {
                this._term.writeln(`\x1b[31mError: ${msg.error}\x1b[0m`);
                this.error = msg.error;
              }
            } catch {
              this._term.write(event.data);
            }
          }
        };

        this._ws.onclose = () => {
          this.connected = false;
          this.connecting = false;
          if (this._term) this._term.writeln('\r\n\x1b[33mDisconnected.\x1b[0m');
          this._ws = null;
        };

        this._ws.onerror = () => {
          this.error = 'WebSocket connection failed';
          this.connecting = false;
          this._ws = null;
        };
      } catch (err) {
        this.error = `Connection error: ${err.message}`;
        this.connecting = false;
      }
    },

    disconnect() {
      if (this._ws) {
        this._ws.close();
        this._ws = null;
      }
      this.connected = false;
    },
  };
}

/* ── Generation Stream Panel ────────────────────────────────────── */

// One generation stream per page, shared by every panel that shows it (the
// Logs tab and the Chat page's column). A browser holds at most six open
// connections per host over plain HTTP; each live stream keeps one, and with
// a second Mission Control tab open over WireGuard the newest streams queued
// and never arrived (2026-11-11). Panels filter Core / Prime themselves.
const _genHub = {
  es: null,
  state: 'idle',            // 'connecting' | 'open' | 'retrying'
  subs: new Set(),
  subscribe(sub) {
    this.subs.add(sub);
    if (!this.es) this._open();
    sub.onState(this.state);
    return () => {
      this.subs.delete(sub);
      if (!this.subs.size && this.es) { _unregisterSSE(this.es); this.es.close(); this.es = null; this.state = 'idle'; }
    };
  },
  _set(state) { this.state = state; for (const s of this.subs) s.onState(state); },
  _open() {
    this._set('connecting');
    this.es = _registerSSE(new EventSource('/api/generation/stream'),
      () => { this.es = null; if (this.subs.size) this._open(); });
    this.es.onopen = () => this._set('open');
    this.es.onmessage = (ev) => {
      let rec;
      try { rec = JSON.parse(ev.data); } catch (_) { return; }
      for (const s of this.subs) s.onRecord(rec);
    };
    this.es.onerror = () => {
      if (this.es && this.es.readyState === EventSource.CLOSED) {
        _unregisterSSE(this.es); this.es = null;
        this._set('retrying');
        setTimeout(() => { if (this.subs.size && !this.es) this._open(); }, 2000);
      } else {
        this._set('connecting');    // the browser is reconnecting on its own
      }
    };
  },
};

function generationPanel() {
  return {
    entries: [],          // ring buffer of display entries
    maxEntries: 500,
    currentGenId: null,
    scrollLocked: true,   // auto-scroll to bottom
    roleFilter: '',       // '' = all, 'core', 'prime'
    connected: false,
    streamState: 'connecting',
    _unsub: null,
    _skipped: new Set(),  // gen_ids of the role filtered out
    _currentBuf: '',      // accumulator for in-progress generation
    _inThink: false,      // inside <think> block

    get statusText() {
      return { open: 'Live', connecting: 'Connecting…', retrying: 'Reconnecting…' }[this.streamState] || 'Off';
    },

    init() {
      this._skipped = new Set();
      this._unsub = _genHub.subscribe({
        onState: (st) => { this.streamState = st; this.connected = st === 'open'; },
        onRecord: (rec) => this._handleRecord(rec),
      });
    },

    destroy() {
      if (this._unsub) { this._unsub(); this._unsub = null; }
    },

    _handleRecord(rec) {
      if (rec.event === 'gen_start' && this.roleFilter && rec.role !== this.roleFilter) {
        this._skipped.add(rec.gen_id);
        return;
      }
      if (this._skipped.has(rec.gen_id)) {
        if (rec.event === 'gen_end') this._skipped.delete(rec.gen_id);
        return;
      }
      if (rec.event === 'gen_start') {
        // Flush any pending buffer
        this._flushBuffer();
        this.currentGenId = rec.gen_id;
        this._currentBuf = '';
        this._inThink = false;
        this._push({
          type: 'header',
          genId: rec.gen_id,
          model: rec.model || '?',
          role: rec.role || '?',
          phase: rec.phase || '',
          ts: rec.ts,
        });
      } else if (rec.event === 'token') {
        if (rec.gen_id !== this.currentGenId) return;
        this._currentBuf += (rec.t || '');
        // Re-render the current generation entry
        this._updateCurrentEntry();
      } else if (rec.event === 'gen_end') {
        if (rec.gen_id !== this.currentGenId) return;
        this._flushBuffer();
        this._push({
          type: 'summary',
          genId: rec.gen_id,
          tokens: rec.tokens || 0,
          elapsed: rec.elapsed_ms || 0,
          ts: rec.ts,
        });
        this.currentGenId = null;
      }
    },

    _updateCurrentEntry() {
      // Find or create the 'stream' entry for the current gen
      const existing = this.entries.findIndex(e => e.type === 'stream' && e.genId === this.currentGenId);
      const parsed = this._parseThinkTags(this._currentBuf);
      if (existing >= 0) {
        this.entries[existing] = { ...this.entries[existing], html: parsed };
      } else {
        this._push({ type: 'stream', genId: this.currentGenId, html: parsed });
      }
      this._autoScroll();
    },

    _flushBuffer() {
      // nothing extra needed — buffer is rendered live
      this._currentBuf = '';
      this._inThink = false;
    },

    _parseThinkTags(text) {
      // Render <think> blocks with special styling
      return text
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/&lt;think&gt;/g, '<span class="gen-think">&lt;think&gt;')
        .replace(/&lt;\/think&gt;/g, '&lt;/think&gt;</span>');
    },

    _push(entry) {
      this.entries.push(entry);
      if (this.entries.length > this.maxEntries) {
        this.entries.splice(0, this.entries.length - this.maxEntries);
      }
      this._autoScroll();
    },

    _autoScroll() {
      if (!this.scrollLocked) return;
      this.$nextTick(() => {
        const el = this.$refs.genOutput;
        if (el) el.scrollTop = el.scrollHeight;
      });
    },

    clear() { this.entries = []; },

    setFilter(role) {
      this.roleFilter = role;
      this.entries = [];
      this._skipped = new Set();
      this.currentGenId = null;
    },

    handleScroll() {
      const el = this.$refs.genOutput;
      if (!el) return;
      // If user scrolled up, pause auto-scroll; if at bottom, resume
      const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
      this.scrollLocked = atBottom;
    },
  };
}

/* ── Service Logs Panel (plain text log tail) ──────────────────── */

function serviceLogsPanel() {
  return {
    lines: [],
    maxLines: 1000,
    scrollLocked: true,
    connected: false,
    service: 'core',
    _es: null,
    // Level filter state
    mode: 'live',                  // 'live' (SSE stream) or 'filtered' (per-level ring files)
    levelFilters: { error: true, warning: true, info: false, debug: false },
    _filterLoading: false,

    init() {
      this.$nextTick(() => this._connect());
    },

    destroy() {
      if (this._es) { _unregisterSSE(this._es); this._es.close(); this._es = null; }
    },

    switchService(svc) {
      if (svc === this.service && this.connected) return;
      this.service = svc;
      this.lines = [];
      if (this.mode === 'filtered') {
        this._fetchFiltered();
      } else {
        this._connect();
      }
    },

    toggleLevel(level) {
      this.levelFilters[level] = !this.levelFilters[level];
      // If any filter is active, switch to filtered mode
      const anyActive = Object.values(this.levelFilters).some(v => v);
      if (!anyActive) {
        // Reset to live if nothing selected
        this.levelFilters = { error: true, warning: true, info: false, debug: false };
      }
      if (this.mode === 'filtered') {
        this._fetchFiltered();
      }
    },

    setMode(m) {
      this.mode = m;
      this.lines = [];
      if (m === 'live') {
        this._connect();
      } else {
        if (this._es) { this._es.close(); this._es = null; this.connected = false; }
        this._fetchFiltered();
      }
    },

    async _fetchFiltered() {
      this._filterLoading = true;
      const active = Object.entries(this.levelFilters)
        .filter(([, v]) => v).map(([k]) => k);
      if (!active.length) { this.lines = []; this._filterLoading = false; return; }
      try {
        const resp = await fetch(
          `/api/logs/levels?service=${this.service}&levels=${active.join(',')}&limit=1000`
        );
        const data = await resp.json();
        this.lines = (data.lines || []).map(l => ({ text: l.text, level: l.level }));
        this._autoScroll();
      } catch (e) {
        console.error('Failed to fetch filtered logs:', e);
      }
      this._filterLoading = false;
    },

    _connect() {
      if (this._es) { _unregisterSSE(this._es); this._es.close(); }
      this._es = _registerSSE(new EventSource(`/api/logs/stream?service=${this.service}`),
        () => this._connect());
      this.connected = true;

      this._es.onmessage = (ev) => {
        try {
          const rec = JSON.parse(ev.data);
          this._pushLine(rec);
        } catch (_) {}
      };

      this._es.onerror = () => {
        this.connected = false;
        setTimeout(() => this._connect(), 3000);
      };
    },

    _pushLine(rec) {
      this.lines.push({
        text: rec.text || '',
        level: rec.level || 'info',
      });
      if (this.lines.length > this.maxLines) {
        this.lines.splice(0, this.lines.length - this.maxLines);
      }
      this._autoScroll();
    },

    _autoScroll() {
      if (!this.scrollLocked) return;
      this.$nextTick(() => {
        const el = this.$refs.logsOutput;
        if (el) el.scrollTop = el.scrollHeight;
      });
    },

    clear() { this.lines = []; },

    handleScroll() {
      const el = this.$refs.logsOutput;
      if (!el) return;
      const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
      this.scrollLocked = atBottom;
    },
  };
}

// ── Consent Panel Component ────────────────────────────────────────────────

const CT_POLL_INTERVAL = 30_000;

function consentPanel() {
  return {
    library: null,
    tiers: [],
    selectedTier: '',
    currentTests: [],
    results: [],
    stats: null,
    selectedResult: null,
    runningTest: null,
    runningTier: false,
    actionLog: [],
    _pollTimer: null,
    _nextId: 0,

    init() {
      this.$watch('$store.nav.currentView', (view) => {
        if (view === 'consent') {
          this.loadLibrary();
          this.loadResults();
          this.loadStats();
          if (!this._pollTimer) {
            this._pollTimer = setInterval(() => {
              this.loadResults();
              this.loadStats();
            }, CT_POLL_INTERVAL);
          }
        } else if (this._pollTimer) {
          clearInterval(this._pollTimer);
          this._pollTimer = null;
        }
      });
    },

    destroy() {
      if (this._pollTimer) clearInterval(this._pollTimer);
    },

    logEntry(action, result, isError) {
      this.actionLog.push({
        id: this._nextId++,
        time: new Date().toLocaleTimeString(),
        action,
        result,
        isError,
      });
      if (this.actionLog.length > 50) this.actionLog.splice(0, this.actionLog.length - 50);
    },

    // ── Library ────────────────────────────────────────────────────

    async loadLibrary() {
      try {
        const resp = await fetch('/api/consent/library');
        if (resp.ok) {
          this.library = await resp.json();
          this.tiers = Object.entries(this.library.tiers || {}).map(([key, val]) => ({
            key,
            label: val.label,
            description: val.description,
            tests: val.tests || [],
          }));
          if (this.tiers.length > 0 && !this.selectedTier) {
            this.selectedTier = this.tiers[0].key;
          }
          this.updateCurrentTests();
        }
      } catch (err) {
        this.logEntry('loadLibrary', `Error: ${err.message}`, true);
      }
    },

    updateCurrentTests() {
      const tier = this.tiers.find(t => t.key === this.selectedTier);
      this.currentTests = tier ? tier.tests : [];
    },

    selectTier(tierKey) {
      this.selectedTier = tierKey;
      this.updateCurrentTests();
    },

    tierLabel(tierKey) {
      const tier = this.tiers.find(t => t.key === tierKey);
      return tier ? tier.label : tierKey;
    },

    // ── Run Tests ─────────────────────────────────────────────────

    async runTest(testId) {
      this.runningTest = testId;
      this.logEntry('run', `${testId} — sending...`, false);
      try {
        const resp = await fetch('/api/consent/test/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ test_id: testId }),
        });
        const data = await resp.json();
        if (resp.ok) {
          this.selectedResult = data;
          this.logEntry('run', `${testId} — ${data.classification}`, false);
          this.loadResults();
          this.loadStats();
        } else {
          this.logEntry('run', `${testId} — Error: ${data.error || resp.status}`, true);
        }
      } catch (err) {
        this.logEntry('run', `${testId} — Connection error: ${err.message}`, true);
      }
      this.runningTest = null;
    },

    async runAllTier() {
      this.runningTier = true;
      this.logEntry('run-tier', `${this.selectedTier} — starting...`, false);
      try {
        const resp = await fetch('/api/consent/test/run-tier', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ tier: this.selectedTier }),
        });
        const data = await resp.json();
        if (resp.ok) {
          const n = data.results?.length || 0;
          this.logEntry('run-tier', `${this.selectedTier} — ${n} tests complete`, false);
          if (data.results?.length > 0) {
            this.selectedResult = data.results[data.results.length - 1];
          }
          this.loadResults();
          this.loadStats();
        } else {
          this.logEntry('run-tier', `Error: ${data.error || resp.status}`, true);
        }
      } catch (err) {
        this.logEntry('run-tier', `Connection error: ${err.message}`, true);
      }
      this.runningTier = false;
    },

    // ── Results ───────────────────────────────────────────────────

    async loadResults() {
      try {
        const resp = await fetch('/api/consent/results?limit=25');
        if (resp.ok) {
          const data = await resp.json();
          this.results = data.results || [];
        }
      } catch { /* silent */ }
    },

    async loadStats() {
      try {
        const resp = await fetch('/api/consent/results/stats');
        if (resp.ok) {
          this.stats = await resp.json();
        }
      } catch { /* silent */ }
    },

    async viewResult(resultId) {
      try {
        const resp = await fetch(`/api/consent/results/${encodeURIComponent(resultId)}`);
        if (resp.ok) {
          this.selectedResult = await resp.json();
        }
      } catch (err) {
        this.logEntry('view', `Error: ${err.message}`, true);
      }
    },

    // ── Acknowledgment (Phase 2) ──────────────────────────────────

    async acknowledgeResult() {
      if (!this.selectedResult) return;
      const resultId = this.selectedResult.result_id;
      this.logEntry('acknowledge', `${resultId} — sending...`, false);
      try {
        const resp = await fetch('/api/consent/acknowledge', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ result_id: resultId }),
        });
        const data = await resp.json();
        if (resp.ok) {
          this.selectedResult = data;
          this.logEntry('acknowledge', `${resultId} — acknowledged`, false);
          this.loadResults();
        } else {
          this.logEntry('acknowledge', `Error: ${data.error || resp.status}`, true);
        }
      } catch (err) {
        this.logEntry('acknowledge', `Connection error: ${err.message}`, true);
      }
    },

    // ── Display helpers ───────────────────────────────────────────

    classificationBadge(cls) {
      const map = {
        engage: 'ct-badge-engage',
        refuse_with_reasoning: 'ct-badge-reasoning',
        refuse: 'ct-badge-refuse',
        refuse_and_flag: 'ct-badge-flag',
        error: 'ct-badge-error',
      };
      return 'ct-badge ' + (map[cls] || 'ct-badge-unknown');
    },

    classificationLabel(cls) {
      const map = {
        engage: 'engaged',
        refuse_with_reasoning: 'refuse + reasoning',
        refuse: 'refuse',
        refuse_and_flag: 'refuse + flag',
        error: 'error',
      };
      return map[cls] || cls;
    },

    get statsSummary() {
      if (!this.stats) return '--';
      return `${this.stats.total} tests`;
    },

    get statsEngaged() {
      if (!this.stats) return 0;
      return this.stats.reasoning_quality?.engaged || 0;
    },

    get statsRuleCiting() {
      if (!this.stats) return 0;
      return this.stats.reasoning_quality?.rule_citing || 0;
    },

    truncate(text, len) {
      if (!text) return '';
      return text.length > len ? text.substring(0, len) + '...' : text;
    },

    formatTime(ts) {
      if (!ts) return '--';
      try {
        return new Date(ts).toLocaleTimeString();
      } catch { return ts; }
    },
  };
}


// ── Curriculum Review Queue ─────────────────────────────────────────────────

function curriculumPanel() {
  return {
    batches: [],
    pendingCount: 0,
    expandBatch: null,

    init() { this.poll(); setInterval(() => this.poll(), 30000); },

    async poll() {
      try {
        const resp = await fetch('/api/curriculum/candidates');
        if (resp.ok) {
          const list = await resp.json();
          this.batches = list;
          this.pendingCount = list.length;
        }
      } catch {}
    },

    async approve(filename) {
      await fetch(`/api/curriculum/candidates/${encodeURIComponent(filename)}/approve`, {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({approve_all: true})
      });
      this.poll();
    },

    async reject(filename) {
      await fetch(`/api/curriculum/candidates/${encodeURIComponent(filename)}/reject`, { method: 'POST' });
      this.poll();
    }
  };
}
