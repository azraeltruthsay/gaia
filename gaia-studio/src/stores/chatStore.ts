import { create } from 'zustand';
import { api, DASHBOARD_HEADERS } from '@/lib/api';
import { subscribeAutonomous } from './telemetryStore';

export type ChatMessageType = 'user' | 'gaia' | 'gaia-streaming' | 'gaia-auto' | 'system';

export interface ChatMessage {
  id: string;
  type: ChatMessageType;
  text: string;
  ts: string;
  editedAt?: string;
  images?: Array<{ name: string; preview: string }>;
}

export interface Conversation {
  id: string;
  sessionId: string;
  title: string;
  messages: ChatMessage[];
  contextMode: 'isolated' | 'pooled';
  joinedFrom: string[];
  createdAt: string;
  updatedAt: string;
}

const STORAGE_KEY = 'gaia_studio_conversations_v1';
const LEGACY_KEY = 'gaia_conversations';
const MAX_MSGS_PER_CONV = 200;

function hex8(): string {
  return Math.random().toString(16).slice(2, 10);
}

export interface NdjsonChunk {
  type?: string;
  value?: string;
  waited_s?: number;
  error_code?: string;
}

/**
 * Pure NDJSON line parser used by both runtime streaming and unit tests.
 */
export function parseNdjsonChunk(line: string): NdjsonChunk | null {
  const trimmed = line.trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed) as NdjsonChunk;
  } catch {
    return null;
  }
}

function loadInitialConversations(): { conversations: Record<string, Conversation>; activeId: string } {
  try {
    const raw = localStorage.getItem(STORAGE_KEY) || localStorage.getItem(LEGACY_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as { conversations?: Record<string, Conversation>; activeId?: string };
      if (parsed.conversations && Object.keys(parsed.conversations).length > 0) {
        const ids = Object.keys(parsed.conversations);
        const activeId = parsed.activeId && parsed.conversations[parsed.activeId] ? parsed.activeId : ids[0];
        return { conversations: parsed.conversations, activeId };
      }
    }
  } catch {
    // start fresh
  }

  const id = `conv_${hex8()}`;
  const now = new Date().toISOString();
  return {
    activeId: id,
    conversations: {
      [id]: {
        id,
        sessionId: `web_${hex8()}`,
        title: 'General',
        messages: [
          {
            id: `msg_${hex8()}`,
            type: 'system',
            text: 'GAIA Studio online — connected to the Sovereign Duality platform.',
            ts: now,
          },
        ],
        contextMode: 'pooled',
        joinedFrom: [],
        createdAt: now,
        updatedAt: now,
      },
    },
  };
}

function persist(conversations: Record<string, Conversation>, activeId: string): void {
  try {
    // Strip heavy base64 previews beyond the last 8 messages before persisting
    const slim: Record<string, Conversation> = {};
    for (const [k, conv] of Object.entries(conversations)) {
      slim[k] = {
        ...conv,
        messages: conv.messages.slice(-MAX_MSGS_PER_CONV).map((m, idx, arr) =>
          idx < arr.length - 8 && m.images ? { ...m, images: undefined } : m,
        ),
      };
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ conversations: slim, activeId }));
  } catch {
    // ignore quota exceeded
  }
}

export interface ChatStoreState {
  conversations: Record<string, Conversation>;
  activeId: string;
  sending: boolean;
  restingGear: '1' | '2' | null;
  gearBusy: boolean;

  createConversation: (title?: string) => string;
  switchConversation: (id: string) => void;
  deleteConversation: (id: string) => void;
  renameConversation: (id: string, title: string) => void;
  setContextMode: (id: string, mode: 'isolated' | 'pooled') => void;
  joinContext: (targetId: string, sourceId: string) => void;
  addToPool: (id: string) => Promise<void>;
  clearHistory: () => void;
  addMessage: (text: string, type: ChatMessageType, images?: Array<{ name: string; preview: string }>) => string;
  sendMessage: (
    text: string,
    opts?: { images?: Array<{ file: File; name: string; preview: string }>; audio?: { file: File; name: string; durationLabel: string } | null },
  ) => Promise<void>;
  loadRestingGear: () => Promise<void>;
  /** Stop the reply she's writing in the active conversation (yj81.1). */
  stopReply: () => Promise<boolean>;
  setRestingGear: (gear: '1' | '2') => Promise<void>;
}

const boot = loadInitialConversations();

export const useChatStore = create<ChatStoreState>((set, get) => ({
  conversations: boot.conversations,
  activeId: boot.activeId,
  sending: false,
  restingGear: null,
  gearBusy: false,

  createConversation: (title = 'New conversation') => {
    const id = `conv_${hex8()}`;
    const now = new Date().toISOString();
    const conv: Conversation = {
      id,
      sessionId: `web_${hex8()}`,
      title,
      messages: [],
      contextMode: 'pooled',
      joinedFrom: [],
      createdAt: now,
      updatedAt: now,
    };
    const next = { ...get().conversations, [id]: conv };
    set({ conversations: next, activeId: id });
    persist(next, id);
    return id;
  },

  switchConversation: (id) => {
    if (!get().conversations[id]) return;
    set({ activeId: id });
    persist(get().conversations, id);
  },

  deleteConversation: (id) => {
    const next = { ...get().conversations };
    delete next[id];
    const remaining = Object.values(next).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
    if (remaining.length > 0) {
      set({ conversations: next, activeId: remaining[0].id });
      persist(next, remaining[0].id);
    } else {
      set({ conversations: next });
      get().createConversation('General');
    }
  },

  renameConversation: (id, title) => {
    const conv = get().conversations[id];
    if (!conv) return;
    const next = {
      ...get().conversations,
      [id]: { ...conv, title, updatedAt: new Date().toISOString() },
    };
    set({ conversations: next });
    persist(next, get().activeId);
  },

  setContextMode: (id, contextMode) => {
    const conv = get().conversations[id];
    if (!conv) return;
    const next = { ...get().conversations, [id]: { ...conv, contextMode } };
    set({ conversations: next });
    persist(next, get().activeId);
  },

  joinContext: (targetId, sourceId) => {
    const target = get().conversations[targetId];
    const source = get().conversations[sourceId];
    if (!target || !source) return;
    const joinedFrom = Array.from(new Set([...target.joinedFrom, source.sessionId]));
    const next = {
      ...get().conversations,
      [targetId]: { ...target, joinedFrom },
    };
    set({ conversations: next });
    get().addMessage(`Joined context from "${source.title}".`, 'system');
  },

  addToPool: async (id) => {
    const conv = get().conversations[id];
    if (!conv) return;
    try {
      await api.addConversationToPool(conv.sessionId);
      get().addMessage('Conversation summary added to shared context pool.', 'system');
    } catch (e) {
      get().addMessage(`Context pool update failed: ${(e as Error).message}`, 'system');
    }
  },

  clearHistory: () => {
    const id = get().activeId;
    const conv = get().conversations[id];
    if (!conv) return;
    const next = {
      ...get().conversations,
      [id]: { ...conv, messages: [], updatedAt: new Date().toISOString() },
    };
    set({ conversations: next });
    persist(next, id);
  },

  addMessage: (text, type, images) => {
    const id = get().activeId;
    const conv = get().conversations[id];
    const msgId = `msg_${hex8()}`;
    if (!conv) return msgId;
    const now = new Date().toISOString();
    const updated: Conversation = {
      ...conv,
      updatedAt: now,
      messages: [...conv.messages, { id: msgId, type, text, ts: now, images }].slice(-MAX_MSGS_PER_CONV),
    };
    const next = { ...get().conversations, [id]: updated };
    set({ conversations: next });
    persist(next, id);
    return msgId;
  },

  sendMessage: async (rawText, opts) => {
    const text = rawText.trim();
    const images = opts?.images || [];
    const audio = opts?.audio || null;
    if ((!text && images.length === 0 && !audio) || get().sending) return;

    const activeId = get().activeId;
    const conv = get().conversations[activeId];
    if (!conv) return;

    const isFirstUser = conv.messages.filter((m) => m.type === 'user').length === 0;
    const displayText =
      text ||
      (audio
        ? `[audio: ${audio.name} (${audio.durationLabel})]`
        : images.length === 1
          ? `[image: ${images[0].name}]`
          : `[${images.length} images]`);

    get().addMessage(
      displayText,
      'user',
      images.length > 0 ? images.map((im) => ({ name: im.name, preview: im.preview })) : undefined,
    );

    if (isFirstUser) {
      const autoTitle = displayText.slice(0, 42) + (displayText.length > 42 ? '…' : '');
      get().renameConversation(activeId, autoTitle);
    }

    set({ sending: true });

    const updateStreamMsg = (msgId: string, patch: Partial<ChatMessage>) => {
      set((s) => {
        const c = s.conversations[activeId];
        if (!c) return s;
        const msgs = c.messages.map((m) => (m.id === msgId ? { ...m, ...patch } : m));
        return {
          conversations: {
            ...s.conversations,
            [activeId]: { ...c, messages: msgs, updatedAt: new Date().toISOString() },
          },
        };
      });
    };

    let streamMsgId = get().addMessage('', 'gaia-streaming');

    try {
      const headers: Record<string, string> = {
        ...DASHBOARD_HEADERS,
        'X-Session-ID': conv.sessionId,
        'X-Context-Pool': conv.contextMode === 'pooled' ? 'true' : 'false',
      };

      let resp: Response;
      if (images.length > 0 || audio) {
        const fd = new FormData();
        fd.append('text', text);
        for (const im of images) fd.append('files', im.file, im.name);
        if (audio) fd.append('files', audio.file, audio.name);
        resp = await fetch('/process_user_input_multipart', {
          method: 'POST',
          headers,
          body: fd,
          signal: AbortSignal.timeout(300_000),
        });
      } else {
        resp = await fetch(`/process_user_input?user_input=${encodeURIComponent(text)}`, {
          method: 'POST',
          headers,
          signal: AbortSignal.timeout(300_000),
        });
      }

      if (!resp.ok || !resp.body) {
        updateStreamMsg(streamMsgId, { type: 'system', text: `Error ${resp.status}: ${resp.statusText}` });
        set({ sending: false });
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let responseText = '';
      let replyDone = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const line of lines) {
          const chunk = parseNdjsonChunk(line);
          if (!chunk) continue;

          if (chunk.type === 'reply_done') {
            updateStreamMsg(streamMsgId, { type: 'gaia', text: responseText.trim() || '(no response)' });
            persist(get().conversations, activeId);
            set({ sending: false });
            replyDone = true;
            responseText = '';
            continue;
          }

          if (chunk.type === 'retract') {
            responseText = '';
            updateStreamMsg(streamMsgId, { text: '' });
            continue;
          }

          if (chunk.type === 'status') {
            if (!responseText) {
              const statusText =
                chunk.value === 'awake'
                  ? ''
                  : chunk.value === 'waking'
                    ? `GAIA was asleep — waking up… (${chunk.waited_s || 0}s)`
                    : chunk.value || '';
              updateStreamMsg(streamMsgId, { text: statusText });
            }
            continue;
          }

          if (chunk.type === 'token') {
            if (replyDone) {
              streamMsgId = get().addMessage('', 'gaia-streaming');
              replyDone = false;
            }
            responseText += chunk.value || '';
            updateStreamMsg(streamMsgId, { text: responseText });
          } else if (chunk.type === 'final') {
            responseText = chunk.value || responseText;
            updateStreamMsg(streamMsgId, { text: responseText });
          } else if (chunk.type === 'error') {
            updateStreamMsg(streamMsgId, { type: 'system', text: `Error: ${chunk.value || 'unknown'}` });
            set({ sending: false });
            return;
          }
        }
      }

      const currentMsg = get().conversations[activeId]?.messages.find((m) => m.id === streamMsgId);
      if (currentMsg && currentMsg.type === 'gaia-streaming') {
        updateStreamMsg(streamMsgId, { type: 'gaia', text: responseText.trim() || '(no response)' });
      }
      persist(get().conversations, activeId);
    } catch (err) {
      updateStreamMsg(streamMsgId, { type: 'system', text: `Connection error: ${(err as Error).message}` });
    } finally {
      set({ sending: false });
    }
  },

  stopReply: async () => {
    const conv = get().conversations[get().activeId];
    if (!conv) return false;
    try {
      const r = await api.stopReply(conv.sessionId);
      return Boolean(r?.stopped);
    } catch {
      return false;
    }
  },

  loadRestingGear: async () => {
    try {
      const r = await api.getRestingGear();
      if (r.gear === '1' || r.gear === '2') set({ restingGear: r.gear });
    } catch {
      // ignore if orchestrator unreachable
    }
  },

  setRestingGear: async (gear) => {
    if (get().gearBusy || get().restingGear === gear) return;
    set({ gearBusy: true });
    try {
      const r = await api.setRestingGear(gear);
      if (r.ok) {
        set({ restingGear: gear });
        const who = gear === '1' ? 'Core on GPU is her voice' : 'Prime on GPU is her voice';
        get().addMessage(`Resting gear ${gear}: ${who}.${r.shifting_to ? ' Shifting now.' : ''}`, 'system');
      } else {
        get().addMessage(`Couldn't change gear: ${r.error || 'unknown error'}`, 'system');
      }
    } catch (e) {
      get().addMessage(`Couldn't change gear: ${(e as Error).message}`, 'system');
    } finally {
      set({ gearBusy: false });
    }
  },
}));

// Wire autonomous GAIA messages & live message edits from Telemetry Hub
subscribeAutonomous((rec) => {
  const store = useChatStore.getState();
  if (rec.type === 'edit' && rec.session_id && rec.new_text) {
    const match = Object.values(store.conversations).find((c) => c.sessionId === rec.session_id);
    if (!match) return;
    const msgs = match.messages.slice();
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i];
      if ((m.type === 'gaia' || m.type === 'gaia-auto') && (!rec.containing || m.text.includes(rec.containing))) {
        msgs[i] = { ...m, text: rec.new_text, editedAt: new Date().toISOString() };
        const next = { ...store.conversations, [match.id]: { ...match, messages: msgs } };
        useChatStore.setState({ conversations: next });
        persist(next, store.activeId);
        break;
      }
    }
    return;
  }

  if (!rec.text) return;
  if (rec.session_id) {
    const match = Object.values(store.conversations).find((c) => c.sessionId === rec.session_id);
    if (!match) return;
    const now = new Date().toISOString();
    const updated: Conversation = {
      ...match,
      updatedAt: now,
      messages: [...match.messages, { id: `msg_${hex8()}`, type: 'gaia-auto' as const, text: rec.text, ts: now }].slice(
        -MAX_MSGS_PER_CONV,
      ),
    };
    const next = { ...store.conversations, [match.id]: updated };
    useChatStore.setState({ conversations: next });
    persist(next, store.activeId);
  } else {
    store.addMessage(rec.text, 'gaia-auto');
  }
});
