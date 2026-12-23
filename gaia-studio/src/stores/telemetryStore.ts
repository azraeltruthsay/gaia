import { create } from 'zustand';
import type {
  TrainingSnapshot,
  ActivationRecord,
  AffectSnapshot,
  AudioEventRecord,
  AudioSnapshot,
  AutonomousRecord,
  ConsciousnessTierState,
  DoctorStatus,
  GenerationRecord,
  LifecycleState,
  SerenityStatus,
  ServiceHealth,
  TelemetryMessage,
  TelemetrySnapshot,
} from '../../server/types';
import { computeExpressionState, type ExpressionState } from './expressionStore';
import { useLayoutStore } from './layoutStore';
import { observePeak, peakEnergy } from '@/lib/activationScale';

export interface GenerationEntry {
  id: string;
  genId: string;
  type: 'header' | 'stream' | 'summary';
  role?: string;
  model?: string;
  phase?: string;
  source?: string;
  ts?: string;
  text?: string;
  tokens?: number;
  elapsedMs?: number;
}

export interface AudioLogItem {
  id: number;
  time: string;
  text: string;
  kind: string;
}

type ActivationListener = (rec: ActivationRecord) => void;
type AutonomousListener = (rec: AutonomousRecord) => void;

const activationListeners = new Set<ActivationListener>();
const autonomousListeners = new Set<AutonomousListener>();

export function subscribeActivations(fn: ActivationListener): () => void {
  activationListeners.add(fn);
  return () => activationListeners.delete(fn);
}

export function subscribeAutonomous(fn: AutonomousListener): () => void {
  autonomousListeners.add(fn);
  return () => autonomousListeners.delete(fn);
}

export interface TelemetryStoreState {
  hubConnected: boolean;
  connected: TelemetrySnapshot['connected'];
  lifecycle: LifecycleState | null;
  consciousness: Record<string, ConsciousnessTierState>;
  services: ServiceHealth[];
  sleep: Record<string, unknown> | null;
  doctor: DoctorStatus | null;
  serenity: SerenityStatus | null;
  training: TrainingSnapshot | null;
  audio: AudioSnapshot | null;
  affect: AffectSnapshot;

  // Live generation stream
  generationEntries: GenerationEntry[];
  activeGenId: string | null;
  activeGenRole: 'core' | 'prime' | 'study' | 'idle';
  inThink: boolean;
  tokenVelocity: number;

  // Live audio logs & latency series
  audioEvents: AudioLogItem[];
  audioTranscripts: AudioLogItem[];
  sttLatencies: number[];
  ttsLatencies: number[];

  // Live neural energy summary (updated throttled for ExpressionState)
  activationEnergy: number;
  dominantRegion: string | null;
  topConceptLabel: string | null;
  expression: ExpressionState;

  connect: () => void;
  requestRefresh: () => void;
  clearGeneration: () => void;
  recomputeExpression: () => void;
}

let wsInstance: WebSocket | null = null;
let reconnectTimer: number | null = null;
let decayTimer: number | null = null;
let nextEntryId = 1;
let nextAudioId = 1;
let recentTokenTimestamps: number[] = [];
let lastExprUpdate = 0;

function audioLogItem(ev: AudioEventRecord): AudioLogItem {
  const time = ev.timestamp ? new Date(ev.timestamp).toLocaleTimeString() : new Date().toLocaleTimeString();
  const kind = ev.event_type.startsWith('stt')
    ? 'stt'
    : ev.event_type.startsWith('tts')
      ? 'tts'
      : ev.event_type.startsWith('gpu')
        ? 'gpu'
        : ev.event_type === 'error'
          ? 'error'
          : 'info';
  return {
    id: nextAudioId++,
    time,
    kind,
    text: `[${ev.event_type}] ${ev.detail || ''}${ev.latency_ms ? ` (${Math.round(ev.latency_ms)}ms)` : ''}`,
  };
}

function deriveExpression(s: TelemetryStoreState): ExpressionState {
  const intensity = useLayoutStore.getState().intensity;
  const alarms = Array.isArray(s.doctor?.active_alarms) ? s.doctor!.active_alarms.length : 0;
  const trainingState = String(s.training?.state || 'idle');
  return computeExpressionState(
    {
      lifecycleState: s.lifecycle?.state || 'awake',
      sleepState: String((s.sleep as Record<string, unknown> | null)?.state || ''),
      transitioning: Boolean(s.lifecycle?.transitioning) || s.lifecycle?.state === 'transitioning',
      audioState: s.audio?.state || 'idle',
      audioMuted: Boolean(s.audio?.muted),
      inThink: s.inThink,
      isGenerating: s.activeGenId !== null,
      activeRole: s.activeGenRole,
      tokenVelocity: s.tokenVelocity,
      activationEnergy: s.activationEnergy,
      dominantRegion: s.dominantRegion,
      topConceptLabel: s.topConceptLabel,
      affectDrives: s.affect.drives,
      affectCuriosity: s.affect.curiosity ?? null,
      serenityScore: s.serenity?.score ?? null,
      serenityThreshold: s.serenity?.threshold ?? null,
      alarmCount: alarms,
      trainingActive: trainingState === 'training',
    },
    intensity,
  );
}

const DEFAULT_EXPRESSION = computeExpressionState(
  {
    lifecycleState: 'awake',
    transitioning: false,
    audioState: 'idle',
    audioMuted: false,
    inThink: false,
    isGenerating: false,
    activeRole: 'idle',
    tokenVelocity: 0,
    activationEnergy: 0,
    dominantRegion: null,
    topConceptLabel: null,
    affectDrives: {},
    serenityScore: null,
    serenityThreshold: null,
    alarmCount: 0,
    trainingActive: false,
  },
  'balanced',
);

function applyGenerationRecord(
  prev: TelemetryStoreState,
  rec: GenerationRecord,
): Partial<TelemetryStoreState> {
  const entries = prev.generationEntries.slice();
  let activeGenId = prev.activeGenId;
  let activeGenRole = prev.activeGenRole;
  let inThink = prev.inThink;
  let tokenVelocity = prev.tokenVelocity;

  if (rec.event === 'gen_start') {
    activeGenId = rec.gen_id;
    const roleLower = (rec.role || '').toLowerCase();
    activeGenRole = roleLower === 'prime' ? 'prime' : roleLower === 'study' ? 'study' : 'core';
    inThink = false;
    entries.push({
      id: `g_${nextEntryId++}`,
      genId: rec.gen_id,
      type: 'header',
      role: rec.role || '?',
      model: rec.model || '?',
      phase: rec.phase || '',
      source: rec.source || '',
      ts: rec.ts,
    });
  } else if (rec.event === 'token') {
    const now = Date.now();
    recentTokenTimestamps.push(now);
    const cutoff = now - 2000;
    while (recentTokenTimestamps.length && recentTokenTimestamps[0] < cutoff) {
      recentTokenTimestamps.shift();
    }
    tokenVelocity = recentTokenTimestamps.length / 2;

    const tok = rec.t || '';
    if (tok.includes('<think>')) inThink = true;
    if (tok.includes('</think>')) inThink = false;

    const targetGen = rec.gen_id || activeGenId || 'unknown';
    const existingIdx = entries.findIndex((e) => e.type === 'stream' && e.genId === targetGen);
    if (existingIdx >= 0) {
      const updatedText = (entries[existingIdx].text || '') + tok;
      // Also detect split <think> / </think> tags across token boundaries
      const lastOpen = updatedText.lastIndexOf('<think>');
      const lastClose = updatedText.lastIndexOf('</think>');
      inThink = lastOpen > lastClose;
      entries[existingIdx] = { ...entries[existingIdx], text: updatedText };
    } else {
      entries.push({
        id: `g_${nextEntryId++}`,
        genId: targetGen,
        type: 'stream',
        role: activeGenRole,
        text: tok,
      });
    }
  } else if (rec.event === 'gen_end') {
    if (rec.gen_id === activeGenId) {
      activeGenId = null;
      inThink = false;
    }
    entries.push({
      id: `g_${nextEntryId++}`,
      genId: rec.gen_id,
      type: 'summary',
      tokens: rec.tokens || 0,
      elapsedMs: rec.elapsed_ms || 0,
      ts: rec.ts,
    });
  }

  if (entries.length > 350) {
    entries.splice(0, entries.length - 350);
  }

  return {
    generationEntries: entries,
    activeGenId,
    activeGenRole,
    inThink,
    tokenVelocity,
  };
}

export const useTelemetryStore = create<TelemetryStoreState>((set, get) => ({
  hubConnected: false,
  connected: { web: false, activations: false, generation: false, autonomous: false, audio: false },
  lifecycle: null,
  consciousness: {},
  services: [],
  sleep: null,
  doctor: null,
  serenity: null,
  training: null,
  audio: null,
  affect: { drives: {}, curious_about: [], feels: [], updatedAt: 0 },

  generationEntries: [],
  activeGenId: null,
  activeGenRole: 'idle',
  inThink: false,
  tokenVelocity: 0,

  audioEvents: [],
  audioTranscripts: [],
  sttLatencies: [],
  ttsLatencies: [],

  activationEnergy: 0,
  dominantRegion: null,
  topConceptLabel: null,
  expression: DEFAULT_EXPRESSION,

  recomputeExpression: () => {
    set((s) => ({ expression: deriveExpression(s) }));
  },

  clearGeneration: () => set({ generationEntries: [], activeGenId: null, inThink: false }),

  requestRefresh: () => {
    if (wsInstance && wsInstance.readyState === WebSocket.OPEN) {
      wsInstance.send(JSON.stringify({ type: 'refresh' }));
    }
  },

  connect: () => {
    if (wsInstance && (wsInstance.readyState === WebSocket.OPEN || wsInstance.readyState === WebSocket.CONNECTING)) {
      return;
    }

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${window.location.host}/ws/telemetry`;
    const ws = new WebSocket(url);
    wsInstance = ws;

    if (!decayTimer) {
      decayTimer = window.setInterval(() => {
        const s = get();
        const now = Date.now();
        const cutoff = now - 2000;
        recentTokenTimestamps = recentTokenTimestamps.filter((t) => t >= cutoff);
        const nextVel = recentTokenTimestamps.length / 2;
        const nextEnergy = Math.max(0, s.activationEnergy * 0.86 - 0.01);
        if (Math.abs(nextEnergy - s.activationEnergy) > 0.005 || Math.abs(nextVel - s.tokenVelocity) > 0.1) {
          set((curr) => {
            const next = { ...curr, activationEnergy: nextEnergy, tokenVelocity: nextVel };
            return { activationEnergy: nextEnergy, tokenVelocity: nextVel, expression: deriveExpression(next) };
          });
        }
      }, 350);
    }

    ws.onopen = () => {
      set({ hubConnected: true });
    };

    ws.onmessage = (evt) => {
      let msg: TelemetryMessage;
      try {
        msg = JSON.parse(evt.data) as TelemetryMessage;
      } catch {
        return;
      }

      if (msg.type === 'snapshot') {
        const snap = msg.data;
        let genPatch: Partial<TelemetryStoreState> = { generationEntries: [] };
        let tempState = { ...get(), generationEntries: [] as GenerationEntry[] };
        for (const rec of snap.recentGenerations || []) {
          genPatch = applyGenerationRecord(tempState, rec);
          tempState = { ...tempState, ...genPatch };
        }
        set((curr) => {
          const merged: TelemetryStoreState = {
            ...curr,
            connected: snap.connected,
            lifecycle: snap.lifecycle,
            consciousness: snap.consciousness || {},
            services: snap.services || [],
            sleep: snap.sleep,
            doctor: snap.doctor,
            serenity: snap.serenity,
            training: snap.training,
            audio: snap.audio,
            affect: snap.affect || curr.affect,
            sttLatencies: snap.audio?.stt_latencies?.slice(-20) || curr.sttLatencies,
            ttsLatencies: snap.audio?.tts_latencies?.slice(-20) || curr.ttsLatencies,
            audioEvents:
              curr.audioEvents.length === 0 && Array.isArray(snap.audio?.events)
                ? snap.audio!.events!.filter((e) => e.event_type !== 'keepalive').slice(-30).map(audioLogItem)
                : curr.audioEvents,
            ...genPatch,
          };
          return { ...merged, expression: deriveExpression(merged) };
        });
      } else if (msg.type === 'connection') {
        set((curr) => ({
          connected: { ...curr.connected, [msg.stream]: msg.connected },
        }));
      } else if (msg.type === 'state_update') {
        set((curr) => {
          const next = { ...curr, [msg.key]: msg.data } as TelemetryStoreState;
          return { [msg.key]: msg.data, expression: deriveExpression(next) } as Partial<TelemetryStoreState>;
        });
      } else if (msg.type === 'generation') {
        set((curr) => {
          const patch = applyGenerationRecord(curr, msg.data);
          const next = { ...curr, ...patch };
          return { ...patch, expression: deriveExpression(next) };
        });
      } else if (msg.type === 'activation') {
        // Feed the per-tier strength scale before any subscriber reads it
        const peak = Array.isArray(msg.data.features)
          ? msg.data.features.reduce((m, f) => Math.max(m, f.strength || 0), 0)
          : 0;
        observePeak(msg.data.tier, peak);
        // Fan out directly to 60fps Brain & Orb subscribers without React re-render
        for (const fn of activationListeners) {
          try {
            fn(msg.data);
          } catch {
            // isolate subscriber errors
          }
        }
        // Throttled summary update for ExpressionState (~6 Hz)
        const now = Date.now();
        if (now - lastExprUpdate > 160 && Array.isArray(msg.data.features) && msg.data.features.length > 0) {
          lastExprUpdate = now;
          const energy = peakEnergy(msg.data.tier, peak);
          const topFeat = msg.data.features[0];
          const topLabel =
            topFeat?.label && !topFeat.label.startsWith('neuron_') && !topFeat.label.startsWith('feature_')
              ? topFeat.label
              : get().topConceptLabel;
          const tier = msg.data.tier === 'prime' ? 'prime' : msg.data.tier === 'study' ? 'study' : 'core';
          set((curr) => {
            const next = {
              ...curr,
              activationEnergy: Math.max(curr.activationEnergy * 0.65, energy),
              topConceptLabel: topLabel,
              activeGenRole: curr.activeGenId ? curr.activeGenRole : tier,
            };
            return {
              activationEnergy: next.activationEnergy,
              topConceptLabel: next.topConceptLabel,
              expression: deriveExpression(next),
            };
          });
        }
      } else if (msg.type === 'autonomous') {
        for (const fn of autonomousListeners) {
          try {
            fn(msg.data);
          } catch {
            // isolate subscriber errors
          }
        }
      } else if (msg.type === 'audio_snapshot') {
        set((curr) => {
          const next = {
            ...curr,
            audio: msg.data,
            sttLatencies: msg.data.stt_latencies?.slice(-20) || curr.sttLatencies,
            ttsLatencies: msg.data.tts_latencies?.slice(-20) || curr.ttsLatencies,
            // gaia-audio's snapshot carries its recent history: show it until live events arrive
            audioEvents:
              curr.audioEvents.length === 0 && Array.isArray(msg.data.events)
                ? msg.data.events.filter((e) => e.event_type !== 'keepalive').slice(-30).map(audioLogItem)
                : curr.audioEvents,
          };
          return {
            audio: next.audio,
            audioEvents: next.audioEvents,
            sttLatencies: next.sttLatencies,
            ttsLatencies: next.ttsLatencies,
            expression: deriveExpression(next),
          };
        });
      } else if (msg.type === 'audio_event') {
        const ev = msg.data;
        const item = audioLogItem(ev);
        const time = item.time;
        set((curr) => {
          const events = [...curr.audioEvents, item].slice(-60);
          const transcripts =
            ev.event_type === 'stt_complete' && ev.detail
              ? [...curr.audioTranscripts, { id: nextAudioId++, time, kind: 'stt', text: ev.detail }].slice(-60)
              : curr.audioTranscripts;
          const sttLatencies =
            ev.event_type === 'stt_complete' && ev.latency_ms && ev.latency_ms > 0
              ? [...curr.sttLatencies, ev.latency_ms].slice(-20)
              : curr.sttLatencies;
          const ttsLatencies =
            ev.event_type === 'tts_complete' && ev.latency_ms && ev.latency_ms > 0
              ? [...curr.ttsLatencies, ev.latency_ms].slice(-20)
              : curr.ttsLatencies;

          const audio = curr.audio ? { ...curr.audio } : { state: 'idle', gpu_mode: 'idle', vram_used_mb: 0, muted: false };
          if (ev.event_type === 'stt_start') audio.state = 'transcribing';
          else if (ev.event_type === 'tts_start') audio.state = 'synthesizing';
          else if (ev.event_type === 'stt_complete' || ev.event_type === 'tts_complete') audio.state = 'idle';
          else if (ev.event_type === 'mute') {
            audio.state = 'muted';
            audio.muted = true;
          } else if (ev.event_type === 'unmute') {
            audio.state = 'idle';
            audio.muted = false;
          }

          const next = { ...curr, audio, audioEvents: events, audioTranscripts: transcripts, sttLatencies, ttsLatencies };
          return {
            audio,
            audioEvents: events,
            audioTranscripts: transcripts,
            sttLatencies,
            ttsLatencies,
            expression: deriveExpression(next),
          };
        });
      }
    };

    ws.onclose = () => {
      wsInstance = null;
      set({ hubConnected: false });
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      reconnectTimer = window.setTimeout(() => get().connect(), 2500);
    };

    ws.onerror = () => {
      try {
        ws.close();
      } catch {
        // ignore
      }
    };
  },
}));

// Recompute expression whenever visual intensity changes
useLayoutStore.subscribe((state, prev) => {
  if (state.intensity !== prev.intensity) {
    useTelemetryStore.getState().recomputeExpression();
  }
});
