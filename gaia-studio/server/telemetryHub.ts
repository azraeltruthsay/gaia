import WebSocket from 'ws';
import type {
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
  TrainingSnapshot,
} from './types.js';

export interface TelemetryHubConfig {
  gaiaWebUrl: string;
  gaiaAudioUrl: string;
}

const FAST_POLL_MS = 5000;
const SLOW_POLL_MS = 15000;
const MAX_GEN_BUFFER = 300;

export class TelemetryHub {
  private readonly webUrl: string;
  private readonly audioUrl: string;
  private readonly clients = new Set<WebSocket>();
  private readonly abortControllers = new Map<string, AbortController>();
  private readonly timers: NodeJS.Timeout[] = [];
  private audioWs: WebSocket | null = null;
  private audioReconnectTimer: NodeJS.Timeout | null = null;
  private running = false;

  private snapshot: TelemetrySnapshot = {
    connected: {
      web: false,
      activations: false,
      generation: false,
      autonomous: false,
      audio: false,
    },
    lifecycle: null,
    consciousness: {},
    services: [],
    sleep: null,
    doctor: null,
    serenity: null,
    training: null,
    audio: null,
    affect: { drives: {}, curious_about: [], feels: [], updatedAt: 0 },
    recentGenerations: [],
  };

  constructor(config: TelemetryHubConfig) {
    this.webUrl = config.gaiaWebUrl.replace(/\/$/, '');
    this.audioUrl = config.gaiaAudioUrl.replace(/\/$/, '');
  }

  public start(): void {
    if (this.running) return;
    this.running = true;

    this.connectSSE('activations', `${this.webUrl}/api/activations/stream`, (payload) => {
      this.broadcast({ type: 'activation', data: payload as ActivationRecord });
    });

    this.connectSSE('generation', `${this.webUrl}/api/generation/stream`, (payload) => {
      const rec = payload as GenerationRecord;
      this.snapshot.recentGenerations.push(rec);
      if (this.snapshot.recentGenerations.length > MAX_GEN_BUFFER) {
        this.snapshot.recentGenerations.splice(0, this.snapshot.recentGenerations.length - MAX_GEN_BUFFER);
      }
      this.broadcast({ type: 'generation', data: rec });
    });

    this.connectSSE('autonomous', `${this.webUrl}/api/autonomous/stream`, (payload) => {
      this.broadcast({ type: 'autonomous', data: payload as AutonomousRecord });
    });

    this.connectAudioWs();

    void this.pollFast();
    void this.pollSlow();
    this.timers.push(setInterval(() => void this.pollFast(), FAST_POLL_MS));
    this.timers.push(setInterval(() => void this.pollSlow(), SLOW_POLL_MS));
  }

  public stop(): void {
    this.running = false;
    for (const ac of this.abortControllers.values()) {
      ac.abort();
    }
    this.abortControllers.clear();
    for (const t of this.timers) clearInterval(t);
    this.timers.length = 0;
    if (this.audioReconnectTimer) {
      clearTimeout(this.audioReconnectTimer);
      this.audioReconnectTimer = null;
    }
    if (this.audioWs) {
      try {
        this.audioWs.close();
      } catch {
        // ignore
      }
      this.audioWs = null;
    }
    for (const ws of this.clients) {
      try {
        ws.close();
      } catch {
        // ignore
      }
    }
    this.clients.clear();
  }

  public addClient(ws: WebSocket): void {
    this.clients.add(ws);
    this.sendTo(ws, { type: 'snapshot', data: this.snapshot });

    ws.on('close', () => {
      this.clients.delete(ws);
    });
    ws.on('error', () => {
      this.clients.delete(ws);
    });
    ws.on('message', (raw) => {
      try {
        const msg = JSON.parse(raw.toString()) as { type?: string };
        if (msg.type === 'refresh') {
          void this.pollFast();
          void this.pollSlow();
        }
      } catch {
        // ignore malformed client commands
      }
    });
  }

  public getSnapshot(): TelemetrySnapshot {
    return this.snapshot;
  }

  public getClientCount(): number {
    return this.clients.size;
  }

  private setStreamConnected(stream: keyof TelemetrySnapshot['connected'], connected: boolean): void {
    if (this.snapshot.connected[stream] !== connected) {
      this.snapshot.connected[stream] = connected;
      this.broadcast({ type: 'connection', stream, connected });
    }
  }

  private sendTo(ws: WebSocket, msg: TelemetryMessage): void {
    if (ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify(msg));
      } catch {
        // drop broken client
      }
    }
  }

  private broadcast(msg: TelemetryMessage): void {
    if (this.clients.size === 0) return;
    const serialized = JSON.stringify(msg);
    for (const ws of this.clients) {
      if (ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(serialized);
        } catch {
          // ignore
        }
      }
    }
  }

  private connectSSE(
    streamKey: 'activations' | 'generation' | 'autonomous',
    url: string,
    onData: (payload: unknown) => void,
  ): void {
    const loop = async (attempt = 0): Promise<void> => {
      if (!this.running) return;
      const ac = new AbortController();
      this.abortControllers.set(streamKey, ac);

      try {
        const resp = await fetch(url, {
          headers: { Accept: 'text/event-stream' },
          signal: ac.signal,
        });
        if (!resp.ok || !resp.body) {
          throw new Error(`SSE ${streamKey} returned ${resp.status}`);
        }
        this.setStreamConnected(streamKey, true);
        attempt = 0;

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (this.running) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split('\n\n');
          buffer = frames.pop() ?? '';

          for (const frame of frames) {
            const lines = frame.split('\n');
            for (const line of lines) {
              if (!line.startsWith('data:')) continue;
              const jsonText = line.slice(5).trim();
              if (!jsonText) continue;
              try {
                onData(JSON.parse(jsonText));
              } catch {
                // skip malformed SSE frame
              }
            }
          }
        }
      } catch {
        // network error or aborted
      } finally {
        this.setStreamConnected(streamKey, false);
      }

      if (!this.running) return;
      const delay = Math.min(10_000, 1500 * Math.pow(1.4, Math.min(attempt, 6)));
      setTimeout(() => void loop(attempt + 1), delay);
    };

    void loop(0);
  }

  private connectAudioWs(): void {
    if (!this.running) return;
    const wsUrl = this.audioUrl.replace(/^http/, 'ws') + '/status/ws';

    try {
      const ws = new WebSocket(wsUrl);
      this.audioWs = ws;

      ws.on('open', () => {
        this.setStreamConnected('audio', true);
      });

      ws.on('message', (raw) => {
        try {
          const data = JSON.parse(raw.toString()) as Record<string, unknown>;
          if (data.state !== undefined) {
            this.snapshot.audio = data as unknown as AudioSnapshot;
            this.broadcast({ type: 'audio_snapshot', data: this.snapshot.audio });
          } else if (typeof data.event_type === 'string' && data.event_type !== 'keepalive') {
            const evt = data as unknown as AudioEventRecord;
            if (this.snapshot.audio) {
              if (evt.event_type === 'stt_start') this.snapshot.audio.state = 'transcribing';
              else if (evt.event_type === 'tts_start') this.snapshot.audio.state = 'synthesizing';
              else if (evt.event_type === 'stt_complete' || evt.event_type === 'tts_complete') {
                this.snapshot.audio.state = 'idle';
              } else if (evt.event_type === 'mute') {
                this.snapshot.audio.state = 'muted';
                this.snapshot.audio.muted = true;
              } else if (evt.event_type === 'unmute') {
                this.snapshot.audio.state = 'idle';
                this.snapshot.audio.muted = false;
              }
            }
            this.broadcast({ type: 'audio_event', data: evt });
          }
        } catch {
          // skip malformed audio event
        }
      });

      ws.on('close', () => {
        this.setStreamConnected('audio', false);
        this.audioWs = null;
        if (this.running) {
          this.audioReconnectTimer = setTimeout(() => this.connectAudioWs(), 5000);
        }
      });

      ws.on('error', () => {
        try {
          ws.close();
        } catch {
          // ignore
        }
      });
    } catch {
      this.setStreamConnected('audio', false);
      if (this.running) {
        this.audioReconnectTimer = setTimeout(() => this.connectAudioWs(), 5000);
      }
    }
  }

  private async fetchJson<T>(path: string, timeoutMs = 4500): Promise<T | null> {
    try {
      const resp = await fetch(`${this.webUrl}${path}`, {
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (!resp.ok) return null;
      return (await resp.json()) as T;
    } catch {
      return null;
    }
  }

  private async pollFast(): Promise<void> {
    if (!this.running) return;
    const [lifecycle, consciousness, servicesResp, sleep] = await Promise.all([
      this.fetchJson<LifecycleState>('/api/system/lifecycle/state'),
      this.fetchJson<Record<string, ConsciousnessTierState>>('/api/system/consciousness'),
      this.fetchJson<ServiceHealth[] | { services?: ServiceHealth[] }>('/api/system/services'),
      this.fetchJson<Record<string, unknown>>('/api/hooks/sleep/status'),
    ]);

    const anyOk = Boolean(lifecycle || consciousness || servicesResp || sleep);
    this.setStreamConnected('web', anyOk);

    if (lifecycle) {
      this.snapshot.lifecycle = lifecycle;
      this.broadcast({ type: 'state_update', key: 'lifecycle', data: lifecycle });
    }
    if (consciousness) {
      this.snapshot.consciousness = consciousness;
      this.broadcast({ type: 'state_update', key: 'consciousness', data: consciousness });
    }
    if (servicesResp) {
      const services = Array.isArray(servicesResp)
        ? servicesResp
        : Array.isArray(servicesResp.services)
          ? servicesResp.services
          : [];
      this.snapshot.services = services;
      this.broadcast({ type: 'state_update', key: 'services', data: services });
    }
    if (sleep) {
      this.snapshot.sleep = sleep;
      this.broadcast({ type: 'state_update', key: 'sleep', data: sleep });
    }
  }

  /**
   * GAIA's own affect lives in the KG as subject=self triples, one fact_type per
   * class (affect_drive, affect_feels, ...). The level is the triple's
   * confidence; the name (drive, emotion, topic) is the predicate's suffix.
   */
  private async fetchAffect(): Promise<AffectTriple[] | null> {
    const pages = await Promise.all(
      AFFECT_FACT_TYPES.map((ft) =>
        this.fetchJson<{ items?: AffectTriple[] }>(`/api/palace/graph?fact_type=${ft}&limit=100`),
      ),
    );
    if (pages.every((p) => p === null)) return null;
    return pages.flatMap((p) => p?.items ?? []);
  }

  private async pollSlow(): Promise<void> {
    if (!this.running) return;
    const [doctor, serenity, training, graphAffect] = await Promise.all([
      this.fetchJson<DoctorStatus>('/api/system/doctor/status'),
      this.fetchJson<SerenityStatus>('/api/chaos/serenity'),
      this.fetchJson<Record<string, unknown>>('/api/system/training/progress'),
      this.fetchAffect(),
    ]);

    if (doctor) {
      this.snapshot.doctor = doctor;
      this.broadcast({ type: 'state_update', key: 'doctor', data: doctor });
    }
    if (serenity) {
      this.snapshot.serenity = serenity;
      this.broadcast({ type: 'state_update', key: 'serenity', data: serenity });
    }
    if (training) {
      this.snapshot.training = normalizeTraining(training);
      this.broadcast({ type: 'state_update', key: 'training', data: this.snapshot.training });
    }
    if (graphAffect) {
      const affect = parseAffectTriples(graphAffect);
      this.snapshot.affect = affect;
      this.broadcast({ type: 'state_update', key: 'affect', data: affect });
    }
  }
}

export const AFFECT_FACT_TYPES = ['affect_drive', 'affect_feels', 'affect_curious_about', 'affect_trait'] as const;

export interface AffectTriple {
  subject?: string;
  predicate?: string;
  object?: string;
  confidence?: number | null;
  valid_from?: string | null;
  fact_type?: string;
}

const HOUR_S = 3600;
/** Same half-lives as gaia_common.utils.fact_types, so levels match what GAIA reads. */
const AFFECT_HALFLIFE_S: Record<string, number> = {
  affect_feels: 12 * HOUR_S,
  affect_drive: 24 * HOUR_S,
  affect_curious_about: 18 * HOUR_S,
  affect_trait: 7 * 24 * HOUR_S,
};
const PREFIX_FACT_TYPE: Array<[string, string]> = [
  ['feels_', 'affect_feels'],
  ['drive_', 'affect_drive'],
  ['curious_about_', 'affect_curious_about'],
  ['trait_', 'affect_trait'],
];

/** Stored confidence × 0.5^(age / half-life), like recency.decayed_relevance. */
export function decayedLevel(t: AffectTriple, now = Date.now()): number | null {
  if (typeof t.confidence !== 'number' || !Number.isFinite(t.confidence)) return null;
  const conf = Math.max(0, Math.min(1, t.confidence));
  const pred = (t.predicate || '').toLowerCase();
  const ft = t.fact_type || PREFIX_FACT_TYPE.find(([p]) => pred.startsWith(p))?.[1];
  const hl = ft ? AFFECT_HALFLIFE_S[ft] : undefined;
  const from = t.valid_from ? Date.parse(t.valid_from) : Number.NaN;
  if (!hl || Number.isNaN(from)) return conf;
  const ageS = Math.max(0, (now - from) / 1000);
  return conf * Math.pow(0.5, ageS / hl);
}

const clamp01 = (n: number) => Math.max(0, Math.min(1, n));

/** Turn GAIA's affect triples into named levels. Only her own (subject=self) count. */
export function parseAffectTriples(items: AffectTriple[], now = Date.now()): AffectSnapshot {
  const drives: Record<string, number> = {};
  const feelsLevels: Record<string, number> = {};
  const curiousLevels: Record<string, number> = {};

  for (const t of items) {
    if ((t.subject || 'self').toLowerCase() !== 'self') continue;
    const pred = (t.predicate || '').toLowerCase();
    const raw = decayedLevel(t, now);
    const level = raw === null ? null : clamp01(raw);
    if (level === null) continue;
    if (pred.startsWith('drive_')) {
      drives[pred.slice('drive_'.length)] = level;
    } else if (pred.startsWith('feels_')) {
      const name = pred.slice('feels_'.length);
      feelsLevels[name] = Math.max(feelsLevels[name] ?? 0, level);
    } else if (pred.startsWith('curious_about_')) {
      const topic = pred.slice('curious_about_'.length).replace(/_/g, ' ').trim();
      if (topic) curiousLevels[topic] = Math.max(curiousLevels[topic] ?? 0, level);
    }
  }

  const top = (m: Record<string, number>, n: number) =>
    Object.entries(m)
      .sort((a, b) => b[1] - a[1])
      .slice(0, n)
      .map(([k]) => k);

  return {
    drives,
    feels: top(feelsLevels, 6),
    feelsLevels,
    curious_about: top(curiousLevels, 6),
    curiosity: Object.values(curiousLevels).reduce((m, v) => Math.max(m, v), 0),
    updatedAt: now,
  };
}

const STALE_TRAINING_MS = 24 * 3600 * 1000;

/**
 * /api/system/training/progress splits state between the manager and the
 * trainer's progress file. Merge them the way the legacy dashboard does, but
 * let a failure or completion older than a day read as idle, so a run from
 * weeks ago doesn't keep the Lab rail in alarm.
 */
export function normalizeTraining(raw: Record<string, unknown>, now = Date.now()): TrainingSnapshot {
  const mgr = (raw.manager || {}) as Record<string, unknown>;
  const pf = (raw.progress_file || {}) as Record<string, unknown>;
  const mgrState = String(mgr.state || '');
  const pfState = String(pf.state || '');
  let state: string;
  if (mgrState === 'training' || pfState === 'training') state = 'training';
  else if (mgrState === 'complete' && pfState === 'failed') state = 'failed';
  else if (mgrState === 'complete' || pfState === 'completed') state = 'completed';
  else state = pfState || mgrState || 'idle';

  const ts = typeof pf.timestamp === 'number' ? pf.timestamp * 1000 : null;
  if (state !== 'training' && ts !== null && now - ts > STALE_TRAINING_MS) state = 'idle';

  const step = Number(pf.step || mgr.subprocess_step || 0);
  const total = Number(pf.total_steps || 0);
  const rawLoss = (pf.loss ?? mgr.subprocess_loss) as number | undefined;
  const loss = typeof rawLoss === 'number' && (rawLoss !== 0 || state === 'training') ? rawLoss : null;
  const adapterDir = String(pf.adapter_dir || '');
  return {
    state,
    progress: typeof mgr.progress === 'number' && mgr.progress > 0 ? mgr.progress : total > 0 ? step / total : 0,
    step,
    total_steps: total,
    loss,
    adapter: String(mgr.current_adapter || adapterDir.split('/').pop() || ''),
    message: String(mgr.message || ''),
    error: String(pf.error || ''),
    updated_at: typeof pf.timestamp_iso === 'string' ? pf.timestamp_iso : null,
    loss_history: Array.isArray(pf.loss_history) ? (pf.loss_history as number[]).filter((n) => typeof n === 'number') : [],
  };
}
