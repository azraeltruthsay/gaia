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
      this.fetchJson<Record<string, unknown>>('/api/system/sleep'),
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

  private async pollSlow(): Promise<void> {
    if (!this.running) return;
    const [doctor, serenity, training, graphAffect] = await Promise.all([
      this.fetchJson<DoctorStatus>('/api/system/doctor/status'),
      this.fetchJson<SerenityStatus>('/api/chaos/serenity'),
      this.fetchJson<Record<string, unknown>>('/api/system/training/progress'),
      this.fetchJson<{ items?: Array<{ subject?: string; predicate?: string; object?: string; fact_type?: string }> }>(
        '/api/palace/graph?q=affect&limit=50',
      ),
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
      this.snapshot.training = training;
      this.broadcast({ type: 'state_update', key: 'training', data: training });
    }
    if (graphAffect?.items) {
      const affect = parseAffectTriples(graphAffect.items);
      this.snapshot.affect = affect;
      this.broadcast({ type: 'state_update', key: 'affect', data: affect });
    }
  }
}

export function parseAffectTriples(
  items: Array<{ subject?: string; predicate?: string; object?: string; fact_type?: string }>,
): AffectSnapshot {
  const drives: Record<string, number> = {};
  const curious_about: string[] = [];
  const feels: string[] = [];

  for (const t of items) {
    const pred = (t.predicate || '').toLowerCase();
    const obj = String(t.object || '');
    const num = Number.parseFloat(obj);
    if (pred.startsWith('drive_') || pred.includes('drive')) {
      const key = pred.replace(/^drive_/, '').replace(/^has_drive_/, '');
      if (!Number.isNaN(num)) {
        drives[key] = Math.max(0, Math.min(1, num));
      }
    } else if (pred.includes('curious_about') && obj) {
      curious_about.push(obj);
    } else if (pred.includes('feels') && obj) {
      feels.push(obj);
    }
  }

  return {
    drives,
    curious_about: curious_about.slice(0, 6),
    feels: feels.slice(0, 6),
    updatedAt: Date.now(),
  };
}
