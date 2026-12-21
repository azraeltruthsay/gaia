export interface ActivationFeature {
  idx: number;
  layer: number;
  strength: number;
  label?: string;
}

export interface ActivationRecord {
  ts: string;
  tier: 'core' | 'prime' | 'study' | string;
  model?: string;
  token?: string;
  token_idx?: number;
  session_id?: string;
  turn_id?: string;
  features: ActivationFeature[];
  layers?: Record<string, unknown>;
}

export interface GenerationRecord {
  ts: string;
  event: 'gen_start' | 'token' | 'gen_end';
  gen_id: string;
  model?: string;
  role?: string;
  phase?: string;
  source?: string;
  session?: string;
  t?: string;
  tokens?: number;
  elapsed_ms?: number;
}

export interface AutonomousRecord {
  type: 'autonomous' | 'edit' | string;
  text?: string;
  new_text?: string;
  containing?: string;
  session_id?: string;
  source?: string;
  timestamp?: string;
}

export interface AudioEventRecord {
  event_type: string;
  detail?: string;
  latency_ms?: number;
  timestamp?: string;
}

export interface AudioSnapshot {
  state: string;
  gpu_mode: string;
  vram_used_mb: number;
  vram_budget_mb?: number;
  muted: boolean;
  stt_latencies?: number[];
  tts_latencies?: number[];
  events?: AudioEventRecord[];
}

export interface ConsciousnessTierState {
  tier: string;
  target: string;
  actual: 'conscious' | 'subconscious' | 'unconscious' | string;
  ok: boolean;
  error?: string;
  transitioning?: boolean;
}

export interface LifecycleTierInfo {
  device: string;
  model_loaded: boolean;
  vram_mb: number;
  healthy: boolean;
  managed?: boolean;
  draining?: boolean;
}

export interface VramTenantInfo {
  container: string;
  running: boolean;
  holds_gpu?: boolean;
  engine_device?: string;
  policy?: string;
  guard_active?: boolean;
  hold?: boolean;
}

export interface LifecycleState {
  state: string;
  vram_total_mb?: number;
  vram_used_mb?: number;
  vram_free_mb?: number;
  vram_actual_used_mb?: number;
  vram_actual_free_mb?: number;
  vram_external_mb?: number;
  vram_tenant?: VramTenantInfo | null;
  vram_tenants?: VramTenantInfo[];
  gpu_holders?: string[];
  single_holder_ok?: boolean;
  transitioning?: boolean;
  transition_phase?: string;
  tiers?: Record<string, LifecycleTierInfo>;
}

export interface ServiceHealth {
  id: string;
  status: string;
  latency_ms?: number | null;
  candidate?: boolean;
  discord?: {
    connected?: boolean;
    user?: string;
    guilds?: number;
  };
}

export interface DoctorStatus {
  irritations_count?: number;
  alarms?: string[];
  maintenance_mode?: boolean;
  dissonance_count?: number;
  remediations?: unknown[];
  [key: string]: unknown;
}

export interface SerenityStatus {
  serene?: boolean;
  score?: number;
  threshold?: number;
}

export interface AffectSnapshot {
  drives: Record<string, number>;
  curious_about: string[];
  feels: string[];
  updatedAt: number;
}

export interface TelemetrySnapshot {
  connected: {
    web: boolean;
    activations: boolean;
    generation: boolean;
    autonomous: boolean;
    audio: boolean;
  };
  lifecycle: LifecycleState | null;
  consciousness: Record<string, ConsciousnessTierState>;
  services: ServiceHealth[];
  sleep: Record<string, unknown> | null;
  doctor: DoctorStatus | null;
  serenity: SerenityStatus | null;
  training: Record<string, unknown> | null;
  audio: AudioSnapshot | null;
  affect: AffectSnapshot;
  recentGenerations: GenerationRecord[];
}

export type TelemetryMessage =
  | { type: 'snapshot'; data: TelemetrySnapshot }
  | { type: 'connection'; stream: keyof TelemetrySnapshot['connected']; connected: boolean }
  | { type: 'activation'; data: ActivationRecord }
  | { type: 'generation'; data: GenerationRecord }
  | { type: 'autonomous'; data: AutonomousRecord }
  | { type: 'audio_snapshot'; data: AudioSnapshot }
  | { type: 'audio_event'; data: AudioEventRecord }
  | { type: 'state_update'; key: 'lifecycle' | 'consciousness' | 'services' | 'sleep' | 'doctor' | 'serenity' | 'training' | 'affect'; data: unknown };
