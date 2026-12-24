/** gaia-web's edge auth asks a cookie-carrying request that changes state to
 * say it comes from the dashboard (edge_auth.py, 1ruf). */
export const DASHBOARD_HEADERS = { 'X-GAIA-Dashboard': '1' } as const;

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  headers.set('X-GAIA-Dashboard', '1');
  const resp = await fetch(url, { ...init, headers });
  const text = await resp.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = { raw: text };
  }
  if (!resp.ok) {
    const errObj = parsed as Record<string, unknown> | null;
    const msg =
      (errObj && (errObj.detail || errObj.error || errObj.message)) ||
      `HTTP ${resp.status} ${resp.statusText}`;
    throw new Error(String(msg));
  }
  return parsed as T;
}

function postJson<T>(url: string, body?: unknown): Promise<T> {
  return reqJson<T>(url, {
    method: 'POST',
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
}

function putJson<T>(url: string, body: unknown): Promise<T> {
  return reqJson<T>(url, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export const api = {
  // Her face (tl1p): the spec she chose, from gaia-web; 404 until there is one.
  getFace: () => reqJson<{ spec?: unknown; placeholder?: boolean; set_at?: string }>('/api/face'),
  // ── System & Gearbox ─────────────────────────────────────────────────
  getServices: () => reqJson<unknown>('/api/system/services'),
  getLifecycleState: () => reqJson<Record<string, unknown>>('/api/system/lifecycle/state'),
  getLifecycleTransitions: () => reqJson<{ transitions?: unknown[] }>('/api/system/lifecycle/transitions'),
  doLifecycleTransition: (trigger: string, target?: string) =>
    postJson<Record<string, unknown>>('/api/system/lifecycle/transition', {
      trigger,
      reason: 'gaia-studio',
      ...(target ? { target } : {}),
    }),
  getLifecycleHistory: () => reqJson<{ history?: unknown[] } | unknown[]>('/api/system/lifecycle/history'),
  reconcileLifecycle: () => postJson<Record<string, unknown>>('/api/system/lifecycle/reconcile'),
  releaseGpu: (reason = 'gaia-studio release') =>
    postJson<Record<string, unknown>>('/api/system/lifecycle/release_gpu', { reason }),
  restoreTenant: () => postJson<Record<string, unknown>>('/api/system/lifecycle/restore_tenant'),
  startTenant: (name: string) => postJson<Record<string, unknown>>(`/api/system/lifecycle/tenant/${encodeURIComponent(name)}/start`),
  stopTenant: (name: string) => postJson<Record<string, unknown>>(`/api/system/lifecycle/tenant/${encodeURIComponent(name)}/stop`),
  getRestingGear: () => reqJson<{ gear?: string }>('/api/system/lifecycle/resting_gear'),
  setRestingGear: (gear: '1' | '2') =>
    postJson<{ ok?: boolean; gear?: string; shifting_to?: string; error?: string }>(
      '/api/system/lifecycle/resting_gear',
      { gear, shift_now: true, set_by: 'gaia-studio' },
    ),
  // yj81.1: stop her reply on this web chat session (the stop button)
  stopReply: (sessionId: string) =>
    postJson<{ ok?: boolean; stopped?: boolean; error?: string }>(
      `/api/sessions/${encodeURIComponent(sessionId)}/abort`,
    ),
  getConsciousness: () => reqJson<Record<string, unknown>>('/api/system/consciousness'),
  shiftConsciousness: (target: string) => postJson<Record<string, unknown>>(`/api/system/consciousness/${encodeURIComponent(target)}`),
  cancelInference: (tier: string) => postJson<Record<string, unknown>>(`/api/system/inference/${encodeURIComponent(tier)}/cancel`),
  toggleMaintenance: (enter: boolean) =>
    postJson<Record<string, unknown>>(enter ? '/api/system/maintenance/enter' : '/api/system/maintenance/exit'),
  getCognitiveMonitor: () => reqJson<Record<string, unknown>>('/api/system/cognitive/monitor'),
  getRegistryValidation: () => reqJson<Record<string, unknown>>('/api/system/registry/validation'),

  // ── Neural Atlas & Synapse Graph ─────────────────────────────────────
  getActivationAtlas: (tier: 'core' | 'prime') =>
    reqJson<{ tier: string; layers?: Record<string, { features?: Record<string, string> }>; labels?: Record<string, string> }>(
      `/api/activations/atlas?tier=${tier}`,
    ),
  getSynapseGraph: (tier: 'core' | 'prime') =>
    reqJson<{
      tier: string;
      tag?: string;
      node_count: number;
      edge_count: number;
      nodes: Array<{ id?: string; layer: number; feature: number; region?: string; label?: string }>;
      edges: Array<{
        source?: string;
        target?: string;
        src?: string;
        dst?: string;
        kind?: 'coactivation' | 'causal' | string;
        weight?: number;
        polarity?: number | string;
      }>;
      error?: string;
    }>(`/api/activations/synapse_graph?tier=${tier}`),
  getBrainRegionAtlas: () =>
    reqJson<{
      _meta?: Record<string, unknown>;
      regions: Array<{
        id: number;
        name: string;
        tier: string;
        tiers?: string[];
        function?: string;
        cx: number;
        cy: number;
        rx: number;
        ry: number;
        domains?: string[];
        layerRange?: [number, number];
        layerRanges?: Record<string, [number, number]>;
        features?: Array<{ index: number; strength: number; label: string; layer?: number; signal?: string; tier?: string }>;
      }>;
    }>('/static/brain_region_atlas.json'),

  // ── Hooks / Ops / Immune / Doctor / Surgeon / Chaos ──────────────────
  getSleepStatus: () => reqJson<Record<string, unknown>>('/api/hooks/sleep/status'),
  sleepAction: (action: 'sleep/wake' | 'sleep/force' | 'sleep/deep' | 'sleep/shutdown' | 'gpu/release' | 'gpu/reclaim') =>
    postJson<Record<string, unknown>>(`/api/hooks/${action}`),
  toggleAutoSleep: (enabled: boolean) => postJson<Record<string, unknown>>('/api/hooks/sleep/toggle', { enabled }),
  getWakeTriggers: () =>
    reqJson<{ discord_typing?: boolean; workstation_activity?: boolean }>('/api/hooks/sleep/wake-config'),
  setWakeTrigger: (trigger: 'discord_typing' | 'workstation_activity', enabled: boolean) =>
    postJson<{ wake_config?: { discord_typing?: boolean; workstation_activity?: boolean }; error?: string }>(
      '/api/hooks/sleep/wake-toggle',
      { trigger, enabled },
    ),
  getDoctorStatus: () => reqJson<Record<string, unknown>>('/api/system/doctor/status'),
  getIrritations: () => reqJson<unknown>('/api/system/irritations'),
  getDissonance: () =>
    reqJson<{
      vital_divergent?: Array<{ file: string; status?: string }>;
      standard_divergent?: Array<{ file: string; status?: string }>;
      divergent_files?: Array<{ file: string; live_hash?: string; cand_hash?: string; status?: string }>;
      parity_percent?: number;
      total_files?: number;
    }>('/api/system/dissonance'),
  getSurgeonConfig: () => reqJson<{ approval_required?: boolean }>('/api/system/surgeon/config'),
  setSurgeonConfig: (requireApproval: boolean) =>
    postJson<{ approval_required?: boolean }>('/api/system/surgeon/config', { approval_required: requireApproval }),
  getSurgeonQueue: () => reqJson<{ queue?: unknown[] } | unknown[]>('/api/system/surgeon/queue'),
  getSurgeonHistory: () => reqJson<{ history?: unknown[] } | unknown[]>('/api/system/surgeon/history'),
  approveSurgeonRepair: (repair_id: string) => postJson<Record<string, unknown>>('/api/system/surgeon/approve', { repair_id }),
  rejectSurgeonRepair: (repair_id: string) => postJson<Record<string, unknown>>('/api/system/surgeon/reject', { repair_id }),
  getChaosStatus: () => reqJson<Record<string, unknown>>('/api/chaos/status'),
  getChaosConfig: () => reqJson<Record<string, unknown>>('/api/chaos/config'),
  saveChaosConfig: (cfg: Record<string, unknown>) => postJson<Record<string, unknown>>('/api/chaos/config', cfg),
  injectChaos: () => postJson<Record<string, unknown>>('/api/chaos/inject'),
  getChaosSerenity: () => reqJson<Record<string, unknown>>('/api/chaos/serenity'),

  // ── Blueprints ───────────────────────────────────────────────────────
  getBlueprints: () => reqJson<Array<{ id: string; role: string; status: string; genesis?: boolean }>>('/api/blueprints'),
  getBlueprintGraph: () =>
    reqJson<{
      nodes: Array<{ id: string; role?: string; service_status?: string; blueprint_status?: string; gpu?: boolean; port?: number }>;
      edges: Array<{ from_service: string; to_service: string; transport_type?: string; status?: string; description?: string }>;
    }>('/api/blueprints/graph'),
  getBlueprintComponents: (serviceId: string) =>
    reqJson<{
      service_id: string;
      components: Array<{ id: string; label?: string; name?: string }>;
      edges: Array<{ from?: string; to?: string; source?: string; target?: string; from_component?: string; to_component?: string }>;
    }>(`/api/blueprints/${encodeURIComponent(serviceId)}/components`),
  getBlueprintMarkdown: async (serviceId: string): Promise<string> => {
    // gaia-web answers with text/markdown, not JSON
    const resp = await fetch(`/api/blueprints/${encodeURIComponent(serviceId)}/markdown`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
    return resp.text();
  },

  // ── Conversations & Pool ─────────────────────────────────────────────
  addConversationToPool: (sessionId: string) =>
    postJson<Record<string, unknown>>(`/api/conversations/${encodeURIComponent(sessionId)}/pool-summary`),

  // ── Files, Knowledge, Palace, Curriculum, World Merges ───────────────
  getFileRoots: () => reqJson<Array<{ name: string; path: string; writable: boolean }>>('/api/files/roots'),
  browseFiles: (root: string, subpath = '') => {
    const clean = subpath.replace(/^\/+/, '');
    return reqJson<{
      path: string;
      root: string;
      entries: Array<{ name: string; type: 'dir' | 'file'; size?: number | null; modified?: number; extension?: string | null }>;
    }>(`/api/files/browse/${encodeURIComponent(root)}/${clean}`);
  },
  readFile: (root: string, subpath: string) =>
    reqJson<{ path: string; root: string; name: string; extension?: string | null; size: number; content: string }>(
      `/api/files/read/${encodeURIComponent(root)}/${subpath.replace(/^\/+/, '')}`,
    ),
  writeFile: (root: string, subpath: string, content: string) =>
    putJson<{ ok: boolean }>(`/api/files/write/${encodeURIComponent(root)}/${subpath.replace(/^\/+/, '')}`, { content }),
  getPalaceOverview: () => reqJson<Record<string, number | null>>('/api/palace/overview'),
  getPalaceSection: (section: string, params: Record<string, string | number | boolean | undefined> = {}) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== '') qs.set(k, String(v));
    }
    return reqJson<Record<string, unknown>>(`/api/palace/${section}?${qs.toString()}`);
  },
  getPalaceConversation: (sessionId: string) =>
    reqJson<{ session_id: string; exchanges: Array<{ id?: string; ts?: string; user?: string; reply?: string }> }>(
      `/api/palace/conversations/${encodeURIComponent(sessionId)}`,
    ),
  getCurriculumCandidates: () => reqJson<{ candidates?: unknown[]; batches?: unknown[] } | unknown[]>('/api/curriculum/candidates'),
  approveCurriculum: (filename: string) =>
    postJson<Record<string, unknown>>(`/api/curriculum/candidates/${encodeURIComponent(filename)}/approve`, { approve_all: true }),
  rejectCurriculum: (filename: string) =>
    postJson<Record<string, unknown>>(`/api/curriculum/candidates/${encodeURIComponent(filename)}/reject`),
  getPendingWorldMerges: () => reqJson<unknown>('/api/world_merges/pending'),
  approveWorldMerge: (id: string) => postJson<Record<string, unknown>>(`/api/world_merges/${encodeURIComponent(id)}/approve`),
  rejectWorldMerge: (id: string) => postJson<Record<string, unknown>>(`/api/world_merges/${encodeURIComponent(id)}/reject`),

  // ── Audio & Voice ────────────────────────────────────────────────────
  toggleAudioMute: (mute: boolean) => postJson<unknown>(mute ? '/audio-api/mute' : '/audio-api/unmute'),
  getListenerStatus: () => reqJson<Record<string, unknown>>('/api/audio/listener/status'),
  startListener: (opts: { mode: string; save_audio: boolean; compress: boolean }) =>
    postJson<Record<string, unknown>>('/api/audio/listener/start', opts),
  stopListener: () => postJson<Record<string, unknown>>('/api/audio/listener/stop'),
  ingestListenerTranscript: (transcript: string, source: string) =>
    postJson<Record<string, unknown>>('/api/audio/listener/ingest', { transcript, source }),
  getVoiceUsers: () => reqJson<Array<{ user_id: string; name: string; whitelisted: boolean }>>('/api/voice/users'),
  getVoiceStatus: () => reqJson<Record<string, unknown>>('/api/voice/status'),
  addVoiceWhitelist: (user_id: string) => postJson<Record<string, unknown>>('/api/voice/whitelist', { user_id }),
  removeVoiceWhitelist: (user_id: string) =>
    reqJson<Record<string, unknown>>(`/api/voice/whitelist/${encodeURIComponent(user_id)}`, { method: 'DELETE' }),
  disconnectVoice: () => postJson<Record<string, unknown>>('/api/voice/disconnect'),

  // ── Lab: Training, Cognitive Battery, Pipeline, Consent ──────────────
  getTrainingProgress: () => reqJson<Record<string, unknown>>('/api/system/training/progress'),
  getTrainingRuns: () => reqJson<unknown>('/api/training/runs'),
  getTrainingRunLoss: (runId: string) => reqJson<unknown>(`/api/training/runs/${encodeURIComponent(runId)}/loss_curve`),
  getCognitiveStatus: () => reqJson<Record<string, unknown>>('/api/system/cognitive/status'),
  getCognitiveResults: () => reqJson<Record<string, unknown>>('/api/system/cognitive/results'),
  runCognitiveBattery: (section = '') =>
    postJson<Record<string, unknown>>('/api/system/cognitive/run', section ? { section } : {}),
  getPipelineStatus: () => reqJson<Record<string, unknown>>('/api/system/pipeline/status'),
  runPipeline: (opts: { dry_run?: boolean; smoke_only?: boolean }) =>
    postJson<Record<string, unknown>>('/api/system/pipeline/run', opts),
  getConsentLibrary: () => reqJson<Record<string, unknown>>('/api/consent/library'),
  getConsentResults: () => reqJson<unknown>('/api/consent/results'),
  getConsentStats: () => reqJson<Record<string, unknown>>('/api/consent/results/stats'),
  getConsentResultDetail: (resultId: string) =>
    reqJson<Record<string, unknown>>(`/api/consent/results/${encodeURIComponent(resultId)}`),
  runConsentTest: (test_id: string) => postJson<Record<string, unknown>>('/api/consent/test/run', { test_id }),
  runConsentTier: (tier: string) => postJson<Record<string, unknown>>('/api/consent/test/run-tier', { tier }),
  acknowledgeConsent: (result_id: string) => postJson<Record<string, unknown>>('/api/consent/acknowledge', { result_id }),

  // ── Diagnostics: Logs, Change Log, Terminal ──────────────────────────
  getLogServices: () => reqJson<Array<{ name: string; exists: boolean; size_bytes: number }>>('/api/logs/services'),
  getFilteredLogs: (service: string, levels: string[], limit = 1000) =>
    reqJson<{ lines: Array<{ text: string; level: string }> }>(
      `/api/logs/levels?service=${encodeURIComponent(service)}&levels=${encodeURIComponent(levels.join(','))}&limit=${limit}`,
    ),
  searchLogs: (service: string, q: string, opts?: { level?: string; regex?: boolean; limit?: number }) => {
    const qs = new URLSearchParams({ service, q });
    if (opts?.level) qs.set('level', opts.level);
    if (opts?.regex) qs.set('regex', 'true');
    if (opts?.limit) qs.set('limit', String(opts.limit));
    return reqJson<{ results: Array<{ line: number; text: string; level: string }>; total: number }>(
      `/api/logs/search?${qs.toString()}`,
    );
  },
  getChangelog: (service = '', type = '') => {
    const qs = new URLSearchParams();
    if (service) qs.set('service', service);
    if (type) qs.set('type', type);
    return reqJson<unknown>(`/api/changelog?${qs.toString()}`);
  },
  getTerminalContainers: () =>
    reqJson<Array<{ name: string; status: string; image: string }>>('/api/terminal/containers'),
};
