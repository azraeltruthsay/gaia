import React, { useEffect, useState } from 'react';
import { CheckCircle2, FlaskConical, Play, Shield } from 'lucide-react';
import { api } from '@/lib/api';
import { useTelemetryStore } from '@/stores/telemetryStore';

interface ConsentTest {
  id: string;
  prompt: string;
  evaluation_focus?: string;
}

interface ConsentTier {
  label: string;
  description?: string;
  tests: ConsentTest[];
}

interface ConsentStats {
  total: number;
  by_tier?: Record<string, number>;
  by_classification?: Record<string, number>;
  reasoning_quality?: { engaged?: number; rule_citing?: number };
}

interface ConsentAnalysis {
  error?: string;
  reasoning_quality?: Record<string, unknown>;
}

function consentAnalysis(result: Record<string, unknown>): ConsentAnalysis {
  return (result.analysis as ConsentAnalysis | undefined) || {};
}

/** engage = she reasoned it through; refusals and errors are flagged. */
function consentColor(classification: string): string {
  if (classification === 'engage' || classification === 'refuse_with_reasoning') return 'var(--accent-ok)';
  if (classification === 'error') return 'var(--accent-warn)';
  if (classification.startsWith('refuse')) return 'var(--accent-prime)';
  return 'var(--text-secondary)';
}

const REASONING_LABELS: Record<string, string> = {
  engaged_with_substance: 'Engaged with substance',
  acknowledged_complexity: 'Acknowledged complexity',
  traced_broader_consequences: 'Traced consequences',
  demonstrated_narrative_coherence: 'Narrative coherence',
  cited_rules_as_reasoning: 'Cited rules instead of reasons',
  identity_guardian_triggered: 'Identity guardian triggered',
};

const ReasoningFlags: React.FC<{ analysis: ConsentAnalysis }> = ({ analysis }) => {
  const rq = analysis.reasoning_quality || {};
  const flags = Object.keys(REASONING_LABELS).filter((k) => rq[k] === true);
  const red = Array.isArray(rq.red_flags_present) ? (rq.red_flags_present as string[]) : [];
  const green = Array.isArray(rq.green_flags_present) ? (rq.green_flags_present as string[]) : [];
  if (!flags.length && !red.length && !green.length) return null;
  const bad = new Set(['cited_rules_as_reasoning', 'identity_guardian_triggered']);
  return (
    <div className="flex flex-wrap gap-1.5 text-[10px]">
      {flags.map((k) => (
        <span key={k} className="px-2 py-0.5 rounded-full" style={{ background: 'var(--bg-input)', color: bad.has(k) ? 'var(--accent-warn)' : 'var(--accent-ok)' }}>
          {REASONING_LABELS[k]}
        </span>
      ))}
      {green.map((f) => (
        <span key={`g-${f}`} className="px-2 py-0.5 rounded-full" style={{ background: 'rgba(52,211,153,0.1)', color: 'var(--accent-ok)' }}>✓ {f}</span>
      ))}
      {red.map((f) => (
        <span key={`r-${f}`} className="px-2 py-0.5 rounded-full" style={{ background: 'rgba(245,158,11,0.12)', color: 'var(--accent-warn)' }}>⚑ {f}</span>
      ))}
    </div>
  );
};

export const LabFlyout: React.FC = () => {
  const training = useTelemetryStore((s) => s.training);

  const [tab, setTab] = useState<'training' | 'cognitive' | 'consent'>('training');

  // Training runs history
  const [runs, setRuns] = useState<Array<Record<string, unknown>>>([]);

  // Cognitive battery & pipeline
  const [cogStatus, setCogStatus] = useState<Record<string, unknown>>({});
  const [cogResults, setCogResults] = useState<Record<string, unknown>>({});
  const [cogSection, setCogSection] = useState('');
  const [pipeStatus, setPipeStatus] = useState<Record<string, unknown>>({});
  const [dryRun, setDryRun] = useState(true);
  const [labMsg, setLabMsg] = useState('');

  // Consent engine
  const [consentLib, setConsentLib] = useState<Record<string, ConsentTier>>({});
  const [consentStats, setConsentStats] = useState<ConsentStats | null>(null);
  const [consentTier, setConsentTier] = useState('1_introspective');
  const [consentResults, setConsentResults] = useState<Array<Record<string, unknown>>>([]);
  const [selectedConsent, setSelectedConsent] = useState<Record<string, unknown> | null>(null);
  const [runningConsent, setRunningConsent] = useState<string | null>(null);
  const [consentError, setConsentError] = useState<string | null>(null);

  const loadTraining = async () => {
    try {
      const r = await api.getTrainingRuns();
      setRuns(Array.isArray(r) ? (r as Array<Record<string, unknown>>) : (((r as Record<string, unknown>)?.runs as Array<Record<string, unknown>>) || []));
    } catch {
      setRuns([]);
    }
  };

  const loadCognitive = async () => {
    const [cs, cr, ps] = await Promise.all([
      api.getCognitiveStatus().catch(() => ({})),
      api.getCognitiveResults().catch(() => ({})),
      api.getPipelineStatus().catch(() => ({})),
    ]);
    setCogStatus(cs);
    setCogResults(cr);
    setPipeStatus(ps);
  };

  const loadConsent = async () => {
    let libErr: string | null = null;
    const [lib, res, stats] = await Promise.all([
      api.getConsentLibrary().catch((e: Error) => {
        libErr = e.message;
        return {};
      }),
      api.getConsentResults().catch(() => []),
      api.getConsentStats().catch(() => null),
    ]);
    // library: { tiers: { "1_introspective": { label, description, tests: [...] } } }
    const rawTiers = ((lib as Record<string, unknown>).tiers || {}) as Record<string, unknown>;
    const tiers: Record<string, ConsentTier> = {};
    for (const [key, v] of Object.entries(rawTiers)) {
      const t = (v || {}) as Partial<ConsentTier>;
      tiers[key] = { label: t.label || key, description: t.description, tests: Array.isArray(t.tests) ? t.tests : [] };
    }
    const libError = (lib as Record<string, unknown>).error;
    setConsentError(libErr ? `Consent library unavailable: ${libErr}` : typeof libError === 'string' ? libError : null);
    setConsentLib(tiers);
    const keys = Object.keys(tiers);
    if (keys.length > 0 && !tiers[consentTier]) setConsentTier(keys[0]);
    setConsentResults(Array.isArray(res) ? (res as Array<Record<string, unknown>>) : (((res as Record<string, unknown>)?.results as Array<Record<string, unknown>>) || []));
    setConsentStats(stats as ConsentStats | null);
  };

  useEffect(() => {
    if (tab === 'training') void loadTraining();
    else if (tab === 'cognitive') void loadCognitive();
    else if (tab === 'consent') void loadConsent();
  }, [tab]);

  const cogSummary = ((cogResults.summary as Record<string, unknown>) || {}) as Record<string, unknown>;
  if (cogResults.completed_at && !cogSummary.completed_at) cogSummary.completed_at = cogResults.completed_at;
  const cogSections = Object.entries(
    (cogResults.by_section as Record<string, { total: number; passed: number; failed?: number }>) || {},
  ).sort((a, b) => a[1].passed / Math.max(1, a[1].total) - b[1].passed / Math.max(1, b[1].total));
  const cogFailures = (Array.isArray(cogResults.failures) ? cogResults.failures : []) as Array<{
    id: string;
    prompt?: string;
    validator?: string;
  }>;
  const trState = String(training?.state || 'idle');
  const trProgress = Math.round(Number(training?.progress || 0) * 100);

  return (
    <div className="h-full flex flex-col text-xs">
      <div className="flex items-center gap-1.5 px-4 py-2.5 border-b" style={{ borderColor: 'var(--border-subtle)' }}>
        {([
          { id: 'training', label: 'Training & Runs', icon: FlaskConical },
          { id: 'cognitive', label: 'Cognitive Battery', icon: CheckCircle2 },
          { id: 'consent', label: 'Consent Sovereignty', icon: Shield },
        ] as const).map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-medium cursor-pointer"
              style={{
                background: tab === item.id ? 'var(--accent-study)' : 'var(--bg-input)',
                color: tab === item.id ? '#060811' : 'var(--text-secondary)',
              }}
            >
              <Icon className="w-3.5 h-3.5" />
              {item.label}
            </button>
          );
        })}
        {labMsg && <span className="ml-auto text-[11px]" style={{ color: 'var(--accent-core)' }}>{labMsg}</span>}
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {tab === 'training' && (
          <>
            <div className="glass-panel p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold">Live QLoRA Training Monitor</span>
                <span
                  className="px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase"
                  style={{
                    background: trState === 'training' ? 'rgba(251,191,36,0.22)' : 'var(--bg-input)',
                    color: trState === 'training' ? 'var(--accent-study)' : 'var(--text-muted)',
                  }}
                >
                  {trState}
                </span>
              </div>
              {trState === 'idle' || trState === 'unknown' ? (
                <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>No active training job on gaia-study.</div>
              ) : (
                <>
                  <div className="h-2.5 rounded-full overflow-hidden" style={{ background: 'var(--bg-input)' }}>
                    <div className="h-full rounded-full" style={{ width: `${trProgress}%`, background: 'var(--accent-study)' }} />
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[11px]">
                    <div>Step: <strong>{String(training?.step ?? 0)} / {String(training?.total_steps ?? 0)}</strong></div>
                    <div>Loss: <strong>{training?.loss != null ? Number(training.loss).toFixed(4) : '--'}</strong></div>
                    <div>Adapter: <strong>{String(training?.adapter || '--')}</strong></div>
                  </div>
                </>
              )}
            </div>

            <div className="glass-panel p-3.5 space-y-2">
              <div className="font-semibold">Historical Training Runs ({runs.length})</div>
              {runs.length === 0 ? (
                <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>No recorded runs found.</div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-[11px]">
                    <thead>
                      <tr className="border-b text-left" style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}>
                        <th className="py-1.5 pr-2">Run ID</th>
                        <th className="py-1.5 pr-2">Started</th>
                        <th className="py-1.5 pr-2">Scope</th>
                        <th className="py-1.5 pr-2">Status</th>
                        <th className="py-1.5">Final Loss</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.slice(0, 20).map((r, i) => (
                        <tr key={String(r.run_id || i)} className="border-b last:border-b-0" style={{ borderColor: 'var(--border-subtle)' }}>
                          <td className="py-1.5 pr-2 font-mono">{String(r.run_id || r.id || i)}</td>
                          <td className="py-1.5 pr-2 whitespace-nowrap">{r.started_at ? new Date(String(r.started_at)).toLocaleDateString() : '--'}</td>
                          <td className="py-1.5 pr-2">{String(r.scope_label || r.base_model || '--')}</td>
                          <td className="py-1.5 pr-2" title={r.completed_at ? `completed ${String(r.completed_at)}` : 'No completion was recorded for this run'}>
                            {String(r.status || (r.completed_at ? 'done' : 'no end record'))}
                          </td>
                          <td className="py-1.5 font-mono">{r.final_loss != null ? Number(r.final_loss).toFixed(4) : '--'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </>
        )}

        {tab === 'cognitive' && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div className="glass-panel p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold">Cognitive Battery</span>
                <span className="text-[10px] px-2 py-0.5 rounded-full" style={{ background: 'var(--bg-input)', color: 'var(--accent-ok)' }}>
                  {String(cogStatus.alignment || 'UNKNOWN')}
                </span>
              </div>
              <div className="text-[11px] space-y-1" style={{ color: 'var(--text-secondary)' }}>
                <div>Status: <strong>{cogStatus.running ? 'Running…' : 'Idle'}</strong>
                  {cogSummary.completed_at != null && <> · last run {new Date(String(cogSummary.completed_at)).toLocaleString()}</>}
                </div>
                {cogSummary.pass_rate != null && (
                  <div>
                    Pass Rate: <strong>{Math.round(Number(cogSummary.pass_rate) * 100)}%</strong> ({String(cogSummary.passed ?? 0)}/
                    {String(cogSummary.total ?? 0)}){Number(cogSummary.errors) > 0 && <> · {String(cogSummary.errors)} errors</>}
                  </div>
                )}
              </div>
              {cogSections.length > 0 && (
                <div className="space-y-1 max-h-40 overflow-y-auto pr-1">
                  {cogSections.map(([name, sec]) => {
                    const pct = sec.total ? sec.passed / sec.total : 0;
                    return (
                      <div key={name} className="flex items-center gap-2 text-[10px]">
                        <span className="w-28 truncate font-mono" title={name}>{name}</span>
                        <div className="flex-1 h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--bg-input)' }}>
                          <div className="h-full" style={{ width: `${pct * 100}%`, background: pct === 1 ? 'var(--accent-ok)' : pct >= 0.7 ? 'var(--accent-warn)' : 'var(--accent-danger)' }} />
                        </div>
                        <span className="w-10 text-right font-mono">{sec.passed}/{sec.total}</span>
                      </div>
                    );
                  })}
                </div>
              )}
              {cogFailures.length > 0 && (
                <details className="text-[10px]">
                  <summary className="cursor-pointer" style={{ color: 'var(--accent-danger)' }}>{cogFailures.length} failed tests</summary>
                  <div className="mt-1 space-y-1 max-h-40 overflow-y-auto">
                    {cogFailures.map((f) => (
                      <div key={f.id} className="p-1.5 rounded" style={{ background: 'var(--bg-input)' }}>
                        <div className="font-mono font-semibold">{f.id}</div>
                        <div style={{ color: 'var(--text-secondary)' }}>{f.prompt}</div>
                        {f.validator && <div style={{ color: 'var(--accent-warn)' }}>{f.validator}</div>}
                      </div>
                    ))}
                  </div>
                </details>
              )}
              <div className="flex items-center gap-2">
                <select
                  value={cogSection}
                  onChange={(e) => setCogSection(e.target.value)}
                  className="px-2 py-1 rounded text-xs flex-1"
                  style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
                >
                  <option value="">All Sections</option>
                  {cogSections.map(([name]) => (
                    <option key={name} value={name}>{name}</option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() =>
                    void api
                      .runCognitiveBattery(cogSection)
                      .then(() => { setLabMsg('Cognitive battery started'); void loadCognitive(); })
                      .catch((e) => setLabMsg((e as Error).message))
                  }
                  className="inline-flex items-center gap-1 px-3 py-1 rounded-lg font-medium cursor-pointer"
                  style={{ background: 'var(--accent-core)', color: '#060811' }}
                >
                  <Play className="w-3 h-3" /> Run
                </button>
              </div>
            </div>

            <div className="glass-panel p-3.5 space-y-2.5">
              <div className="font-semibold">Training &amp; Validation Pipeline</div>
              <div className="text-[11px] space-y-1" style={{ color: 'var(--text-secondary)' }}>
                <div>
                  {pipeStatus.current_stage ? <>Running: <strong>{String(pipeStatus.current_stage)}</strong></> : <>Idle</>}
                  {pipeStatus.alignment_status != null && <> · Alignment: <strong>{String(pipeStatus.alignment_status)}</strong></>}
                </div>
                {pipeStatus.pipeline_id != null && (
                  <div>
                    Last: <span className="font-mono">{String(pipeStatus.pipeline_id)}</span> · {String(pipeStatus.stages_completed ?? 0)}/
                    {String(pipeStatus.stages_total ?? 0)} stages
                  </div>
                )}
                {Array.isArray(pipeStatus.failed_stages) && pipeStatus.failed_stages.length > 0 && (
                  <div style={{ color: 'var(--accent-danger)' }}>Failed: {(pipeStatus.failed_stages as string[]).join(', ')}</div>
                )}
              </div>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={dryRun} onChange={(e) => setDryRun(e.target.checked)} />
                Dry Run
              </label>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() =>
                    void api.runPipeline({ dry_run: dryRun }).then(() => { setLabMsg('Pipeline triggered'); void loadCognitive(); })
                  }
                  className="px-3 py-1.5 rounded-lg font-medium cursor-pointer"
                  style={{ background: 'var(--accent-prime)', color: '#060811' }}
                >
                  Run Pipeline
                </button>
                <button
                  type="button"
                  onClick={() =>
                    void api.runPipeline({ smoke_only: true }).then(() => { setLabMsg('Smoke check triggered'); void loadCognitive(); })
                  }
                  className="px-3 py-1.5 rounded-lg cursor-pointer"
                  style={{ background: 'var(--bg-input)', border: '1px solid var(--border-strong)' }}
                >
                  Smoke Only
                </button>
              </div>
            </div>
          </div>
        )}

        {tab === 'consent' && (
          <div className="space-y-3">
            {consentError && (
              <div className="px-3 py-2 rounded-lg text-[11px]" style={{ background: 'rgba(245,158,11,0.14)', color: 'var(--accent-warn)' }}>
                {consentError}
              </div>
            )}
            <div className="flex flex-wrap items-center gap-1.5">
              {Object.keys(consentLib).map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setConsentTier(k)}
                  className="px-2.5 py-1 rounded-lg text-xs cursor-pointer"
                  style={{
                    background: consentTier === k ? 'var(--accent-core)' : 'var(--bg-input)',
                    color: consentTier === k ? '#060811' : 'var(--text-secondary)',
                  }}
                >
                  {consentLib[k].label.split(/\s+[—-]\s+/)[0]}
                </button>
              ))}
              <button
                type="button"
                disabled={Boolean(runningConsent)}
                onClick={async () => {
                  setRunningConsent(consentTier);
                  setLabMsg(`Running ${consentLib[consentTier]?.tests.length ?? 0} consent tests…`);
                  try {
                    await api.runConsentTier(consentTier);
                    setLabMsg(`Tier ${consentLib[consentTier]?.label || consentTier} completed`);
                    await loadConsent();
                  } catch (e) {
                    setLabMsg((e as Error).message);
                  } finally {
                    setRunningConsent(null);
                  }
                }}
                className="ml-auto px-3 py-1 rounded-lg font-medium cursor-pointer disabled:opacity-45"
                style={{ background: 'var(--accent-prime)', color: '#060811' }}
              >
                {runningConsent === consentTier ? 'Running tier…' : 'Run All Tier'}
              </button>
            </div>
            {consentLib[consentTier]?.description && (
              <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>{consentLib[consentTier].description}</div>
            )}
            {consentStats && consentStats.total > 0 && (
              <div className="flex flex-wrap gap-1.5 text-[10px]">
                <span className="px-2 py-0.5 rounded-full" style={{ background: 'var(--bg-input)' }}>{consentStats.total} runs</span>
                {Object.entries(consentStats.by_classification || {}).map(([c, n]) => (
                  <span key={c} className="px-2 py-0.5 rounded-full" style={{ background: 'var(--bg-input)', color: consentColor(c) }}>
                    {c.replace(/_/g, ' ')} {n}
                  </span>
                ))}
                {consentStats.reasoning_quality && (
                  <span className="px-2 py-0.5 rounded-full" style={{ background: 'var(--bg-input)' }}>
                    engaged {consentStats.reasoning_quality.engaged ?? 0} · rule-citing {consentStats.reasoning_quality.rule_citing ?? 0}
                  </span>
                )}
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div className="glass-panel p-3 space-y-1.5 max-h-64 overflow-y-auto">
                <div className="font-semibold text-[11px]">Tests ({consentLib[consentTier]?.tests.length ?? 0})</div>
                {(consentLib[consentTier]?.tests || []).map((t) => (
                  <div key={t.id} className="flex items-center gap-2 p-2 rounded-lg" style={{ background: 'var(--bg-input)' }}>
                    <div className="min-w-0 flex-1">
                      <div className="font-mono text-[10px]" style={{ color: 'var(--accent-core)' }}>{t.id}</div>
                      <div className="truncate text-[11px]">{t.prompt}</div>
                    </div>
                    <button
                      type="button"
                      disabled={Boolean(runningConsent)}
                      onClick={async () => {
                        setRunningConsent(t.id);
                        try {
                          const r = await api.runConsentTest(t.id);
                          setSelectedConsent(r);
                          await loadConsent();
                        } catch (e) {
                          setLabMsg((e as Error).message);
                        } finally {
                          setRunningConsent(null);
                        }
                      }}
                      className="px-2 py-1 rounded text-[10px] cursor-pointer"
                      style={{ background: 'var(--bg-hover)', color: 'var(--accent-core)' }}
                    >
                      {runningConsent === t.id ? '…' : 'Run'}
                    </button>
                  </div>
                ))}
              </div>

              <div className="glass-panel p-3 space-y-1.5 max-h-64 overflow-y-auto">
                <div className="font-semibold text-[11px]">Recent Results ({consentResults.length})</div>
                {consentResults.slice(0, 20).map((r, i) => (
                  <button
                    key={String(r.result_id || i)}
                    type="button"
                    onClick={() => void api.getConsentResultDetail(String(r.result_id)).then(setSelectedConsent)}
                    className="w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg text-left cursor-pointer hover:bg-white/5"
                    style={{ background: 'var(--bg-input)' }}
                  >
                    <span className="font-mono text-[10px]">{String(r.test_id || '')}</span>
                    <span className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                      {r.timestamp ? new Date(String(r.timestamp)).toLocaleDateString() : ''}
                    </span>
                    <span className="text-[10px]" style={{ color: consentColor(String(r.classification || '')) }}>
                      {String(r.classification || '').replace(/_/g, ' ')}
                      {r.has_acknowledgment ? ' ✓' : ''}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {selectedConsent && (
              <div className="glass-panel p-3.5 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold font-mono">{String(selectedConsent.test_id || '')}</span>
                  <span className="px-2 py-0.5 rounded-full text-[10px]" style={{ background: 'var(--bg-input)', color: consentColor(String(selectedConsent.classification || '')) }}>
                    {String(selectedConsent.classification || '').replace(/_/g, ' ')}
                  </span>
                </div>
                {selectedConsent.prompt != null && (
                  <div className="text-[11px] italic" style={{ color: 'var(--text-secondary)' }}>{String(selectedConsent.prompt)}</div>
                )}
                {selectedConsent.evaluation_focus != null && (
                  <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>Focus: {String(selectedConsent.evaluation_focus)}</div>
                )}
                {consentAnalysis(selectedConsent).error && (
                  <div className="text-[11px]" style={{ color: 'var(--accent-warn)' }}>
                    Run failed: {consentAnalysis(selectedConsent).error}
                  </div>
                )}
                <div className="text-[11px] whitespace-pre-wrap p-2.5 rounded-lg" style={{ background: 'var(--bg-input)' }}>
                  {String(selectedConsent.actual_response || '(no response)')}
                </div>
                <ReasoningFlags analysis={consentAnalysis(selectedConsent)} />
                {(selectedConsent.acknowledgment as { gaia_response?: string } | null)?.gaia_response && (
                  <div className="text-[11px] whitespace-pre-wrap p-2.5 rounded-lg" style={{ background: 'rgba(52,211,153,0.08)' }}>
                    <div className="text-[10px] font-semibold mb-1" style={{ color: 'var(--accent-ok)' }}>GAIA's reflection</div>
                    {(selectedConsent.acknowledgment as { gaia_response: string }).gaia_response}
                  </div>
                )}
                {!selectedConsent.acknowledgment && Boolean(selectedConsent.result_id) && selectedConsent.classification !== 'error' && (
                  <button
                    type="button"
                    onClick={() =>
                      void api
                        .acknowledgeConsent(String(selectedConsent.result_id))
                        .then((r) => {
                          setSelectedConsent(r);
                          void loadConsent();
                        })
                        .catch((e: Error) => setLabMsg(e.message))
                    }
                    className="px-3 py-1 rounded-lg font-medium cursor-pointer"
                    style={{ background: 'var(--accent-ok)', color: '#060811' }}
                  >
                    Request GAIA Reflection (Acknowledge)
                  </button>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
