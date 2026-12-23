import React, { useEffect, useState } from 'react';
import { Flame, Moon, RefreshCw, ShieldCheck, Wrench } from 'lucide-react';
import { api } from '@/lib/api';
import { useTelemetryStore } from '@/stores/telemetryStore';

interface SurgeonProposal {
  repair_id: string;
  service?: string;
  file?: string;
  error_msg?: string;
  broken_code?: string;
  fixed_code?: string;
  status?: string;
  resolved_at?: string;
}

export const ImmuneFlyout: React.FC = () => {
  const doctor = useTelemetryStore((s) => s.doctor);
  const serenity = useTelemetryStore((s) => s.serenity);
  const sleep = useTelemetryStore((s) => s.sleep);
  const requestRefresh = useTelemetryStore((s) => s.requestRefresh);

  const [wakeTriggers, setWakeTriggers] = useState<{ discord_typing?: boolean; workstation_activity?: boolean }>({});
  const [surgeonApproval, setSurgeonApproval] = useState(true);
  const [surgeonQueue, setSurgeonQueue] = useState<SurgeonProposal[]>([]);
  const [surgeonHistory, setSurgeonHistory] = useState<SurgeonProposal[]>([]);
  const [expandedRepair, setExpandedRepair] = useState<string | null>(null);
  const [irritations, setIrritations] = useState<Array<Record<string, string>>>([]);
  const [dissonance, setDissonance] = useState<Array<{ file: string; status?: string; vital?: boolean }>>([]);
  const [parity, setParity] = useState<number | null>(null);
  const [chaosConfig, setChaosConfig] = useState<{ mode: string; schedule_interval_hours: number; drill_types: string[] }>({
    mode: 'triggered',
    schedule_interval_hours: 6,
    drill_types: ['container'],
  });
  // Full config as gaia-monkey returned it, so a save doesn't drop enabled/targets/cooldowns
  const chaosRaw = React.useRef<Record<string, unknown>>({});
  const [injecting, setInjecting] = useState(false);
  const [actionLog, setActionLog] = useState<Array<{ id: number; time: string; text: string; err?: boolean }>>([]);

  const log = (text: string, err = false) => {
    setActionLog((prev) => [{ id: Date.now() + Math.random(), time: new Date().toLocaleTimeString(), text, err }, ...prev].slice(0, 30));
  };

  const loadAll = async () => {
    const [wt, sc, sq, sh, irr, diss, cc] = await Promise.all([
      api.getWakeTriggers().catch(() => ({})),
      api.getSurgeonConfig().catch(() => ({})),
      api.getSurgeonQueue().catch(() => []),
      api.getSurgeonHistory().catch(() => []),
      api.getIrritations().catch(() => []),
      api.getDissonance().catch(() => null),
      api.getChaosConfig().catch(() => null),
    ]);
    setWakeTriggers(wt as typeof wakeTriggers);
    const approval = (sc as { approval_required?: unknown }).approval_required;
    if (typeof approval === 'boolean') setSurgeonApproval(approval);
    setSurgeonQueue(Array.isArray(sq) ? (sq as SurgeonProposal[]) : ((sq as { queue?: SurgeonProposal[] })?.queue || []));
    setSurgeonHistory(Array.isArray(sh) ? (sh as SurgeonProposal[]) : ((sh as { history?: SurgeonProposal[] })?.history || []));
    setIrritations(Array.isArray(irr) ? (irr as Array<Record<string, string>>) : (((irr as Record<string, unknown>)?.irritations as Array<Record<string, string>>) || []));
    if (diss) {
      const vital = new Set((diss.vital_divergent || []).map((d) => d.file));
      const all = diss.divergent_files || [...(diss.vital_divergent || []), ...(diss.standard_divergent || [])];
      setDissonance(all.map((d) => ({ file: d.file, status: d.status, vital: vital.has(d.file) })));
      setParity(typeof diss.parity_percent === 'number' ? diss.parity_percent : null);
    } else {
      setDissonance([]);
      setParity(null);
    }
    if (cc && typeof cc === 'object') {
      const c = cc as Record<string, unknown>;
      chaosRaw.current = c;
      setChaosConfig({
        mode: String(c.mode || 'triggered'),
        schedule_interval_hours: Number(c.schedule_interval_hours || 6),
        drill_types: Array.isArray(c.drill_types) ? (c.drill_types as string[]) : ['container'],
      });
    }
  };

  useEffect(() => {
    void loadAll();
  }, []);

  const sleepAction = async (act: 'sleep/wake' | 'sleep/force' | 'sleep/deep' | 'sleep/shutdown' | 'gpu/release' | 'gpu/reclaim') => {
    try {
      const r = await api.sleepAction(act);
      log(`${act}: ${JSON.stringify(r).slice(0, 80)}`);
      requestRefresh();
    } catch (e) {
      log(`${act}: ${(e as Error).message}`, true);
    }
  };

  const serScore = serenity?.score ?? 0;
  const serThreshold = serenity?.threshold ?? 10;
  const serPct = Math.min(100, Math.round((serScore / Math.max(0.1, serThreshold)) * 100));
  const alarms = Array.isArray(doctor?.active_alarms) ? doctor.active_alarms : [];

  return (
    <div className="h-full overflow-y-auto p-4 space-y-4">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-secondary)' }}>
          Operations, Sleep &amp; Immune System
        </span>
        <button
          type="button"
          onClick={() => {
            requestRefresh();
            void loadAll();
          }}
          className="p-1.5 rounded-lg hover:bg-white/10 cursor-pointer"
          style={{ color: 'var(--text-muted)' }}
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Sleep & Wake Triggers */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="glass-panel p-3.5 space-y-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold flex items-center gap-1.5">
              <Moon className="w-3.5 h-3.5" style={{ color: 'var(--accent-prime)' }} /> Sleep &amp; GPU Ops
            </span>
            <span className="font-mono text-[11px]" style={{ color: 'var(--accent-core)' }}>
              {String(sleep?.state || sleep?.sleep_state || '--')}
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <button type="button" onClick={() => void sleepAction('sleep/wake')} className="px-2.5 py-1 rounded-lg cursor-pointer" style={{ background: 'var(--accent-core)', color: '#060811' }}>
              Wake
            </button>
            <button type="button" onClick={() => void sleepAction('sleep/force')} className="px-2.5 py-1 rounded-lg cursor-pointer" style={{ border: '1px solid var(--accent-warn)', color: 'var(--accent-warn)' }}>
              Sleep Now
            </button>
            <button type="button" onClick={() => void sleepAction('sleep/deep')} className="px-2.5 py-1 rounded-lg cursor-pointer" style={{ border: '1px solid var(--border-strong)', color: 'var(--text-secondary)' }}>
              Deep Sleep
            </button>
            <button type="button" onClick={() => void sleepAction('gpu/release')} className="px-2.5 py-1 rounded-lg cursor-pointer" style={{ border: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}>
              Release GPU
            </button>
            <button type="button" onClick={() => void sleepAction('gpu/reclaim')} className="px-2.5 py-1 rounded-lg cursor-pointer" style={{ border: '1px solid var(--accent-ok)', color: 'var(--accent-ok)' }}>
              Reclaim GPU
            </button>
          </div>
          <div className="pt-2 border-t space-y-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
            <label className="flex items-center justify-between cursor-pointer">
              <span style={{ color: 'var(--text-secondary)' }}>Auto-Sleep Enabled</span>
              <input
                type="checkbox"
                checked={Boolean(sleep?.auto_sleep_enabled ?? true)}
                onChange={(e) => void api.toggleAutoSleep(e.target.checked).then(() => { log(`Auto-sleep: ${e.target.checked}`); requestRefresh(); })}
              />
            </label>
            <label className="flex items-center justify-between cursor-pointer">
              <span style={{ color: 'var(--text-secondary)' }}>Wake Prime on Discord Typing</span>
              <input
                type="checkbox"
                checked={Boolean(wakeTriggers.discord_typing)}
                onChange={(e) => {
                  const v = e.target.checked;
                  setWakeTriggers((p) => ({ ...p, discord_typing: v }));
                  void api
                    .setWakeTrigger('discord_typing', v)
                    .then((r) => {
                      if (r.wake_config) setWakeTriggers((p) => ({ ...p, ...r.wake_config }));
                      log(`Discord typing trigger: ${v}`);
                    })
                    .catch((e: Error) => {
                      setWakeTriggers((p) => ({ ...p, discord_typing: !v }));
                      log(`Discord typing trigger: ${e.message}`, true);
                    });
                }}
              />
            </label>
            <label className="flex items-center justify-between cursor-pointer">
              <span style={{ color: 'var(--text-secondary)' }}>Wake Prime on Workstation Activity</span>
              <input
                type="checkbox"
                checked={Boolean(wakeTriggers.workstation_activity)}
                onChange={(e) => {
                  const v = e.target.checked;
                  setWakeTriggers((p) => ({ ...p, workstation_activity: v }));
                  void api
                    .setWakeTrigger('workstation_activity', v)
                    .then((r) => {
                      if (r.wake_config) setWakeTriggers((p) => ({ ...p, ...r.wake_config }));
                      log(`Workstation trigger: ${v}`);
                    })
                    .catch((e: Error) => {
                      setWakeTriggers((p) => ({ ...p, workstation_activity: !v }));
                      log(`Workstation trigger: ${e.message}`, true);
                    });
                }}
              />
            </label>
          </div>
        </div>

        {/* Chaos Monkey & Serenity */}
        <div className="glass-panel p-3.5 space-y-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold flex items-center gap-1.5">
              <Flame className="w-3.5 h-3.5" style={{ color: 'var(--accent-warn)' }} /> Chaos Monkey &amp; Serenity
            </span>
            <span
              className="px-2 py-0.5 rounded-full text-[10px] font-semibold"
              style={{
                background: serenity?.serene ? 'rgba(52,211,153,0.18)' : 'rgba(245,158,11,0.18)',
                color: serenity?.serene ? 'var(--accent-ok)' : 'var(--accent-warn)',
              }}
            >
              {serenity?.serene ? '☯ Serene' : `${serScore.toFixed(1)} / ${serThreshold.toFixed(1)}`}
            </span>
          </div>
          <div className="h-2 rounded-full overflow-hidden" style={{ background: 'var(--bg-input)' }}>
            <div className="h-full rounded-full" style={{ width: `${serPct}%`, background: serPct > 65 ? 'var(--accent-ok)' : 'var(--accent-warn)' }} />
          </div>
          <div className="flex items-center gap-2">
            <span style={{ color: 'var(--text-muted)' }}>Mode</span>
            <select
              value={chaosConfig.mode}
              onChange={(e) => {
                const next = { ...chaosConfig, mode: e.target.value };
                setChaosConfig(next);
                void api
                  .saveChaosConfig({ ...chaosRaw.current, ...next })
                  .then(() => {
                    chaosRaw.current = { ...chaosRaw.current, ...next };
                    log(`Chaos mode: ${next.mode}`);
                  })
                  .catch((err: Error) => log(`Chaos config save failed: ${err.message}`, true));
              }}
              className="px-2 py-1 rounded text-xs"
              style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
            >
              {['triggered', 'scheduled', 'random', 'persistent'].map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
            <button
              type="button"
              disabled={injecting}
              onClick={async () => {
                setInjecting(true);
                try {
                  const r = await api.injectChaos();
                  log(`Chaos injected: ${JSON.stringify(r).slice(0, 90)}`);
                } catch (e) {
                  log(`Chaos inject failed: ${(e as Error).message}`, true);
                } finally {
                  setInjecting(false);
                }
              }}
              className="ml-auto px-3 py-1 rounded-lg font-medium cursor-pointer disabled:opacity-45"
              style={{ background: 'rgba(245,158,11,0.2)', border: '1px solid var(--accent-warn)', color: 'var(--accent-warn)' }}
            >
              {injecting ? 'Injecting…' : '⚡ Inject Chaos'}
            </button>
          </div>
        </div>
      </div>

      {/* Doctor & Immunity */}
      <div className="glass-panel p-3.5 space-y-2.5 text-xs">
        <div className="flex items-center justify-between">
          <span className="font-semibold flex items-center gap-1.5">
            <ShieldCheck className="w-4 h-4" style={{ color: 'var(--accent-ok)' }} /> Doctor &amp; Immune Diagnostics
          </span>
          <div className="flex items-center gap-3 text-[11px]">
            <span>Irritations: <strong>{irritations.length}</strong></span>
            <span title={parity != null ? `Live vs candidate parity ${parity}%` : undefined}>
              Dissonance: <strong>{dissonance.length}</strong>
              {parity != null && <span style={{ color: 'var(--text-muted)' }}> ({parity}% parity)</span>}
            </span>
            <span style={{ color: alarms.length > 0 ? 'var(--accent-danger)' : 'var(--accent-ok)' }}>
              Alarms: <strong>{alarms.length}</strong>
            </span>
          </div>
        </div>

        {alarms.length > 0 && (
          <div className="space-y-1">
            {alarms.map((a, i) => (
              <div key={i} className="px-2.5 py-1.5 rounded-lg text-[11px]" style={{ background: 'rgba(244,63,94,0.16)', color: 'var(--accent-danger)' }}>
                {a}
              </div>
            ))}
          </div>
        )}

        {dissonance.length > 0 && (
          <div className="max-h-24 overflow-y-auto space-y-1">
            {dissonance.map((d) => (
              <div key={d.file} className="flex items-center gap-2 px-2 py-1 rounded text-[11px]" style={{ background: 'var(--bg-input)' }}>
                <span className="font-semibold" style={{ color: d.vital ? 'var(--accent-danger)' : 'var(--accent-warn)' }}>
                  {d.vital ? 'VITAL' : 'drift'}
                </span>
                <span className="truncate flex-1 font-mono" title={d.file}>{d.file}</span>
              </div>
            ))}
          </div>
        )}

        {irritations.length > 0 && (
          <div className="max-h-32 overflow-y-auto space-y-1">
            {irritations.slice(0, 12).map((irr, i) => (
              <div key={i} className="flex items-center gap-2 px-2 py-1 rounded text-[11px]" style={{ background: 'var(--bg-input)' }}>
                <span className="font-semibold" style={{ color: 'var(--accent-warn)' }}>{irr.service}</span>
                <span className="truncate flex-1">{irr.pattern || irr.message || irr.line}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Surgeon Repair Approval Queue */}
      <div className="glass-panel p-3.5 space-y-2.5 text-xs">
        <div className="flex items-center justify-between">
          <span className="font-semibold flex items-center gap-1.5">
            <Wrench className="w-3.5 h-3.5" style={{ color: 'var(--accent-core)' }} /> Surgeon ({surgeonQueue.length} pending · {surgeonHistory.length} recent)
          </span>
          <button
            type="button"
            onClick={async () => {
              const next = !surgeonApproval;
              setSurgeonApproval(next);
              try {
                const r = await api.setSurgeonConfig(next);
                const actual = typeof r.approval_required === 'boolean' ? r.approval_required : next;
                setSurgeonApproval(actual);
                log(`Surgeon human approval: ${actual ? 'ON' : 'OFF'}`);
              } catch (e) {
                setSurgeonApproval(!next);
                log(`Surgeon approval toggle failed: ${(e as Error).message}`, true);
              }
            }}
            className="px-2.5 py-1 rounded-lg text-[11px] cursor-pointer"
            style={{
              background: surgeonApproval ? 'rgba(245,158,11,0.18)' : 'var(--bg-input)',
              border: '1px solid var(--border-subtle)',
              color: surgeonApproval ? 'var(--accent-warn)' : 'var(--text-secondary)',
            }}
          >
            Human Approval: {surgeonApproval ? 'ON' : 'OFF'}
          </button>
        </div>

        {surgeonQueue.length === 0 ? (
          <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>No pending code repair proposals.</div>
        ) : (
          <div className="space-y-2">
            {surgeonQueue.map((p) => (
              <div key={p.repair_id} className="rounded-lg overflow-hidden" style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}>
                <div
                  onClick={() => setExpandedRepair(expandedRepair === p.repair_id ? null : p.repair_id)}
                  className="flex items-center justify-between px-3 py-2 cursor-pointer"
                >
                  <span className="font-mono text-[11px]">{p.repair_id} · {p.service} · {p.file?.split('/').pop()}</span>
                  <span className="text-[10px]" style={{ color: 'var(--accent-core)' }}>
                    {expandedRepair === p.repair_id ? 'Hide Diff' : 'Review Diff'}
                  </span>
                </div>
                {expandedRepair === p.repair_id && (
                  <div className="p-3 border-t space-y-2 text-[11px]" style={{ borderColor: 'var(--border-subtle)' }}>
                    {p.error_msg && <div style={{ color: 'var(--accent-danger)' }}>{p.error_msg.slice(0, 300)}</div>}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      <pre className="p-2 rounded overflow-x-auto text-[10px]" style={{ background: 'rgba(244,63,94,0.08)' }}>{(p.broken_code || '').slice(0, 500)}</pre>
                      <pre className="p-2 rounded overflow-x-auto text-[10px]" style={{ background: 'rgba(52,211,153,0.08)' }}>{(p.fixed_code || '').slice(0, 500)}</pre>
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => void api.approveSurgeonRepair(p.repair_id).then(() => { log(`Approved ${p.repair_id}`); void loadAll(); })}
                        className="px-3 py-1 rounded font-medium cursor-pointer"
                        style={{ background: 'var(--accent-ok)', color: '#060811' }}
                      >
                        Approve
                      </button>
                      <button
                        type="button"
                        onClick={() => void api.rejectSurgeonRepair(p.repair_id).then(() => { log(`Rejected ${p.repair_id}`); void loadAll(); })}
                        className="px-3 py-1 rounded font-medium cursor-pointer"
                        style={{ border: '1px solid var(--accent-danger)', color: 'var(--accent-danger)' }}
                      >
                        Reject
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Action Log */}
      {actionLog.length > 0 && (
        <div className="glass-panel p-3 space-y-1 text-[11px] font-mono">
          <div className="text-[10px] font-sans uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>Session Action Log</div>
          {actionLog.slice(0, 8).map((entry) => (
            <div key={entry.id} style={{ color: entry.err ? 'var(--accent-danger)' : 'var(--accent-ok)' }}>
              [{entry.time}] {entry.text}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
