import React, { useEffect, useRef, useState } from 'react';
import * as d3 from 'd3';
import DOMPurify from 'dompurify';
import { marked } from 'marked';
import { ArrowLeft, Cpu, GitBranch, RefreshCw, ShieldAlert } from 'lucide-react';
import { api } from '@/lib/api';
import { useTelemetryStore } from '@/stores/telemetryStore';

interface BlueprintSummary {
  id: string;
  role: string;
  status: string;
  genesis?: boolean;
}

interface GraphNode {
  id: string;
  label?: string;
  role?: string;
  status?: string;
  x?: number;
  y?: number;
}

interface GraphEdge {
  source: string | GraphNode;
  target: string | GraphNode;
  label?: string;
}

export const CommandFlyout: React.FC = () => {
  const lifecycle = useTelemetryStore((s) => s.lifecycle);
  const consciousness = useTelemetryStore((s) => s.consciousness);
  const services = useTelemetryStore((s) => s.services);
  const doctor = useTelemetryStore((s) => s.doctor);
  const requestRefresh = useTelemetryStore((s) => s.requestRefresh);

  const [subTab, setSubTab] = useState<'gearbox' | 'services' | 'architecture'>('gearbox');
  const [actionMsg, setActionMsg] = useState('');
  const [busy, setBusy] = useState(false);
  const [history, setHistory] = useState<Array<{ from_state: string; to_state: string; trigger: string; elapsed_s?: number; at: string; error?: string }>>([]);
  const [blueprints, setBlueprints] = useState<BlueprintSummary[]>([]);
  const [selectedBp, setSelectedBp] = useState<string | null>(null);
  const [bpHtml, setBpHtml] = useState('');
  const [graphService, setGraphService] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const maintenanceActive = Boolean(doctor?.maintenance_mode);

  const loadHistory = async () => {
    try {
      const data = await api.getLifecycleHistory();
      const arr = Array.isArray(data) ? data : Array.isArray(data?.history) ? data.history : [];
      setHistory((arr as typeof history).slice(-8).reverse());
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    void loadHistory();
    void api.getBlueprints().then(setBlueprints).catch(() => {});
  }, []);

  const runAction = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(true);
    setActionMsg(`${label}…`);
    try {
      const res = (await fn()) as Record<string, unknown>;
      setActionMsg(res?.error ? `${label}: ${res.error}` : `${label}: done`);
      requestRefresh();
      void loadHistory();
    } catch (e) {
      setActionMsg(`${label} failed: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  const selectBlueprint = async (id: string) => {
    setSelectedBp(id);
    try {
      const md = await api.getBlueprintMarkdown(id);
      setBpHtml(DOMPurify.sanitize(marked.parse(md, { async: false }) as string));
    } catch (e) {
      setBpHtml(`<p>Could not load blueprint: ${(e as Error).message}</p>`);
    }
  };

  // Render D3 Service / Component Graph when Architecture tab is open
  useEffect(() => {
    if (subTab !== 'architecture') return;
    const svgEl = svgRef.current;
    if (!svgEl) return;

    let cancelled = false;
    void (async () => {
      try {
        let nodes: GraphNode[];
        let edges: GraphEdge[];
        if (graphService) {
          const data = await api.getBlueprintComponents(graphService);
          nodes = (data.components || []).map((c) => ({ id: c.id, label: c.label || c.name }));
          const ids = new Set(nodes.map((n) => n.id));
          edges = (data.edges || [])
            .map((e) => ({
              source: String(e.from_component ?? e.from ?? e.source ?? ''),
              target: String(e.to_component ?? e.to ?? e.target ?? ''),
            }))
            .filter((e) => ids.has(e.source) && ids.has(e.target));
        } else {
          const data = await api.getBlueprintGraph();
          nodes = (data.nodes || []).map((n) => ({ id: n.id, role: n.role, status: n.service_status }));
          const ids = new Set(nodes.map((n) => n.id));
          // 281 interface edges collapse to one link per service pair
          const seen = new Map<string, GraphEdge>();
          for (const e of data.edges || []) {
            if (!ids.has(e.from_service) || !ids.has(e.to_service) || e.from_service === e.to_service) continue;
            const key = `${e.from_service}→${e.to_service}`;
            if (!seen.has(key)) seen.set(key, { source: e.from_service, target: e.to_service, label: e.transport_type });
          }
          edges = [...seen.values()];
        }
        if (cancelled || !svgEl) return;

        const svg = d3.select(svgEl);
        svg.selectAll('*').remove();
        const width = svgEl.clientWidth || 600;
        const height = svgEl.clientHeight || 280;
        svg.attr('viewBox', `0 0 ${width} ${height}`);

        const g = svg.append('g');
        if (nodes.length === 0) {
          svg
            .append('text')
            .attr('x', width / 2)
            .attr('y', height / 2)
            .attr('text-anchor', 'middle')
            .attr('fill', '#94a3b8')
            .attr('font-size', '11px')
            .text(graphService ? `No component map recorded for ${graphService} yet` : 'No blueprint graph available');
          return;
        }
        svg.call(
          d3.zoom<SVGSVGElement, unknown>().scaleExtent([0.4, 4]).on('zoom', (ev) => g.attr('transform', ev.transform)),
        );

        const sim = d3
          .forceSimulation(nodes as d3.SimulationNodeDatum[])
          .force(
            'link',
            d3
              .forceLink(edges as d3.SimulationLinkDatum<d3.SimulationNodeDatum>[])
              .id((d) => (d as GraphNode).id)
              .distance(78),
          )
          .force('charge', d3.forceManyBody().strength(-260))
          .force('center', d3.forceCenter(width / 2, height / 2))
          // 16 services with ~70 links: pull toward the middle so the graph fills the box
          // instead of spilling past its top edge
          .force('x', d3.forceX(width / 2).strength(0.06))
          .force('y', d3.forceY(height / 2).strength(0.1))
          .force('collide', d3.forceCollide(26));

        const link = g
          .append('g')
          .selectAll('line')
          .data(edges)
          .enter()
          .append('line')
          .attr('stroke', 'rgba(148,178,255,0.35)')
          .attr('stroke-width', 1.2);

        const node = g
          .append('g')
          .selectAll('g')
          .data(nodes)
          .enter()
          .append('g')
          .style('cursor', 'pointer')
          .on('click', (_ev, d) => {
            if (!graphService) {
              setGraphService(d.id);
              void selectBlueprint(d.id);
            }
          });

        node
          .append('circle')
          .attr('r', 12)
          .attr('fill', (d) => (d.id.includes('core') ? '#38bdf8' : d.id.includes('prime') ? '#c084fc' : '#34d399'))
          .attr('fill-opacity', 0.25)
          .attr('stroke', (d) => (d.id.includes('core') ? '#38bdf8' : d.id.includes('prime') ? '#c084fc' : '#34d399'))
          .attr('stroke-width', 1.5);

        node
          .append('text')
          .attr('dy', 22)
          .attr('text-anchor', 'middle')
          .attr('fill', '#cbd5e1')
          .attr('font-size', '10px')
          .text((d) => d.label || d.id.replace('gaia-', ''));

        sim.on('tick', () => {
          for (const n of nodes) {
            n.x = Math.max(18, Math.min(width - 18, n.x ?? width / 2));
            n.y = Math.max(16, Math.min(height - 26, n.y ?? height / 2));
          }
          link
            .attr('x1', (d) => ((d.source as GraphNode).x ?? 0))
            .attr('y1', (d) => ((d.source as GraphNode).y ?? 0))
            .attr('x2', (d) => ((d.target as GraphNode).x ?? 0))
            .attr('y2', (d) => ((d.target as GraphNode).y ?? 0));
          node.attr('transform', (d) => `translate(${d.x ?? 0},${d.y ?? 0})`);
        });

        return () => sim.stop();
      } catch {
        // ignore graph error
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [subTab, graphService]);

  const vramTotal = lifecycle?.vram_total_mb || 16384;
  const vramUsed = lifecycle?.vram_actual_used_mb ?? lifecycle?.vram_used_mb ?? 0;
  const vramFree = lifecycle?.vram_actual_free_mb ?? lifecycle?.vram_free_mb ?? Math.max(0, vramTotal - vramUsed);
  const vramExternal = lifecycle?.vram_external_mb ?? 0;
  const vramPct = Math.min(100, Math.round((vramUsed / vramTotal) * 100));

  return (
    <div className="h-full flex flex-col">
      {/* Sub-navigation */}
      <div className="flex items-center gap-1.5 px-4 py-2.5 border-b" style={{ borderColor: 'var(--border-subtle)' }}>
        {([
          { id: 'gearbox', label: 'Gearbox & GPU' },
          { id: 'services', label: 'Services & Matrix' },
          { id: 'architecture', label: 'Blueprint Graph' },
        ] as const).map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setSubTab(t.id)}
            className="px-3 py-1 rounded-lg text-xs font-medium cursor-pointer"
            style={{
              background: subTab === t.id ? 'var(--accent-core)' : 'var(--bg-input)',
              color: subTab === t.id ? '#060811' : 'var(--text-secondary)',
            }}
          >
            {t.label}
          </button>
        ))}
        <button
          type="button"
          onClick={() => {
            requestRefresh();
            void loadHistory();
          }}
          className="ml-auto p-1.5 rounded-lg hover:bg-white/10 cursor-pointer"
          style={{ color: 'var(--text-muted)' }}
          title="Refresh telemetry"
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {subTab === 'gearbox' && (
          <>
            {/* State & VRAM Card */}
            <div className="glass-panel p-3.5 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Cpu className="w-4 h-4" style={{ color: 'var(--accent-core)' }} />
                  <span className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-secondary)' }}>
                    Lifecycle Gearbox
                  </span>
                </div>
                <span
                  className="px-2.5 py-0.5 rounded-full text-xs font-semibold uppercase"
                  style={{ background: 'rgba(56,189,248,0.18)', color: 'var(--accent-core)' }}
                >
                  {(lifecycle?.state || 'unknown').replace('_', ' ')}
                </span>
              </div>

              {/* VRAM Bar */}
              <div>
                <div className="flex justify-between text-[11px] mb-1" style={{ color: 'var(--text-secondary)' }}>
                  <span>GPU VRAM</span>
                  <span className="font-mono">
                    {vramUsed} / {vramTotal} MB ({vramPct}%) · {vramFree} MB free
                  </span>
                </div>
                <div className="h-3 rounded-full overflow-hidden" style={{ background: 'var(--bg-input)' }}>
                  <div
                    className="h-full transition-all duration-500 rounded-full"
                    style={{
                      width: `${vramPct}%`,
                      background:
                        vramPct > 85
                          ? 'var(--accent-danger)'
                          : vramPct > 65
                            ? 'var(--accent-warn)'
                            : 'linear-gradient(90deg, var(--accent-core), var(--accent-prime))',
                    }}
                  />
                </div>
                {vramExternal > 500 && (
                  <div className="flex items-center gap-1.5 text-[11px] mt-1.5" style={{ color: 'var(--accent-warn)' }}>
                    <ShieldAlert className="w-3.5 h-3.5" />
                    <span>{vramExternal} MB held by external VRAM tenant (use Release GPU to free full card).</span>
                  </div>
                )}
              </div>

              {/* Gear Buttons */}
              <div className="flex flex-wrap gap-1.5">
                {[
                  { label: 'Park (P)', target: 'park' },
                  { label: 'Gear 1 · Core', target: 'awake' },
                  { label: 'Gear 2 · Prime', target: 'focusing' },
                  { label: 'Sleep (S)', target: 'sleep' },
                  { label: 'Deep Sleep (0)', target: 'deep-sleep' },
                ].map((btn) => (
                  <button
                    key={btn.target}
                    type="button"
                    disabled={busy}
                    onClick={() => void runAction(btn.label, () => api.shiftConsciousness(btn.target))}
                    className="px-2.5 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-45"
                    style={{ background: 'var(--bg-input)', border: '1px solid var(--border-strong)', color: 'var(--text-primary)' }}
                  >
                    {btn.label}
                  </button>
                ))}
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void runAction('Reconcile', () => api.reconcileLifecycle())}
                  className="px-2.5 py-1.5 rounded-lg text-xs cursor-pointer disabled:opacity-45"
                  style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}
                >
                  Reconcile
                </button>
                {lifecycle?.vram_tenant?.hold ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void runAction('Restore Tenant', () => api.restoreTenant())}
                    className="px-2.5 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                    style={{ border: '1px solid var(--accent-ok)', color: 'var(--accent-ok)' }}
                  >
                    Restore Tenant
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void runAction('Release GPU', () => api.releaseGpu())}
                    className="px-2.5 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                    style={{ border: '1px solid var(--accent-danger)', color: 'var(--accent-danger)' }}
                  >
                    Release GPU
                  </button>
                )}
              </div>

              {actionMsg && (
                <div className="text-[11px] font-mono px-2.5 py-1.5 rounded-lg" style={{ background: 'var(--bg-input)', color: 'var(--accent-core)' }}>
                  {actionMsg}
                </div>
              )}
            </div>

            {/* Tier Cards */}
            {lifecycle?.tiers && (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                {Object.entries(lifecycle.tiers).map(([tierName, info]) => (
                  <div key={tierName} className="glass-panel p-3 space-y-1.5 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold capitalize">{tierName}</span>
                      <span
                        className="w-2 h-2 rounded-full"
                        style={{ background: info.healthy ? 'var(--accent-ok)' : 'var(--accent-danger)' }}
                      />
                    </div>
                    <div className="text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                      device: <strong className="font-mono">{info.device}</strong>
                    </div>
                    {info.vram_mb > 0 && (
                      <div className="text-[11px] font-mono" style={{ color: 'var(--accent-core)' }}>
                        {info.vram_mb} MB
                      </div>
                    )}
                    {info.model_loaded && (
                      <button
                        type="button"
                        onClick={() => void runAction(`Stop ${tierName}`, () => api.cancelInference(tierName))}
                        className="mt-1 px-2 py-0.5 rounded text-[10px] cursor-pointer"
                        style={{ border: '1px solid var(--accent-warn)', color: 'var(--accent-warn)' }}
                      >
                        Stop Inference
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* GPU Tenants */}
            {lifecycle?.vram_tenants && lifecycle.vram_tenants.length > 0 && (
              <div className="glass-panel p-3 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold uppercase" style={{ color: 'var(--text-secondary)' }}>
                    GPU Tenants
                  </span>
                  <span
                    className="text-[10px] px-2 py-0.5 rounded-full"
                    style={{
                      background: lifecycle.gpu_single_holder_ok !== false ? 'rgba(52,211,153,0.16)' : 'rgba(244,63,94,0.2)',
                      color: lifecycle.gpu_single_holder_ok !== false ? 'var(--accent-ok)' : 'var(--accent-danger)',
                    }}
                  >
                    {lifecycle.gpu_single_holder_ok !== false
                      ? lifecycle.gpu_holders?.length
                        ? `holder: ${lifecycle.gpu_holders[0]}`
                        : 'GPU free'
                      : `INVARIANT: ${lifecycle.gpu_holders?.join(' + ')}`}
                  </span>
                </div>
                <div className="flex flex-wrap gap-2">
                  {lifecycle.vram_tenants.map((t) => (
                    <div
                      key={t.container}
                      className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-[11px]"
                      style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}
                    >
                      <span className="font-mono">{t.container.replace('gaia-', '')}</span>
                      <span className="opacity-70">{t.running ? (t.holds_gpu ? 'GPU' : 'up') : 'off'}</span>
                      {t.running ? (
                        <button
                          type="button"
                          onClick={() => void runAction(`Stop ${t.container}`, () => api.stopTenant(t.container))}
                          className="px-1.5 py-0.5 rounded text-[10px] cursor-pointer"
                          style={{ border: '1px solid var(--accent-warn)', color: 'var(--accent-warn)' }}
                        >
                          Stop
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => void runAction(`Engage ${t.container}`, () => api.startTenant(t.container))}
                          className="px-1.5 py-0.5 rounded text-[10px] cursor-pointer"
                          style={{ border: '1px solid var(--accent-core)', color: 'var(--accent-core)' }}
                        >
                          Engage
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Recent Transitions */}
            {history.length > 0 && (
              <div className="glass-panel p-3 space-y-1.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
                  Recent Gear Transitions
                </div>
                {history.map((h, i) => (
                  <div
                    key={h.at || i}
                    className="flex items-center justify-between text-[11px] py-1 border-b last:border-b-0"
                    style={{ borderColor: 'var(--border-subtle)' }}
                  >
                    <span className="font-mono">
                      {h.from_state} → {h.to_state}
                    </span>
                    <span style={{ color: 'var(--text-muted)' }}>
                      {h.trigger} {h.elapsed_s != null ? `(${h.elapsed_s}s)` : ''}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </>
        )}

        {subTab === 'services' && (
          <>
            {/* Consciousness Matrix */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {Object.values(consciousness).map((tier) => (
                <div key={tier.tier} className="glass-panel p-3 space-y-1 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold capitalize">{tier.tier}</span>
                    <span
                      className="px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase"
                      style={{
                        background:
                          tier.actual === 'conscious'
                            ? 'rgba(52,211,153,0.2)'
                            : tier.actual === 'subconscious'
                              ? 'rgba(245,158,11,0.2)'
                              : 'var(--bg-input)',
                        color:
                          tier.actual === 'conscious'
                            ? 'var(--accent-ok)'
                            : tier.actual === 'subconscious'
                              ? 'var(--accent-warn)'
                              : 'var(--text-muted)',
                      }}
                    >
                      {tier.actual}
                    </span>
                  </div>
                  <div className="flex justify-between text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    <span>target: {tier.target}</span>
                    <span style={{ color: tier.ok ? 'var(--accent-ok)' : 'var(--accent-danger)' }}>
                      {tier.ok ? 'OK' : tier.error || 'MISMATCH'}
                    </span>
                  </div>
                </div>
              ))}
            </div>

            {/* Maintenance toggle + Service cards */}
            <div className="flex items-center justify-between glass-panel p-3 text-xs">
              <div>
                <div className="font-semibold">Maintenance Mode</div>
                <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  Suppresses automatic doctor restarts during deployments
                </div>
              </div>
              <button
                type="button"
                onClick={() => void runAction('Maintenance', () => api.toggleMaintenance(!maintenanceActive))}
                className="px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                style={{
                  background: maintenanceActive ? 'var(--accent-warn)' : 'var(--bg-input)',
                  color: maintenanceActive ? '#060811' : 'var(--text-primary)',
                  border: '1px solid var(--border-strong)',
                }}
              >
                {maintenanceActive ? 'ACTIVE — Exit' : 'Enter Maintenance'}
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              {services.map((svc) => {
                const ok = svc.status === 'healthy' || svc.status === 'online' || svc.status === 'ok';
                return (
                  <div key={svc.id} className="glass-panel p-2.5 text-xs space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-medium truncate">{svc.id.replace('gaia-', '')}</span>
                      {svc.candidate && (
                        <span className="text-[9px] px-1 rounded" style={{ background: 'rgba(245,158,11,0.2)', color: 'var(--accent-warn)' }}>
                          CAND
                        </span>
                      )}
                    </div>
                    <div className="flex items-center justify-between text-[11px]">
                      <span style={{ color: ok ? 'var(--accent-ok)' : 'var(--accent-danger)' }}>{svc.status}</span>
                      {svc.latency_ms != null && (
                        <span className="font-mono text-[10px]" style={{ color: 'var(--text-muted)' }}>
                          {svc.latency_ms}ms
                        </span>
                      )}
                    </div>
                    {svc.discord?.user && (
                      <div className="text-[10px] truncate" style={{ color: 'var(--text-muted)' }}>
                        {svc.discord.user} · {svc.discord.guilds} guild(s)
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </>
        )}

        {subTab === 'architecture' && (
          <div className="space-y-3">
            <div className="glass-panel overflow-hidden">
              <div className="flex items-center justify-between px-3 py-2 border-b text-xs" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="flex items-center gap-1.5">
                  <GitBranch className="w-3.5 h-3.5" style={{ color: 'var(--accent-core)' }} />
                  <span className="font-semibold">
                    {graphService ? `Components: ${graphService}` : 'GAIA SOA Service Topology'}
                  </span>
                </div>
                {graphService && (
                  <button
                    type="button"
                    onClick={() => setGraphService(null)}
                    className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded cursor-pointer"
                    style={{ background: 'var(--bg-input)', color: 'var(--accent-core)' }}
                  >
                    <ArrowLeft className="w-3 h-3" /> All Services
                  </button>
                )}
              </div>
              <svg ref={svgRef} className="w-full h-[270px] block" />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div className="glass-panel p-2 space-y-1 max-h-[300px] overflow-y-auto">
                {blueprints.map((bp) => (
                  <button
                    key={bp.id}
                    type="button"
                    onClick={() => void selectBlueprint(bp.id)}
                    className="w-full text-left px-2.5 py-2 rounded-lg text-xs cursor-pointer transition-colors"
                    style={{
                      background: selectedBp === bp.id ? 'var(--bg-hover)' : 'transparent',
                      border: `1px solid ${selectedBp === bp.id ? 'var(--border-strong)' : 'transparent'}`,
                    }}
                  >
                    <div className="font-semibold">{bp.id}</div>
                    <div className="text-[10px] truncate" style={{ color: 'var(--text-muted)' }}>{bp.role}</div>
                  </button>
                ))}
              </div>
              <div className="md:col-span-2 glass-panel p-3.5 max-h-[300px] overflow-y-auto">
                {bpHtml ? (
                  <div className="gaia-prose" dangerouslySetInnerHTML={{ __html: bpHtml }} />
                ) : (
                  <div className="text-xs text-center py-10" style={{ color: 'var(--text-muted)' }}>
                    Click a service node in the graph or list to read its architecture blueprint.
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
