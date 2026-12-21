import React, { useEffect, useRef, useState } from 'react';
import { Terminal } from '@xterm/xterm';
import { FitAddon } from '@xterm/addon-fit';
import { WebLinksAddon } from '@xterm/addon-web-links';
import '@xterm/xterm/css/xterm.css';
import {
  Columns2,
  ExternalLink,
  Plus,
  RefreshCw,
  ScrollText,
  Search,
  Terminal as TerminalIcon,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '@/lib/api';
import { ThoughtStream } from '@/components/thoughts/ThoughtStream';

const LOG_SERVICES = ['core', 'web', 'mcp', 'study', 'discord', 'orchestrator', 'audio'] as const;
type LogTab = (typeof LOG_SERVICES)[number] | 'generation' | 'changelog';

interface LogLine {
  text: string;
  level: string;
}

const LEVEL_COLORS: Record<string, string> = {
  error: '#f43f5e',
  critical: '#fb7185',
  warning: '#f59e0b',
  warn: '#f59e0b',
  info: '#94a3b8',
  debug: '#64748b',
};

const ServiceLogPane: React.FC<{ initialService?: LogTab }> = ({ initialService = 'core' }) => {
  const [tab, setTab] = useState<LogTab>(initialService);
  const [mode, setMode] = useState<'live' | 'filtered' | 'search'>('live');
  const [levels, setLevels] = useState({ error: true, warning: true, info: false, debug: false });
  const [lines, setLines] = useState<LogLine[]>([]);
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [scrollLocked, setScrollLocked] = useState(true);
  const [query, setQuery] = useState('');
  const [useRegex, setUseRegex] = useState(false);

  // Changelog state
  const [changelogEntries, setChangelogEntries] = useState<Array<Record<string, string>>>([]);
  const [clService, setClService] = useState('');
  const [clType, setClType] = useState('');

  const outRef = useRef<HTMLDivElement | null>(null);
  const esRef = useRef<EventSource | null>(null);

  const fetchFiltered = async (svc: string, lvls = levels) => {
    const active = Object.entries(lvls)
      .filter(([, v]) => v)
      .map(([k]) => k);
    if (!active.length) {
      setLines([]);
      return;
    }
    setLoading(true);
    try {
      const data = await api.getFilteredLogs(svc, active, 1000);
      setLines(data.lines || []);
    } catch (e) {
      setLines([{ text: `Failed to load logs: ${(e as Error).message}`, level: 'error' }]);
    } finally {
      setLoading(false);
    }
  };

  const runSearch = async () => {
    if (!query.trim() || tab === 'generation' || tab === 'changelog') return;
    setMode('search');
    setLoading(true);
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
      setConnected(false);
    }
    try {
      const data = await api.searchLogs(tab, query.trim(), { regex: useRegex, limit: 500 });
      setLines((data.results || []).map((r) => ({ text: `[L${r.line}] ${r.text}`, level: r.level || 'info' })));
    } catch (e) {
      setLines([{ text: `Search failed: ${(e as Error).message}`, level: 'error' }]);
    } finally {
      setLoading(false);
    }
  };

  const loadChangelog = async (svc = clService, t = clType) => {
    try {
      const data = await api.getChangelog(svc, t);
      const arr = Array.isArray(data)
        ? data
        : Array.isArray((data as Record<string, unknown>)?.entries)
          ? ((data as Record<string, unknown>).entries as Array<Record<string, string>>)
          : [];
      setChangelogEntries(arr);
    } catch {
      setChangelogEntries([]);
    }
  };

  useEffect(() => {
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
      setConnected(false);
    }

    if (tab === 'generation') return;
    if (tab === 'changelog') {
      void loadChangelog();
      return;
    }

    if (mode === 'filtered') {
      void fetchFiltered(tab);
      return;
    }

    if (mode === 'search') return;

    setLines([]);
    const es = new EventSource(`/api/logs/stream?service=${encodeURIComponent(tab)}&backlog=250`);
    esRef.current = es;
    es.onopen = () => setConnected(true);
    es.onmessage = (ev) => {
      try {
        const rec = JSON.parse(ev.data) as { text?: string; level?: string };
        setLines((prev) => {
          const next = [...prev, { text: rec.text || '', level: (rec.level || 'info').toLowerCase() }];
          return next.length > 1200 ? next.slice(-1200) : next;
        });
      } catch {
        // ignore
      }
    };
    es.onerror = () => setConnected(false);

    return () => {
      es.close();
      esRef.current = null;
      setConnected(false);
    };
  }, [tab, mode]);

  useEffect(() => {
    if (scrollLocked && outRef.current) {
      outRef.current.scrollTop = outRef.current.scrollHeight;
    }
  }, [lines, scrollLocked]);

  return (
    <div className="flex flex-col flex-1 min-w-0 min-h-0 border-r last:border-r-0" style={{ borderColor: 'var(--border-subtle)' }}>
      {/* Service tabs */}
      <div className="flex items-center gap-1 px-2.5 py-1.5 border-b overflow-x-auto" style={{ borderColor: 'var(--border-subtle)' }}>
        {(['generation', ...LOG_SERVICES, 'changelog'] as LogTab[]).map((t) => (
          <button
            key={t}
            type="button"
            onClick={() => setTab(t)}
            className="px-2 py-0.5 rounded-md text-[11px] capitalize whitespace-nowrap cursor-pointer"
            style={{
              background: tab === t ? 'var(--accent-core)' : 'transparent',
              color: tab === t ? '#060811' : 'var(--text-secondary)',
              fontWeight: tab === t ? 600 : 400,
            }}
          >
            {t}
          </button>
        ))}
        <div className="flex-1" />
        <a
          href="http://localhost:5601"
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px]"
          style={{ color: 'var(--text-muted)' }}
          title="Open Kibana (ELK)"
        >
          Kibana <ExternalLink className="w-2.5 h-2.5" />
        </a>
      </div>

      {tab === 'generation' ? (
        <ThoughtStream />
      ) : tab === 'changelog' ? (
        <div className="flex-1 flex flex-col min-h-0 p-3 space-y-2">
          <div className="flex items-center gap-2 text-xs">
            <select
              value={clService}
              onChange={(e) => {
                setClService(e.target.value);
                void loadChangelog(e.target.value, clType);
              }}
              className="px-2 py-1 rounded text-xs"
              style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
            >
              <option value="">All Services</option>
              {['gaia-core', 'gaia-web', 'gaia-common', 'gaia-study', 'gaia-mcp', 'gaia-audio', 'multi'].map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
            <select
              value={clType}
              onChange={(e) => {
                setClType(e.target.value);
                void loadChangelog(clService, e.target.value);
              }}
              className="px-2 py-1 rounded text-xs"
              style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
            >
              <option value="">All Types</option>
              {['feat', 'fix', 'refactor', 'promote', 'docs', 'config', 'manual'].map((t) => (
                <option key={t} value={t}>{t}</option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => void loadChangelog()}
              className="p-1.5 rounded hover:bg-white/10 cursor-pointer"
              style={{ color: 'var(--text-secondary)' }}
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto space-y-1.5">
            {changelogEntries.length === 0 ? (
              <div className="text-xs text-center py-8" style={{ color: 'var(--text-muted)' }}>No changelog entries found.</div>
            ) : (
              changelogEntries.map((e, i) => (
                <div
                  key={e.id || i}
                  className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-xs"
                  style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}
                >
                  <span className="px-1.5 py-0.5 rounded text-[10px] font-mono" style={{ background: 'var(--bg-hover)', color: 'var(--accent-core)' }}>
                    {e.type || 'log'}
                  </span>
                  <span className="font-semibold text-[11px]" style={{ color: 'var(--accent-prime)' }}>{e.service}</span>
                  <span className="flex-1 truncate">{e.summary}</span>
                  <span className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                    {(e.timestamp || '').slice(0, 16).replace('T', ' ')}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>
      ) : (
        <>
          {/* Controls bar */}
          <div className="flex flex-wrap items-center gap-1.5 px-2.5 py-1.5 border-b text-[11px]" style={{ borderColor: 'var(--border-subtle)' }}>
            <span
              className="w-2 h-2 rounded-full"
              style={{ background: mode === 'live' ? (connected ? 'var(--accent-ok)' : 'var(--accent-warn)') : 'var(--accent-core)' }}
            />
            {(['live', 'filtered'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                className="px-2 py-0.5 rounded text-[10px] capitalize cursor-pointer"
                style={{
                  background: mode === m ? 'var(--bg-hover)' : 'transparent',
                  border: `1px solid ${mode === m ? 'var(--border-strong)' : 'var(--border-subtle)'}`,
                  color: mode === m ? 'var(--text-primary)' : 'var(--text-muted)',
                }}
              >
                {m}
              </button>
            ))}

            {(['error', 'warning', 'info', 'debug'] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                onClick={() => {
                  const next = { ...levels, [lvl]: !levels[lvl] };
                  setLevels(next);
                  if (mode === 'filtered') void fetchFiltered(tab, next);
                }}
                className="px-1.5 py-0.5 rounded text-[9px] font-semibold uppercase cursor-pointer"
                style={{
                  opacity: levels[lvl] ? 1 : 0.35,
                  color: LEVEL_COLORS[lvl],
                  border: `1px solid ${LEVEL_COLORS[lvl]}`,
                }}
              >
                {lvl}
              </button>
            ))}

            <form
              className="flex items-center gap-1 ml-1"
              onSubmit={(e) => {
                e.preventDefault();
                void runSearch();
              }}
            >
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search history…"
                className="px-2 py-0.5 rounded text-[11px] w-36 outline-none"
                style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
              />
              <label className="flex items-center gap-0.5 text-[10px] cursor-pointer" style={{ color: 'var(--text-muted)' }}>
                <input type="checkbox" checked={useRegex} onChange={(e) => setUseRegex(e.target.checked)} />
                re
              </label>
              <button type="submit" className="p-1 rounded hover:bg-white/10 cursor-pointer" style={{ color: 'var(--accent-core)' }}>
                <Search className="w-3 h-3" />
              </button>
            </form>

            <div className="flex-1" />
            <label className="flex items-center gap-1 text-[10px] cursor-pointer" style={{ color: 'var(--text-muted)' }}>
              <input type="checkbox" checked={scrollLocked} onChange={(e) => setScrollLocked(e.target.checked)} />
              Tail
            </label>
            <button
              type="button"
              onClick={() => setLines([])}
              className="p-1 rounded hover:bg-white/10 cursor-pointer"
              style={{ color: 'var(--text-muted)' }}
              title="Clear log output"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          </div>

          {/* Log lines */}
          <div
            ref={outRef}
            onScroll={() => {
              const el = outRef.current;
              if (el) setScrollLocked(el.scrollHeight - el.scrollTop - el.clientHeight < 40);
            }}
            className="flex-1 min-h-0 overflow-y-auto px-3 py-2 font-mono text-[11px] leading-relaxed"
          >
            {loading ? (
              <div className="text-center py-6 font-sans text-xs" style={{ color: 'var(--text-muted)' }}>Loading logs…</div>
            ) : lines.length === 0 ? (
              <div className="text-center py-6 font-sans text-xs" style={{ color: 'var(--text-muted)' }}>Waiting for log events…</div>
            ) : (
              lines.map((l, idx) => (
                <div
                  key={idx}
                  className="whitespace-pre-wrap break-all py-[1px]"
                  style={{ color: LEVEL_COLORS[l.level] || 'var(--text-primary)' }}
                >
                  {l.text}
                </div>
              ))
            )}
          </div>
        </>
      )}
    </div>
  );
};

interface TermSession {
  id: string;
  container: string;
}

const ContainerTerminalTab: React.FC<{ container: string; active: boolean }> = ({ container, active }) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const fitRef = useRef<FitAddon | null>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;

    const term = new Terminal({
      cursorBlink: true,
      fontSize: 13,
      fontFamily: '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace',
      theme: {
        background: '#060911',
        foreground: '#e2e8f0',
        cursor: '#38bdf8',
      },
    });
    const fit = new FitAddon();
    fitRef.current = fit;
    term.loadAddon(fit);
    term.loadAddon(new WebLinksAddon());
    term.open(el);
    fit.fit();

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${window.location.host}/api/terminal/ws?container=${encodeURIComponent(container)}`);
    ws.binaryType = 'arraybuffer';

    ws.onopen = () => {
      term.writeln(`\x1b[36mConnected to ${container}\x1b[0m\r\n`);
    };

    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        term.write(new Uint8Array(ev.data));
      } else {
        try {
          const obj = JSON.parse(String(ev.data)) as { error?: string };
          if (obj.error) {
            term.writeln(`\x1b[31mError: ${obj.error}\x1b[0m`);
            return;
          }
        } catch {
          // plain text
        }
        term.write(String(ev.data));
      }
    };

    ws.onclose = () => {
      term.writeln('\r\n\x1b[33mDisconnected.\x1b[0m');
    };

    const dataDisposable = term.onData((data) => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(new TextEncoder().encode(data));
      }
    });

    const ro = new ResizeObserver(() => {
      try {
        fit.fit();
      } catch {
        // ignore when hidden
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      dataDisposable.dispose();
      ws.close();
      term.dispose();
    };
  }, [container]);

  useEffect(() => {
    if (active) {
      setTimeout(() => {
        try {
          fitRef.current?.fit();
        } catch {
          // ignore
        }
      }, 40);
    }
  }, [active]);

  return <div ref={hostRef} className="w-full h-full" style={{ display: active ? 'block' : 'none' }} />;
};

export const DiagnosticsWindow: React.FC = () => {
  const [viewMode, setViewMode] = useState<'split' | 'logs' | 'terminal'>('split');
  const [splitLogs, setSplitLogs] = useState(false);
  const [containers, setContainers] = useState<Array<{ name: string; status: string }>>([]);
  const [selectedContainer, setSelectedContainer] = useState('');
  const [sessions, setSessions] = useState<TermSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const loadContainers = async () => {
    try {
      const list = await api.getTerminalContainers();
      setContainers(list);
      const firstRunning = list.find((c) => c.status === 'running');
      if (firstRunning && !selectedContainer) setSelectedContainer(firstRunning.name);
    } catch {
      setContainers([]);
    }
  };

  useEffect(() => {
    void loadContainers();
  }, []);

  const openShell = (containerName = selectedContainer) => {
    if (!containerName) return;
    const id = `term_${Date.now()}_${Math.random().toString(16).slice(2, 6)}`;
    setSessions((prev) => [...prev, { id, container: containerName }]);
    setActiveSessionId(id);
  };

  const closeShell = (id: string) => {
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (activeSessionId === id) {
        setActiveSessionId(next[0]?.id || null);
      }
      return next;
    });
  };

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden" style={{ background: 'var(--bg-canvas)' }}>
      {/* Top Diagnostics Header */}
      <header
        className="h-11 px-4 flex items-center gap-3 border-b shrink-0"
        style={{ background: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
      >
        <span className="font-bold text-sm tracking-wide" style={{ color: 'var(--accent-core)' }}>
          GAIA
        </span>
        <span className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
          Diagnostics &amp; Container Console
        </span>

        <div className="flex items-center gap-1 ml-4 p-0.5 rounded-lg" style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}>
          {([
            { id: 'split', label: 'Split View' },
            { id: 'logs', label: 'Logs Only' },
            { id: 'terminal', label: 'Terminal Only' },
          ] as const).map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setViewMode(m.id)}
              className="px-2.5 py-1 rounded-md text-[11px] cursor-pointer"
              style={{
                background: viewMode === m.id ? 'var(--bg-hover)' : 'transparent',
                color: viewMode === m.id ? 'var(--text-primary)' : 'var(--text-muted)',
              }}
            >
              {m.label}
            </button>
          ))}
        </div>

        {viewMode !== 'terminal' && (
          <button
            type="button"
            onClick={() => setSplitLogs((v) => !v)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] cursor-pointer"
            style={{
              background: splitLogs ? 'rgba(56,189,248,0.18)' : 'var(--bg-input)',
              border: '1px solid var(--border-subtle)',
              color: splitLogs ? 'var(--accent-core)' : 'var(--text-secondary)',
            }}
            title="Watch two service logs side-by-side"
          >
            <Columns2 className="w-3.5 h-3.5" />
            Dual Log Split
          </button>
        )}
      </header>

      {/* Main Split Workspace */}
      <div className="flex-1 min-h-0 flex flex-col">
        {viewMode !== 'terminal' && (
          <section
            className={`flex min-h-0 ${viewMode === 'split' ? 'h-[54%] border-b' : 'flex-1'}`}
            style={{ borderColor: 'var(--border-strong)' }}
          >
            <ServiceLogPane initialService="core" />
            {splitLogs && <ServiceLogPane initialService="mcp" />}
          </section>
        )}

        {viewMode !== 'logs' && (
          <section className={`flex flex-col min-h-0 ${viewMode === 'split' ? 'h-[46%]' : 'flex-1'}`}>
            {/* Terminal Toolbar */}
            <div
              className="flex items-center gap-2 px-3 py-1.5 border-b text-xs shrink-0"
              style={{ background: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
            >
              <TerminalIcon className="w-3.5 h-3.5" style={{ color: 'var(--accent-ok)' }} />
              <select
                value={selectedContainer}
                onChange={(e) => setSelectedContainer(e.target.value)}
                className="px-2 py-1 rounded text-xs"
                style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
              >
                <option value="">Select container…</option>
                {containers.map((c) => (
                  <option key={c.name} value={c.name} disabled={c.status !== 'running'}>
                    {c.name} ({c.status})
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={!selectedContainer}
                onClick={() => openShell()}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer disabled:opacity-40"
                style={{ background: 'var(--accent-ok)', color: '#050811' }}
              >
                <Plus className="w-3 h-3" /> Open Shell
              </button>
              <button
                type="button"
                onClick={() => void loadContainers()}
                className="p-1 rounded hover:bg-white/10 cursor-pointer"
                style={{ color: 'var(--text-muted)' }}
                title="Refresh container list"
              >
                <RefreshCw className="w-3.5 h-3.5" />
              </button>

              {/* Open terminal tabs */}
              <div className="flex items-center gap-1 ml-2 overflow-x-auto">
                {sessions.map((s) => (
                  <div
                    key={s.id}
                    onClick={() => setActiveSessionId(s.id)}
                    className="flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] cursor-pointer"
                    style={{
                      background: activeSessionId === s.id ? 'var(--bg-hover)' : 'var(--bg-input)',
                      border: `1px solid ${activeSessionId === s.id ? 'var(--accent-ok)' : 'var(--border-subtle)'}`,
                    }}
                  >
                    <span>{s.container}</span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        closeShell(s.id);
                      }}
                      className="hover:text-rose-400 cursor-pointer"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
            </div>

            {/* xterm.js Canvas Container */}
            <div className="flex-1 min-h-0 bg-[#060911] p-1">
              {sessions.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center gap-2 text-xs" style={{ color: 'var(--text-muted)' }}>
                  <ScrollText className="w-6 h-6 opacity-40" />
                  <span>Select a running GAIA container above and click &ldquo;Open Shell&rdquo; to attach a live TTY.</span>
                </div>
              ) : (
                sessions.map((s) => (
                  <ContainerTerminalTab key={s.id} container={s.container} active={activeSessionId === s.id} />
                ))
              )}
            </div>
          </section>
        )}
      </div>
    </div>
  );
};
