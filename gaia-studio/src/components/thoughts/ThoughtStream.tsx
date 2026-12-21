import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Activity, Trash2 } from 'lucide-react';
import { useTelemetryStore } from '@/stores/telemetryStore';

function formatThinkSegments(raw: string): Array<{ text: string; isThink: boolean }> {
  const segments: Array<{ text: string; isThink: boolean }> = [];
  let cursor = 0;
  let inThink = false;

  while (cursor < raw.length) {
    const tag = inThink ? '</think>' : '<think>';
    const idx = raw.indexOf(tag, cursor);
    if (idx === -1) {
      segments.push({ text: raw.slice(cursor), isThink: inThink });
      break;
    }
    if (idx > cursor) {
      segments.push({ text: raw.slice(cursor, idx), isThink: inThink });
    }
    segments.push({ text: tag, isThink: true });
    cursor = idx + tag.length;
    inThink = !inThink;
  }

  return segments;
}

interface ThoughtStreamProps {
  compact?: boolean;
}

export const ThoughtStream: React.FC<ThoughtStreamProps> = ({ compact = false }) => {
  const entries = useTelemetryStore((s) => s.generationEntries);
  const connected = useTelemetryStore((s) => s.connected.generation);
  const inThink = useTelemetryStore((s) => s.inThink);
  const tokenVelocity = useTelemetryStore((s) => s.tokenVelocity);
  const clearGeneration = useTelemetryStore((s) => s.clearGeneration);

  const [roleFilter, setRoleFilter] = useState<'' | 'core' | 'prime'>('');
  const [scrollLocked, setScrollLocked] = useState(true);
  const outRef = useRef<HTMLDivElement | null>(null);

  const filtered = useMemo(() => {
    if (!roleFilter) return entries;
    const allowedGenIds = new Set<string>();
    for (const e of entries) {
      if (e.type === 'header' && (e.role || '').toLowerCase() === roleFilter) {
        allowedGenIds.add(e.genId);
      }
    }
    return entries.filter((e) => allowedGenIds.has(e.genId));
  }, [entries, roleFilter]);

  useEffect(() => {
    if (!scrollLocked || !outRef.current) return;
    outRef.current.scrollTop = outRef.current.scrollHeight;
  }, [filtered, scrollLocked]);

  const handleScroll = () => {
    const el = outRef.current;
    if (!el) return;
    setScrollLocked(el.scrollHeight - el.scrollTop - el.clientHeight < 36);
  };

  return (
    <div className="flex flex-col flex-1 min-h-0">
      {/* Toolbar */}
      <div
        className="flex items-center gap-1.5 px-3 py-1.5 text-[11px] border-t"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <Activity className="w-3.5 h-3.5 shrink-0" style={{ color: inThink ? 'var(--accent-prime)' : 'var(--accent-core)' }} />
        <span className="font-semibold uppercase tracking-wide text-[10px]" style={{ color: 'var(--text-secondary)' }}>
          Thoughts
        </span>
        <span
          className="w-1.5 h-1.5 rounded-full"
          style={{ background: connected ? 'var(--accent-ok)' : 'var(--text-muted)' }}
          title={connected ? 'Generation SSE live' : 'Connecting…'}
        />
        {tokenVelocity > 0.5 && (
          <span className="font-mono text-[10px] px-1.5 py-0.5 rounded" style={{ background: 'var(--bg-input)', color: 'var(--accent-core)' }}>
            {tokenVelocity.toFixed(1)} tok/s
          </span>
        )}
        {inThink && (
          <span className="text-[9px] px-1.5 py-0.5 rounded-full animate-pulse" style={{ background: 'rgba(192,132,252,0.2)', color: 'var(--accent-prime)' }}>
            &lt;think&gt;
          </span>
        )}
        <div className="flex-1" />
        {(['', 'core', 'prime'] as const).map((r) => (
          <button
            key={r || 'all'}
            type="button"
            onClick={() => setRoleFilter(r)}
            className="px-1.5 py-0.5 rounded text-[10px] capitalize cursor-pointer"
            style={{
              background: roleFilter === r ? 'var(--bg-hover)' : 'transparent',
              color: roleFilter === r ? 'var(--text-primary)' : 'var(--text-muted)',
              border: `1px solid ${roleFilter === r ? 'var(--border-strong)' : 'transparent'}`,
            }}
          >
            {r || 'All'}
          </button>
        ))}
        <button
          type="button"
          onClick={clearGeneration}
          className="p-1 rounded hover:bg-white/10 cursor-pointer"
          style={{ color: 'var(--text-muted)' }}
          title="Clear thought buffer"
        >
          <Trash2 className="w-3 h-3" />
        </button>
      </div>

      {/* Live stream output */}
      <div
        ref={outRef}
        onScroll={handleScroll}
        className={`flex-1 min-h-0 overflow-y-auto px-3 pb-3 font-mono ${compact ? 'text-[11px]' : 'text-xs'} space-y-1.5`}
      >
        {filtered.length === 0 ? (
          <div className="h-full flex items-center justify-center text-[11px] font-sans" style={{ color: 'var(--text-muted)' }}>
            Waiting for GAIA&apos;s next thoughts…
          </div>
        ) : (
          filtered.map((entry) => {
            if (entry.type === 'header') {
              const isPrime = (entry.role || '').toLowerCase() === 'prime';
              return (
                <div
                  key={entry.id}
                  className="flex items-center gap-1.5 pt-1.5 border-t text-[10px]"
                  style={{ borderColor: 'var(--border-subtle)' }}
                >
                  <span
                    className="px-1.5 py-0.5 rounded font-semibold uppercase text-[9px]"
                    style={{
                      background: isPrime ? 'rgba(192,132,252,0.18)' : 'rgba(56,189,248,0.18)',
                      color: isPrime ? 'var(--accent-prime)' : 'var(--accent-core)',
                    }}
                  >
                    {entry.role}
                  </span>
                  {entry.phase && <span style={{ color: 'var(--text-secondary)' }}>{entry.phase}</span>}
                  {entry.source && (
                    <span className="px-1 rounded text-[9px]" style={{ background: 'var(--bg-input)', color: 'var(--text-muted)' }}>
                      {entry.source}
                    </span>
                  )}
                  <span className="ml-auto opacity-60">{(entry.ts || '').slice(11, 19)}</span>
                </div>
              );
            }

            if (entry.type === 'stream') {
              const segs = formatThinkSegments(entry.text || '');
              return (
                <pre
                  key={entry.id}
                  className="whitespace-pre-wrap break-words leading-relaxed m-0"
                  style={{ color: 'var(--text-primary)' }}
                >
                  {segs.map((seg, i) => (
                    <span key={i} className={seg.isThink ? 'gen-think' : undefined}>
                      {seg.text}
                    </span>
                  ))}
                </pre>
              );
            }

            const tps = entry.elapsedMs && entry.elapsedMs > 0 ? ((entry.tokens || 0) / (entry.elapsedMs / 1000)).toFixed(1) : '?';
            return (
              <div key={entry.id} className="flex items-center gap-3 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                <span>{entry.tokens || 0} tok</span>
                <span>{((entry.elapsedMs || 0) / 1000).toFixed(1)}s</span>
                <span>{tps} tok/s</span>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
