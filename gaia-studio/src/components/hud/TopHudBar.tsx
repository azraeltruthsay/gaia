import React, { useState } from 'react';
import {
  Command,
  Cpu,
  ExternalLink,
  Mic,
  MicOff,
  Palette,
  PanelRight,
  Sparkles,
  Terminal,
} from 'lucide-react';
import { api } from '@/lib/api';
import { openSecondaryWindow } from '@/lib/windows';
import {
  useLayoutStore,
  type ThemeId,
  type VisualIntensity,
} from '@/stores/layoutStore';
import { useTelemetryStore } from '@/stores/telemetryStore';

const THEMES: Array<{ id: ThemeId; label: string }> = [
  { id: 'dark-glass', label: 'Glass' },
  { id: 'hud', label: 'HUD' },
  { id: 'light', label: 'Light' },
];

const INTENSITIES: Array<{ id: VisualIntensity; label: string }> = [
  { id: 'zen', label: 'Calm' },
  { id: 'balanced', label: 'Balanced' },
  { id: 'radiant', label: 'Flashy' },
];

export const TopHudBar: React.FC = () => {
  const lifecycle = useTelemetryStore((s) => s.lifecycle);
  const consciousness = useTelemetryStore((s) => s.consciousness);
  const services = useTelemetryStore((s) => s.services);
  const audio = useTelemetryStore((s) => s.audio);
  const connected = useTelemetryStore((s) => s.connected);
  const hubConnected = useTelemetryStore((s) => s.hubConnected);

  const theme = useLayoutStore((s) => s.theme);
  const intensity = useLayoutStore((s) => s.intensity);
  const rightRailOpen = useLayoutStore((s) => s.rightRailOpen);
  const setTheme = useLayoutStore((s) => s.setTheme);
  const setIntensity = useLayoutStore((s) => s.setIntensity);
  const setRightRailOpen = useLayoutStore((s) => s.setRightRailOpen);
  const toggleFlyout = useLayoutStore((s) => s.toggleFlyout);
  const setCommandPaletteOpen = useLayoutStore((s) => s.setCommandPaletteOpen);

  const [popMenuOpen, setPopMenuOpen] = useState(false);

  const vramTotal = lifecycle?.vram_total_mb || 16384;
  const vramUsed = lifecycle?.vram_actual_used_mb ?? lifecycle?.vram_used_mb ?? 0;
  const vramPct = Math.min(100, Math.round((vramUsed / vramTotal) * 100));
  const gearName = (lifecycle?.state || (hubConnected ? 'offline' : 'connecting')).replace('_', ' ');

  const healthyCount = services.filter((s) => s.status === 'healthy' || s.status === 'online' || s.status === 'ok').length;

  return (
    <header
      className="h-11 px-3 flex items-center gap-2.5 border-b shrink-0 relative z-30 select-none"
      style={{
        background: 'var(--bg-elevated)',
        backdropFilter: 'blur(var(--glass-blur))',
        borderColor: 'var(--border-subtle)',
      }}
    >
      {/* Brand + live hub dot */}
      <div className="flex items-center gap-2 pr-1">
        <span
          className="w-2.5 h-2.5 rounded-full animate-pulse-soft"
          style={{
            background: connected.web
              ? 'var(--accent-ok)'
              : hubConnected
                ? 'var(--accent-warn)'
                : 'var(--accent-danger)',
          }}
          title={connected.web ? 'Connected to GAIA (:6414)' : 'Waiting for GAIA Web (:6414)'}
        />
        <span className="font-bold tracking-wider text-sm bg-gradient-to-r from-sky-400 to-purple-400 bg-clip-text text-transparent">
          GAIA
        </span>
        <span className="text-[11px] hidden lg:inline" style={{ color: 'var(--text-muted)' }}>
          Studio
        </span>
      </div>

      {/* Live Gear + Consciousness Matrix Pill */}
      <button
        type="button"
        onClick={() => toggleFlyout('command')}
        className="flex items-center gap-2 px-2.5 py-1 rounded-full text-[11px] cursor-pointer transition-colors hover:brightness-110"
        style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}
        title="Open Gearbox & Consciousness Matrix"
      >
        <Cpu className="w-3.5 h-3.5" style={{ color: 'var(--accent-core)' }} />
        <span className="font-semibold uppercase tracking-wide text-[10px]" style={{ color: 'var(--text-primary)' }}>
          {gearName}
        </span>
        <span className="hidden sm:flex items-center gap-1.5 pl-1 border-l text-[10px]" style={{ borderColor: 'var(--border-subtle)' }}>
          {(['core', 'prime'] as const).map((tier) => {
            const state = consciousness[tier]?.actual || 'unconscious';
            const dot =
              state === 'conscious'
                ? 'var(--accent-ok)'
                : state === 'subconscious'
                  ? 'var(--accent-warn)'
                  : 'var(--text-muted)';
            return (
              <span key={tier} className="inline-flex items-center gap-1 capitalize" style={{ color: 'var(--text-secondary)' }}>
                <span className="w-1.5 h-1.5 rounded-full" style={{ background: dot }} />
                {tier}
              </span>
            );
          })}
        </span>
      </button>

      {/* Compact VRAM Bar */}
      <button
        type="button"
        onClick={() => toggleFlyout('command')}
        className="hidden md:flex items-center gap-2 px-2.5 py-1 rounded-full text-[10px] cursor-pointer"
        style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}
        title={`GPU VRAM: ${vramUsed} / ${vramTotal} MB`}
      >
        <span style={{ color: 'var(--text-muted)' }}>VRAM</span>
        <div className="w-16 h-1.5 rounded-full overflow-hidden" style={{ background: 'rgba(255,255,255,0.08)' }}>
          <div
            className="h-full rounded-full transition-all duration-500"
            style={{
              width: `${vramPct}%`,
              background: vramPct > 85 ? 'var(--accent-danger)' : vramPct > 65 ? 'var(--accent-warn)' : 'var(--accent-core)',
            }}
          />
        </div>
        <span className="font-mono" style={{ color: 'var(--text-secondary)' }}>{vramPct}%</span>
      </button>

      {/* Service Health Counter */}
      <button
        type="button"
        onClick={() => toggleFlyout('command')}
        className="hidden xl:flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] cursor-pointer"
        style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}
      >
        <span className="w-1.5 h-1.5 rounded-full" style={{ background: healthyCount > 0 ? 'var(--accent-ok)' : 'var(--text-muted)' }} />
        {services.length > 0 ? `${healthyCount}/${services.length} services` : 'services --'}
      </button>

      <div className="flex-1" />

      {/* Audio Quick Mute */}
      <button
        type="button"
        onClick={() => void api.toggleAudioMute(!audio?.muted).catch(() => toggleFlyout('audio'))}
        className="p-1.5 rounded-lg hover:bg-white/10 cursor-pointer"
        style={{ color: audio?.muted ? 'var(--accent-danger)' : audio?.state === 'synthesizing' ? 'var(--accent-prime)' : 'var(--text-secondary)' }}
        title={audio?.muted ? 'Audio muted (click to unmute)' : `Audio: ${audio?.state || 'idle'}`}
      >
        {audio?.muted ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
      </button>

      {/* Visual Intensity Segmented Pill */}
      <div
        className="hidden sm:flex items-center p-0.5 rounded-full text-[10px]"
        style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}
        title="Visual intensity (Calm / Balanced / Flashy)"
      >
        <Sparkles className="w-3 h-3 mx-1.5" style={{ color: 'var(--accent-prime)' }} />
        {INTENSITIES.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setIntensity(item.id)}
            className="px-2 py-0.5 rounded-full cursor-pointer transition-colors"
            style={{
              background: intensity === item.id ? 'var(--accent-prime)' : 'transparent',
              color: intensity === item.id ? '#060811' : 'var(--text-muted)',
              fontWeight: intensity === item.id ? 600 : 400,
            }}
          >
            {item.label}
          </button>
        ))}
      </div>

      {/* Theme Switcher */}
      <button
        type="button"
        onClick={() => {
          const idx = THEMES.findIndex((t) => t.id === theme);
          setTheme(THEMES[(idx + 1) % THEMES.length].id);
        }}
        className="hidden lg:inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[10px] hover:bg-white/10 cursor-pointer"
        style={{ color: 'var(--text-secondary)', border: '1px solid var(--border-subtle)' }}
        title="Cycle theme (Dark Glass → Telemetry HUD → Light)"
      >
        <Palette className="w-3 h-3" />
        {THEMES.find((t) => t.id === theme)?.label}
      </button>

      {/* Command Palette Trigger */}
      <button
        type="button"
        onClick={() => setCommandPaletteOpen(true)}
        className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[10px] hover:bg-white/10 cursor-pointer"
        style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}
        title="Command Palette (Ctrl+K)"
      >
        <Command className="w-3 h-3" />
        <span className="hidden sm:inline">Ctrl+K</span>
      </button>

      {/* Pop-Out Secondary Windows Menu */}
      <div className="relative">
        <button
          type="button"
          onClick={() => setPopMenuOpen((v) => !v)}
          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium cursor-pointer"
          style={{
            background: 'rgba(56,189,248,0.16)',
            border: '1px solid rgba(56,189,248,0.35)',
            color: 'var(--accent-core)',
          }}
          title="Open Diagnostics (Logs & Terminal) or Ambient Presence in a second window"
        >
          <Terminal className="w-3.5 h-3.5" />
          <span className="hidden md:inline">Windows</span>
          <ExternalLink className="w-3 h-3" />
        </button>

        {popMenuOpen && (
          <div
            className="absolute right-0 mt-1.5 w-60 rounded-xl p-1.5 text-xs space-y-1 z-50"
            style={{
              background: 'var(--bg-surface-solid)',
              border: '1px solid var(--border-strong)',
              boxShadow: 'var(--shadow-float)',
            }}
          >
            <button
              type="button"
              onClick={() => {
                setPopMenuOpen(false);
                openSecondaryWindow('diagnostics');
              }}
              className="w-full text-left px-2.5 py-2 rounded-lg hover:bg-white/10 cursor-pointer"
            >
              <div className="font-medium">Diagnostics Window</div>
              <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                Multi-service logs, search &amp; container terminals
              </div>
            </button>
            <button
              type="button"
              onClick={() => {
                setPopMenuOpen(false);
                openSecondaryWindow('orb');
              }}
              className="w-full text-left px-2.5 py-2 rounded-lg hover:bg-white/10 cursor-pointer"
            >
              <div className="font-medium">Ambient Presence Orb</div>
              <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                Floating expressive orb companion widget
              </div>
            </button>
            <button
              type="button"
              onClick={() => {
                setPopMenuOpen(false);
                openSecondaryWindow('brain');
              }}
              className="w-full text-left px-2.5 py-2 rounded-lg hover:bg-white/10 cursor-pointer"
            >
              <div className="font-medium">Full Neural Brain Monitor</div>
              <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                Dedicated brain map + live thought stream
              </div>
            </button>
          </div>
        )}
      </div>

      {/* Toggle Right Cognition Rail */}
      <button
        type="button"
        onClick={() => setRightRailOpen(!rightRailOpen)}
        className="p-1.5 rounded-lg hover:bg-white/10 cursor-pointer"
        style={{ color: rightRailOpen ? 'var(--accent-prime)' : 'var(--text-muted)' }}
        title={rightRailOpen ? 'Collapse Presence & Brain rail' : 'Expand Presence & Brain rail'}
      >
        <PanelRight className="w-4 h-4" />
      </button>
    </header>
  );
};
