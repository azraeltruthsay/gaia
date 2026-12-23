import React from 'react';
import {
  BookOpen,
  Cpu,
  FlaskConical,
  Headphones,
  MessageSquare,
  Shield,
  Terminal,
} from 'lucide-react';
import { openSecondaryWindow } from '@/lib/windows';
import { useLayoutStore, type FlyoutId } from '@/stores/layoutStore';
import { useTelemetryStore } from '@/stores/telemetryStore';

type Severity = 'nominal' | 'attention' | 'alarm';

const DOT_COLORS: Record<Severity, string> = {
  nominal: 'var(--accent-ok)',
  attention: 'var(--accent-warn)',
  alarm: 'var(--accent-danger)',
};

export const LeftIconRail: React.FC = () => {
  const activeFlyout = useLayoutStore((s) => s.activeFlyout);
  const toggleFlyout = useLayoutStore((s) => s.toggleFlyout);
  const closeFlyout = useLayoutStore((s) => s.closeFlyout);

  const lifecycle = useTelemetryStore((s) => s.lifecycle);
  const doctor = useTelemetryStore((s) => s.doctor);
  const serenity = useTelemetryStore((s) => s.serenity);
  const training = useTelemetryStore((s) => s.training);
  const audio = useTelemetryStore((s) => s.audio);

  const alarms = Array.isArray(doctor?.active_alarms) ? doctor!.active_alarms.length : 0;
  const irritations = Number(doctor?.irritation_count || 0);

  const commandStatus: Severity =
    lifecycle?.gpu_single_holder_ok === false
      ? 'alarm'
      : lifecycle?.transitioning || (lifecycle?.vram_external_mb || 0) > 1500
        ? 'attention'
        : 'nominal';

  const immuneStatus: Severity =
    alarms > 0
      ? 'alarm'
      : irritations > 0 || serenity?.serene === false
        ? 'attention'
        : 'nominal';

  const labStatus: Severity =
    String(training?.state || '') === 'failed'
      ? 'alarm'
      : String(training?.state || '') === 'training'
        ? 'attention'
        : 'nominal';

  const audioStatus: Severity =
    audio?.muted ? 'attention' : 'nominal';

  const items: Array<{
    id: Exclude<FlyoutId, null>;
    label: string;
    icon: React.FC<{ className?: string }>;
    status: Severity;
    title: string;
  }> = [
    {
      id: 'command',
      label: 'System',
      icon: Cpu,
      status: commandStatus,
      title: 'Command & Architecture — Gearbox, VRAM, Services & Blueprint Graph',
    },
    {
      id: 'immune',
      label: 'Immune',
      icon: Shield,
      status: immuneStatus,
      title: 'Ops & Immune — Sleep, Doctor, Surgeon Diff Queue & Chaos Monkey',
    },
    {
      id: 'memory',
      label: 'Memory',
      icon: BookOpen,
      status: 'nominal',
      title: 'Memory & Corpus — Unified Palace, Knowledge, Curriculum, Files & World Merges',
    },
    {
      id: 'audio',
      label: 'Audio',
      icon: Headphones,
      status: audioStatus,
      title: 'Audio & Voice — STT/TTS Engine, Host Listener & Discord Voice Whitelist',
    },
    {
      id: 'lab',
      label: 'Lab',
      icon: FlaskConical,
      status: labStatus,
      title: 'Lab & Eval — Training Monitor/Runs, Cognitive Battery & Consent Engine',
    },
  ];

  return (
    <nav
      className="w-[62px] shrink-0 h-full flex flex-col items-center py-2.5 gap-1.5 border-r select-none z-20"
      style={{
        background: 'var(--bg-elevated)',
        backdropFilter: 'blur(var(--glass-blur))',
        borderColor: 'var(--border-subtle)',
      }}
    >
      {/* Primary Chat Focus Button */}
      <button
        type="button"
        onClick={closeFlyout}
        title="Focus Primary Chat & Presence Pane"
        className="relative w-12 py-2 rounded-xl flex flex-col items-center gap-0.5 transition-all cursor-pointer"
        style={{
          background: activeFlyout === null ? 'var(--bg-hover)' : 'transparent',
          border: `1px solid ${activeFlyout === null ? 'var(--border-strong)' : 'transparent'}`,
          color: activeFlyout === null ? 'var(--accent-core)' : 'var(--text-muted)',
        }}
      >
        <MessageSquare className="w-4 h-4" />
        <span className="text-[9px] font-medium">Glass</span>
      </button>

      <div className="w-7 h-px my-0.5" style={{ background: 'var(--border-subtle)' }} />

      {/* Flyout Drawer Triggers */}
      {items.map((item) => {
        const Icon = item.icon;
        const active = activeFlyout === item.id;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => toggleFlyout(item.id)}
            title={item.title}
            className="relative w-12 py-2 rounded-xl flex flex-col items-center gap-0.5 transition-all cursor-pointer hover:bg-white/5"
            style={{
              background: active ? 'var(--bg-hover)' : 'transparent',
              border: `1px solid ${active ? 'var(--border-strong)' : 'transparent'}`,
              color: active ? 'var(--text-primary)' : 'var(--text-secondary)',
            }}
          >
            <span
              className="absolute top-1.5 right-1.5 w-1.5 h-1.5 rounded-full"
              style={{ background: DOT_COLORS[item.status] }}
            />
            <Icon className="w-4 h-4" />
            <span className="text-[9px] font-medium">{item.label}</span>
          </button>
        );
      })}

      <div className="flex-1" />

      {/* Pop-Out Logs & Terminal Shortcut */}
      <button
        type="button"
        onClick={() => openSecondaryWindow('diagnostics')}
        title="Pop out Diagnostics Window (Multi-Service Logs & Container Terminal)"
        className="w-12 py-2 rounded-xl flex flex-col items-center gap-0.5 transition-all cursor-pointer hover:bg-white/10"
        style={{ color: 'var(--accent-ok)', border: '1px solid var(--border-subtle)' }}
      >
        <Terminal className="w-4 h-4" />
        <span className="text-[9px] font-medium">Logs</span>
      </button>
    </nav>
  );
};
