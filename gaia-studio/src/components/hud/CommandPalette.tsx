import React, { useEffect, useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import { api } from '@/lib/api';
import { openSecondaryWindow } from '@/lib/windows';
import { useLayoutStore } from '@/stores/layoutStore';

interface PaletteAction {
  id: string;
  label: string;
  category: string;
  run: () => void;
}

export const CommandPalette: React.FC = () => {
  const open = useLayoutStore((s) => s.commandPaletteOpen);
  const setOpen = useLayoutStore((s) => s.setCommandPaletteOpen);
  const toggleFlyout = useLayoutStore((s) => s.toggleFlyout);
  const setTheme = useLayoutStore((s) => s.setTheme);
  const setIntensity = useLayoutStore((s) => s.setIntensity);
  const setOrbStyle = useLayoutStore((s) => s.setOrbStyle);
  const setRightRailOpen = useLayoutStore((s) => s.setRightRailOpen);

  const [query, setQuery] = useState('');

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setOpen(!useLayoutStore.getState().commandPaletteOpen);
      } else if (e.key === 'Escape' && useLayoutStore.getState().commandPaletteOpen) {
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [setOpen]);

  const actions = useMemo<PaletteAction[]>(
    () => [
      { id: 'diag', label: 'Open Diagnostics Window (Logs & Container Terminal)', category: 'Windows', run: () => openSecondaryWindow('diagnostics') },
      { id: 'orb-win', label: 'Pop Out Ambient Presence Orb Window', category: 'Windows', run: () => openSecondaryWindow('orb') },
      { id: 'brain-win', label: 'Pop Out Full Neural Brain Monitor', category: 'Windows', run: () => openSecondaryWindow('brain') },

      { id: 'fly-cmd', label: 'Command & Architecture (Gearbox, Services, Blueprints)', category: 'Flyouts', run: () => toggleFlyout('command') },
      { id: 'fly-imm', label: 'Ops & Immune (Sleep, Doctor, Surgeon, Chaos)', category: 'Flyouts', run: () => toggleFlyout('immune') },
      { id: 'fly-mem', label: 'Memory & Corpus (Palace, Knowledge, Files, Merges)', category: 'Flyouts', run: () => toggleFlyout('memory') },
      { id: 'fly-aud', label: 'Audio & Voice (Listener, STT/TTS, Discord Whitelist)', category: 'Flyouts', run: () => toggleFlyout('audio') },
      { id: 'fly-lab', label: 'Lab & Eval (Training, Cognitive Battery, Consent)', category: 'Flyouts', run: () => toggleFlyout('lab') },

      { id: 'g1', label: 'Shift to Gear 1 (Awake — Core on GPU)', category: 'Gearbox', run: () => void api.shiftConsciousness('awake') },
      { id: 'g2', label: 'Shift to Gear 2 (Focusing — Prime on GPU)', category: 'Gearbox', run: () => void api.shiftConsciousness('focusing') },
      { id: 'gs', label: 'Enter Sleep (S)', category: 'Gearbox', run: () => void api.shiftConsciousness('sleep') },
      { id: 'wake', label: 'Wake GAIA Now', category: 'Gearbox', run: () => void api.sleepAction('sleep/wake') },

      { id: 'orb-auto', label: 'Orb-Face: Auto-Morph (GAIA Mood & Intent)', category: 'Presence', run: () => setOrbStyle('auto') },
      { id: 'orb-liq', label: 'Orb-Face: Liquid Aura', category: 'Presence', run: () => setOrbStyle('liquid') },
      { id: 'orb-pri', label: 'Orb-Face: Prism Halo', category: 'Presence', run: () => setOrbStyle('prism') },
      { id: 'orb-neb', label: 'Orb-Face: Neural Nebula', category: 'Presence', run: () => setOrbStyle('nebula') },
      { id: 'orb-lat', label: 'Orb-Face: Crystalline Lattice', category: 'Presence', run: () => setOrbStyle('lattice') },
      { id: 'orb-cor', label: 'Orb-Face: Solar Corona', category: 'Presence', run: () => setOrbStyle('corona') },
      { id: 'orb-zen', label: 'Orb-Face: Zen Ring', category: 'Presence', run: () => setOrbStyle('zen') },

      { id: 'int-rad', label: 'Visual Intensity: Flashy / Radiant', category: 'Appearance', run: () => setIntensity('radiant') },
      { id: 'int-bal', label: 'Visual Intensity: Balanced', category: 'Appearance', run: () => setIntensity('balanced') },
      { id: 'int-zen', label: 'Visual Intensity: Calm / Zen', category: 'Appearance', run: () => setIntensity('zen') },
      { id: 'th-glass', label: 'Theme: Dark Glassmorphism', category: 'Appearance', run: () => setTheme('dark-glass') },
      { id: 'th-hud', label: 'Theme: Telemetry HUD', category: 'Appearance', run: () => setTheme('hud') },
      { id: 'th-light', label: 'Theme: Light', category: 'Appearance', run: () => setTheme('light') },
      { id: 'rail', label: 'Toggle Presence & Brain Rail', category: 'Layout', run: () => setRightRailOpen(!useLayoutStore.getState().rightRailOpen) },
    ],
    [setIntensity, setOrbStyle, setRightRailOpen, setTheme, toggleFlyout],
  );

  if (!open) return null;

  const q = query.trim().toLowerCase();
  const filtered = q
    ? actions.filter((a) => a.label.toLowerCase().includes(q) || a.category.toLowerCase().includes(q))
    : actions;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-20 px-4"
      style={{ background: 'rgba(3,5,12,0.62)', backdropFilter: 'blur(6px)' }}
      onClick={() => setOpen(false)}
    >
      <div
        className="w-full max-w-lg rounded-2xl overflow-hidden"
        style={{
          background: 'var(--bg-surface-solid)',
          border: '1px solid var(--border-strong)',
          boxShadow: 'var(--shadow-float)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2.5 px-4 py-3 border-b" style={{ borderColor: 'var(--border-subtle)' }}>
          <Search className="w-4 h-4" style={{ color: 'var(--accent-core)' }} />
          <input
            autoFocus
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to flyout, orb-face, gear shift, or pop-out window…"
            className="flex-1 bg-transparent border-0 outline-none text-sm"
            style={{ color: 'var(--text-primary)' }}
          />
          <span className="text-[10px] px-1.5 py-0.5 rounded" style={{ background: 'var(--bg-input)', color: 'var(--text-muted)' }}>
            ESC
          </span>
        </div>

        <div className="max-h-80 overflow-y-auto p-1.5">
          {filtered.map((a) => (
            <button
              key={a.id}
              type="button"
              onClick={() => {
                setOpen(false);
                setQuery('');
                a.run();
              }}
              className="w-full flex items-center justify-between px-3 py-2 rounded-lg text-left text-xs hover:bg-white/10 cursor-pointer"
            >
              <span>{a.label}</span>
              <span className="text-[10px] px-2 py-0.5 rounded-full" style={{ background: 'var(--bg-input)', color: 'var(--text-muted)' }}>
                {a.category}
              </span>
            </button>
          ))}
          {filtered.length === 0 && (
            <div className="text-center py-6 text-xs" style={{ color: 'var(--text-muted)' }}>No matching commands.</div>
          )}
        </div>
      </div>
    </div>
  );
};
