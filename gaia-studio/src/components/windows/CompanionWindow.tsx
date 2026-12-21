import React, { useState } from 'react';
import { Pin, X } from 'lucide-react';
import { MorphingOrb } from '@/components/orb/MorphingOrb';
import { NeuralBrainMap } from '@/components/brain/NeuralBrainMap';
import { ThoughtStream } from '@/components/thoughts/ThoughtStream';
import { isElectronDesktop } from '@/lib/windows';

export const CompanionWindow: React.FC<{ mode: 'orb' | 'brain' }> = ({ mode }) => {
  const [pinned, setPinned] = useState(mode === 'orb');

  const togglePin = () => {
    const next = !pinned;
    setPinned(next);
    if (window.gaiaDesktop) {
      void window.gaiaDesktop.setAlwaysOnTop(mode, next);
    }
  };

  if (mode === 'orb') {
    return (
      <div
        className="h-screen w-screen flex flex-col overflow-hidden"
        style={{ background: 'var(--bg-canvas)' }}
      >
        {/* Subtle drag header for frameless Electron companion */}
        <div className="flex items-center justify-between px-3 py-1.5 app-drag-region border-b" style={{ borderColor: 'var(--border-subtle)' }}>
          <span className="text-[11px] font-semibold tracking-wider uppercase" style={{ color: 'var(--text-secondary)' }}>
            GAIA Presence
          </span>
          <div className="flex items-center gap-1 app-no-drag">
            {isElectronDesktop() && (
              <button
                type="button"
                onClick={togglePin}
                className="p-1 rounded hover:bg-white/10 cursor-pointer"
                style={{ color: pinned ? 'var(--accent-core)' : 'var(--text-muted)' }}
                title={pinned ? 'Unpin from top' : 'Keep always on top'}
              >
                <Pin className="w-3.5 h-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={() => (window.gaiaDesktop ? void window.gaiaDesktop.closeCurrentWindow() : window.close())}
              className="p-1 rounded hover:bg-white/10 cursor-pointer"
              style={{ color: 'var(--text-muted)' }}
              title="Close companion"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
        <div className="flex-1 min-h-0">
          <MorphingOrb standalone />
        </div>
      </div>
    );
  }

  return (
    <div
      className="h-screen w-screen flex flex-col md:flex-row overflow-hidden"
      style={{ background: 'var(--bg-canvas)' }}
    >
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-2">
        <div className="glass-panel flex-1 min-h-0 overflow-hidden">
          <NeuralBrainMap standalone />
        </div>
      </div>
      <div className="w-full md:w-[360px] shrink-0 flex flex-col p-2 md:pl-0">
        <div className="glass-panel flex-1 min-h-0 flex flex-col overflow-hidden">
          <ThoughtStream />
        </div>
      </div>
    </div>
  );
};
