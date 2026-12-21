import React, { useEffect, useRef } from 'react';
import { ChevronDown, ChevronRight, X } from 'lucide-react';
import { getCurrentWindowKind } from '@/lib/windows';
import { useLayoutStore, type FlyoutId } from '@/stores/layoutStore';
import { useTelemetryStore } from '@/stores/telemetryStore';
import { TopHudBar } from './components/hud/TopHudBar';
import { LeftIconRail } from './components/hud/LeftIconRail';
import { CommandPalette } from './components/hud/CommandPalette';
import { ChatPane } from './components/chat/ChatPane';
import { MorphingOrb } from './components/orb/MorphingOrb';
import { NeuralBrainMap } from './components/brain/NeuralBrainMap';
import { ThoughtStream } from './components/thoughts/ThoughtStream';
import { CommandFlyout } from './components/flyouts/CommandFlyout';
import { ImmuneFlyout } from './components/flyouts/ImmuneFlyout';
import { MemoryFlyout } from './components/flyouts/MemoryFlyout';
import { AudioFlyout } from './components/flyouts/AudioFlyout';
import { LabFlyout } from './components/flyouts/LabFlyout';
import { DiagnosticsWindow } from './components/windows/DiagnosticsWindow';
import { CompanionWindow } from './components/windows/CompanionWindow';

const FLYOUT_TITLES: Record<Exclude<FlyoutId, null>, string> = {
  command: 'Command & Architecture — Gearbox, Services & Blueprints',
  immune: 'Operations, Sleep & Immune System',
  memory: 'Memory & Corpus — Palace, Knowledge, Curriculum & Files',
  audio: 'Audio Processing & Voice Auto-Answer',
  lab: 'Lab, Training & Sovereignty Evaluation',
};

const MainGlassShell: React.FC = () => {
  const activeFlyout = useLayoutStore((s) => s.activeFlyout);
  const closeFlyout = useLayoutStore((s) => s.closeFlyout);
  const rightRailOpen = useLayoutStore((s) => s.rightRailOpen);
  const rightRailWidth = useLayoutStore((s) => s.rightRailWidth);
  const setRightRailWidth = useLayoutStore((s) => s.setRightRailWidth);
  const showOrb = useLayoutStore((s) => s.showOrb);
  const showBrain = useLayoutStore((s) => s.showBrain);
  const showThoughts = useLayoutStore((s) => s.showThoughts);
  const toggleSection = useLayoutStore((s) => s.toggleSection);
  const expandedStage = useLayoutStore((s) => s.expandedStage);
  const setExpandedStage = useLayoutStore((s) => s.setExpandedStage);

  const resizingRef = useRef(false);

  // Close flyout or expanded modal on Escape
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (expandedStage !== 'none') setExpandedStage('none');
        else if (activeFlyout) closeFlyout();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [activeFlyout, closeFlyout, expandedStage, setExpandedStage]);

  // Smooth horizontal resize handle for right Cognition & Expression rail
  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!resizingRef.current) return;
      const width = window.innerWidth - e.clientX;
      setRightRailWidth(width);
    };
    const onUp = () => {
      resizingRef.current = false;
      document.body.style.cursor = '';
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [setRightRailWidth]);

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden">
      <TopHudBar />

      <div className="flex-1 min-h-0 flex relative overflow-hidden">
        <LeftIconRail />

        {/* Center Primary Chat Canvas */}
        <main className="flex-1 min-w-0 h-full flex flex-col relative overflow-hidden">
          <ChatPane />

          {/* Slide-Over Flyout Drawer (overlays left side of main pane without unmounting Chat!) */}
          {activeFlyout && (
            <>
              <div
                className="absolute inset-0 z-20 transition-opacity"
                style={{ background: 'rgba(4,6,14,0.45)', backdropFilter: 'blur(3px)' }}
                onClick={closeFlyout}
              />
              <section
                className="absolute top-2 bottom-2 left-2 right-2 md:right-auto md:w-[min(860px,92%)] z-30 flex flex-col overflow-hidden"
                style={{
                  background: 'var(--bg-surface)',
                  backdropFilter: 'blur(22px)',
                  border: '1px solid var(--border-strong)',
                  borderRadius: 'var(--radius-panel)',
                  boxShadow: 'var(--shadow-float)',
                }}
              >
                <div
                  className="flex items-center justify-between px-4 py-2.5 border-b shrink-0"
                  style={{ borderColor: 'var(--border-subtle)' }}
                >
                  <span className="text-xs font-semibold tracking-wide" style={{ color: 'var(--text-primary)' }}>
                    {FLYOUT_TITLES[activeFlyout]}
                  </span>
                  <button
                    type="button"
                    onClick={closeFlyout}
                    className="p-1 rounded-lg hover:bg-white/10 cursor-pointer"
                    style={{ color: 'var(--text-muted)' }}
                    title="Close drawer (Esc)"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <div className="flex-1 min-h-0 overflow-hidden">
                  {activeFlyout === 'command' && <CommandFlyout />}
                  {activeFlyout === 'immune' && <ImmuneFlyout />}
                  {activeFlyout === 'memory' && <MemoryFlyout />}
                  {activeFlyout === 'audio' && <AudioFlyout />}
                  {activeFlyout === 'lab' && <LabFlyout />}
                </div>
              </section>
            </>
          )}
        </main>

        {/* Resizable Right Presence & Cognition Rail (Orb + Brain + Live Thoughts) */}
        {rightRailOpen && (
          <>
            <div
              onMouseDown={() => {
                resizingRef.current = true;
                document.body.style.cursor = 'col-resize';
              }}
              className="w-1 shrink-0 cursor-col-resize hover:bg-sky-400/40 transition-colors"
              style={{ background: 'var(--border-subtle)' }}
              title="Drag to resize Presence & Neural rail"
            />
            <aside
              style={{
                width: `${rightRailWidth}px`,
                background: 'var(--bg-elevated)',
                backdropFilter: 'blur(var(--glass-blur))',
              }}
              className="shrink-0 h-full flex flex-col overflow-hidden"
            >
              {/* Collapsible Section Toggle Strip */}
              <div
                className="flex items-center gap-1 px-2.5 py-1.5 border-b text-[10px] shrink-0"
                style={{ borderColor: 'var(--border-subtle)' }}
              >
                {([
                  { key: 'showOrb', label: 'Orb', active: showOrb },
                  { key: 'showBrain', label: 'Brain', active: showBrain },
                  { key: 'showThoughts', label: 'Thoughts', active: showThoughts },
                ] as const).map((sec) => (
                  <button
                    key={sec.key}
                    type="button"
                    onClick={() => toggleSection(sec.key)}
                    className="inline-flex items-center gap-0.5 px-2 py-0.5 rounded-full cursor-pointer"
                    style={{
                      background: sec.active ? 'var(--bg-hover)' : 'transparent',
                      border: `1px solid ${sec.active ? 'var(--border-strong)' : 'var(--border-subtle)'}`,
                      color: sec.active ? 'var(--text-primary)' : 'var(--text-muted)',
                    }}
                  >
                    {sec.active ? <ChevronDown className="w-2.5 h-2.5" /> : <ChevronRight className="w-2.5 h-2.5" />}
                    {sec.label}
                  </button>
                ))}
              </div>

              {/* Expressive Orb (Circle for Expression) */}
              {showOrb && (
                <div className="shrink-0 border-b" style={{ borderColor: 'var(--border-subtle)' }}>
                  <MorphingOrb
                    compact={showBrain && showThoughts}
                    onToggleExpand={() => setExpandedStage(expandedStage === 'orb' ? 'none' : 'orb')}
                  />
                </div>
              )}

              {/* Neural Mind Map (Brain for Detail) */}
              {showBrain && (
                <div className="shrink-0">
                  <NeuralBrainMap
                    onToggleExpand={() => setExpandedStage(expandedStage === 'brain' ? 'none' : 'brain')}
                  />
                </div>
              )}

              {/* Live Thought Generation Stream */}
              {showThoughts && <ThoughtStream compact />}
            </aside>
          </>
        )}
      </div>

      {/* Expanded Center-Stage Modal for Orb or Brain */}
      {expandedStage !== 'none' && (
        <div
          className="fixed inset-0 z-40 flex items-center justify-center p-6"
          style={{ background: 'rgba(4,6,14,0.72)', backdropFilter: 'blur(10px)' }}
          onClick={() => setExpandedStage('none')}
        >
          <div
            className="w-full max-w-4xl rounded-2xl overflow-hidden flex flex-col"
            style={{
              background: 'var(--bg-surface)',
              border: '1px solid var(--border-strong)',
              boxShadow: 'var(--shadow-float)',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-4 py-2.5 border-b" style={{ borderColor: 'var(--border-subtle)' }}>
              <span className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-secondary)' }}>
                {expandedStage === 'orb' ? 'GAIA Presence — Expanded Stage' : 'GAIA Neural Map — Expanded Stage'}
              </span>
              <button
                type="button"
                onClick={() => setExpandedStage('none')}
                className="p-1 rounded-lg hover:bg-white/10 cursor-pointer"
                style={{ color: 'var(--text-muted)' }}
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-3">
              {expandedStage === 'orb' ? (
                <MorphingOrb expanded onToggleExpand={() => setExpandedStage('none')} />
              ) : (
                <NeuralBrainMap expanded onToggleExpand={() => setExpandedStage('none')} />
              )}
            </div>
          </div>
        </div>
      )}

      <CommandPalette />
    </div>
  );
};

export const App: React.FC = () => {
  const connect = useTelemetryStore((s) => s.connect);

  useEffect(() => {
    connect();
  }, [connect]);

  const kind = getCurrentWindowKind();
  if (kind === 'diagnostics') return <DiagnosticsWindow />;
  if (kind === 'orb' || kind === 'brain') return <CompanionWindow mode={kind} />;
  return <MainGlassShell />;
};

export default App;
