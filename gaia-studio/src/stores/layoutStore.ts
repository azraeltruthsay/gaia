import { create } from 'zustand';
import { createSyncChannel } from '@/lib/windows';

export type ThemeId = 'dark-glass' | 'hud' | 'light';
export type VisualIntensity = 'zen' | 'balanced' | 'radiant';
export type OrbStyleId = 'auto' | 'liquid' | 'prism' | 'nebula' | 'lattice' | 'corona' | 'zen';
export type FlyoutId = 'command' | 'immune' | 'memory' | 'audio' | 'lab' | null;
export type ExpandedStage = 'none' | 'orb' | 'brain';
/** Her face: the WebGL orb, or the weave in her own visual language (tl1p). */
export type FaceKind = 'orb' | 'weave';

export interface OrbTuning {
  bloom: number;       // 0.2 .. 2.0
  turbulence: number;  // 0.2 .. 2.0
  morphSpeed: number;  // 0.2 .. 2.0
  hueOverride: number | null; // 0..360 or null for Auto-Tier/Mood
  use2DFallback: boolean;
}

interface PersistedPrefs {
  theme: ThemeId;
  intensity: VisualIntensity;
  orbStyle: OrbStyleId;
  faceKind: FaceKind;
  orbTuning: OrbTuning;
  rightRailOpen: boolean;
  rightRailWidth: number;
  showOrb: boolean;
  showBrain: boolean;
  showThoughts: boolean;
  convSidebarOpen: boolean;
}

const STORAGE_KEY = 'gaia_studio_layout_v1';

const DEFAULT_PREFS: PersistedPrefs = {
  theme: 'dark-glass',
  intensity: 'balanced',
  orbStyle: 'auto',
  faceKind: 'weave',
  orbTuning: {
    bloom: 1.15,
    turbulence: 1.0,
    morphSpeed: 1.0,
    hueOverride: null,
    use2DFallback: false,
  },
  rightRailOpen: true,
  rightRailWidth: 390,
  showOrb: true,
  showBrain: true,
  showThoughts: true,
  convSidebarOpen: false,
};

function loadPrefs(): PersistedPrefs {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<PersistedPrefs>;
    return {
      ...DEFAULT_PREFS,
      ...parsed,
      orbTuning: { ...DEFAULT_PREFS.orbTuning, ...(parsed.orbTuning || {}) },
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

function savePrefs(prefs: PersistedPrefs): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
    localStorage.setItem('gaia-studio-theme', prefs.theme);
  } catch {
    // ignore storage quota errors
  }
}

const syncChannel = createSyncChannel();

export interface LayoutState extends PersistedPrefs {
  activeFlyout: FlyoutId;
  expandedStage: ExpandedStage;
  commandPaletteOpen: boolean;
  orbCustomizerOpen: boolean;

  setTheme: (theme: ThemeId, broadcast?: boolean) => void;
  setIntensity: (intensity: VisualIntensity, broadcast?: boolean) => void;
  setOrbStyle: (style: OrbStyleId, broadcast?: boolean) => void;
  setFaceKind: (kind: FaceKind, broadcast?: boolean) => void;
  patchOrbTuning: (patch: Partial<OrbTuning>, broadcast?: boolean) => void;
  toggleFlyout: (id: Exclude<FlyoutId, null>) => void;
  closeFlyout: () => void;
  setRightRailOpen: (open: boolean) => void;
  setRightRailWidth: (width: number) => void;
  toggleSection: (section: 'showOrb' | 'showBrain' | 'showThoughts') => void;
  setExpandedStage: (stage: ExpandedStage) => void;
  setConvSidebarOpen: (open: boolean) => void;
  setCommandPaletteOpen: (open: boolean) => void;
  setOrbCustomizerOpen: (open: boolean) => void;
}

const initial = loadPrefs();
if (typeof document !== 'undefined') {
  document.documentElement.setAttribute('data-theme', initial.theme);
}

function persistFromState(s: LayoutState): void {
  savePrefs({
    theme: s.theme,
    intensity: s.intensity,
    orbStyle: s.orbStyle,
    faceKind: s.faceKind,
    orbTuning: s.orbTuning,
    rightRailOpen: s.rightRailOpen,
    rightRailWidth: s.rightRailWidth,
    showOrb: s.showOrb,
    showBrain: s.showBrain,
    showThoughts: s.showThoughts,
    convSidebarOpen: s.convSidebarOpen,
  });
}

export const useLayoutStore = create<LayoutState>((set, get) => ({
  ...initial,
  activeFlyout: null,
  expandedStage: 'none',
  commandPaletteOpen: false,
  orbCustomizerOpen: false,

  setTheme: (theme, broadcast = true) => {
    if (typeof document !== 'undefined') {
      document.documentElement.setAttribute('data-theme', theme);
    }
    set({ theme });
    persistFromState(get());
    if (broadcast) syncChannel?.postMessage({ type: 'theme', theme });
  },

  setIntensity: (intensity, broadcast = true) => {
    set({ intensity });
    persistFromState(get());
    if (broadcast) syncChannel?.postMessage({ type: 'intensity', intensity });
  },

  setOrbStyle: (orbStyle, broadcast = true) => {
    set({ orbStyle });
    persistFromState(get());
    if (broadcast) syncChannel?.postMessage({ type: 'orbStyle', orbStyle });
  },

  setFaceKind: (faceKind, broadcast = true) => {
    set({ faceKind });
    persistFromState(get());
    if (broadcast) syncChannel?.postMessage({ type: 'faceKind', faceKind });
  },

  patchOrbTuning: (patch, broadcast = true) => {
    const next = { ...get().orbTuning, ...patch };
    set({ orbTuning: next });
    persistFromState(get());
    if (broadcast) syncChannel?.postMessage({ type: 'orbTuning', orbTuning: next });
  },

  toggleFlyout: (id) => set((s) => ({ activeFlyout: s.activeFlyout === id ? null : id })),
  closeFlyout: () => set({ activeFlyout: null }),

  setRightRailOpen: (rightRailOpen) => {
    set({ rightRailOpen });
    persistFromState(get());
  },

  setRightRailWidth: (width) => {
    const clamped = Math.max(300, Math.min(640, width));
    set({ rightRailWidth: clamped });
    persistFromState(get());
  },

  toggleSection: (section) => {
    set((s) => ({ [section]: !s[section] }));
    persistFromState(get());
  },

  setExpandedStage: (expandedStage) => set({ expandedStage }),

  setConvSidebarOpen: (convSidebarOpen) => {
    set({ convSidebarOpen });
    persistFromState(get());
  },

  setCommandPaletteOpen: (commandPaletteOpen) => set({ commandPaletteOpen }),
  setOrbCustomizerOpen: (orbCustomizerOpen) => set({ orbCustomizerOpen }),
}));

// Keep theme & orb controls synchronized across Main, Diagnostics, and Companion windows
if (syncChannel) {
  syncChannel.onmessage = (ev: MessageEvent) => {
    const msg = ev.data as Record<string, unknown> | null;
    if (!msg) return;
    const store = useLayoutStore.getState();
    if (msg.type === 'theme' && typeof msg.theme === 'string') {
      store.setTheme(msg.theme as ThemeId, false);
    } else if (msg.type === 'intensity' && typeof msg.intensity === 'string') {
      store.setIntensity(msg.intensity as VisualIntensity, false);
    } else if (msg.type === 'orbStyle' && typeof msg.orbStyle === 'string') {
      store.setOrbStyle(msg.orbStyle as OrbStyleId, false);
    } else if (msg.type === 'faceKind' && (msg.faceKind === 'orb' || msg.faceKind === 'weave')) {
      store.setFaceKind(msg.faceKind, false);
    } else if (msg.type === 'orbTuning' && msg.orbTuning && typeof msg.orbTuning === 'object') {
      store.patchOrbTuning(msg.orbTuning as Partial<OrbTuning>, false);
    }
  };
}
