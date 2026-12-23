import { BrowserWindow, screen } from 'electron';
import fs from 'node:fs';
import path from 'node:path';

export type WindowKind = 'main' | 'diagnostics' | 'orb' | 'brain';

interface WindowBounds {
  x?: number;
  y?: number;
  width: number;
  height: number;
}

const DEFAULT_BOUNDS: Record<WindowKind, WindowBounds> = {
  main: { width: 1520, height: 940 },
  diagnostics: { width: 1200, height: 780 },
  orb: { width: 420, height: 460 },
  brain: { width: 960, height: 760 },
};

const TITLES: Record<WindowKind, string> = {
  main: 'GAIA Studio',
  diagnostics: 'GAIA Studio — Diagnostics (Logs & Terminal)',
  orb: 'GAIA Presence',
  brain: 'GAIA Neural Monitor',
};

export class StudioWindowManager {
  private readonly windows = new Map<WindowKind, BrowserWindow>();
  private readonly statePath: string;
  private readonly preloadPath: string;
  private readonly baseUrl: string;
  private savedBounds: Partial<Record<WindowKind, WindowBounds>> = {};
  /** Return true to veto a window's close (e.g. hide the main window to the tray instead). */
  private readonly onBeforeClose?: (kind: WindowKind, win: BrowserWindow) => boolean;

  constructor(opts: {
    userDataDir: string;
    preloadPath: string;
    baseUrl: string;
    onBeforeClose?: (kind: WindowKind, win: BrowserWindow) => boolean;
  }) {
    this.statePath = path.join(opts.userDataDir, 'gaia-studio-windows.json');
    this.preloadPath = opts.preloadPath;
    this.baseUrl = opts.baseUrl.replace(/\/$/, '');
    this.onBeforeClose = opts.onBeforeClose;
    this.loadBounds();
  }

  public get(kind: WindowKind): BrowserWindow | null {
    const win = this.windows.get(kind);
    return win && !win.isDestroyed() ? win : null;
  }

  /** Show (creating if needed), restore and focus a window. */
  public show(kind: WindowKind): BrowserWindow {
    const win = this.open(kind);
    if (win.isMinimized()) win.restore();
    if (!win.isVisible()) win.show();
    win.focus();
    return win;
  }

  private loadBounds(): void {
    try {
      if (fs.existsSync(this.statePath)) {
        this.savedBounds = JSON.parse(fs.readFileSync(this.statePath, 'utf-8'));
      }
    } catch {
      this.savedBounds = {};
    }
  }

  private saveBounds(): void {
    try {
      fs.mkdirSync(path.dirname(this.statePath), { recursive: true });
      fs.writeFileSync(this.statePath, JSON.stringify(this.savedBounds, null, 2));
    } catch {
      // non-fatal
    }
  }

  private resolveBounds(kind: WindowKind): WindowBounds {
    const saved = this.savedBounds[kind];
    if (!saved) return DEFAULT_BOUNDS[kind];
    // Ensure saved position is still on a visible display
    if (typeof saved.x === 'number' && typeof saved.y === 'number') {
      const displays = screen.getAllDisplays();
      const onScreen = displays.some((d) => {
        const b = d.workArea;
        return saved.x! >= b.x - 100 && saved.x! <= b.x + b.width - 60 && saved.y! >= b.y - 40 && saved.y! <= b.y + b.height - 60;
      });
      if (onScreen) return saved;
    }
    return { width: saved.width || DEFAULT_BOUNDS[kind].width, height: saved.height || DEFAULT_BOUNDS[kind].height };
  }

  public open(kind: WindowKind, extraQuery = '', opts: { show?: boolean } = {}): BrowserWindow {
    const existing = this.windows.get(kind);
    if (existing && !existing.isDestroyed()) {
      if (opts.show !== false) {
        if (existing.isMinimized()) existing.restore();
        if (!existing.isVisible()) existing.show();
        existing.focus();
      }
      return existing;
    }

    const bounds = this.resolveBounds(kind);
    const isOrb = kind === 'orb';

    const win = new BrowserWindow({
      ...bounds,
      minWidth: isOrb ? 260 : 760,
      minHeight: isOrb ? 280 : 520,
      title: TITLES[kind],
      backgroundColor: '#090b12',
      frame: !isOrb,
      alwaysOnTop: isOrb,
      autoHideMenuBar: true,
      show: opts.show !== false,
      webPreferences: {
        preload: this.preloadPath,
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: false,
      },
    });

    const query = kind === 'main' ? '' : `?window=${kind}${extraQuery ? `&${extraQuery}` : ''}`;
    void win.loadURL(`${this.baseUrl}/${query}`);

    const persist = () => {
      if (win.isDestroyed() || win.isMinimized()) return;
      const b = win.getBounds();
      this.savedBounds[kind] = { x: b.x, y: b.y, width: b.width, height: b.height };
      this.saveBounds();
    };

    win.on('close', (evt) => {
      if (this.onBeforeClose?.(kind, win)) evt.preventDefault();
    });
    win.on('moved', persist);
    win.on('resized', persist);
    win.on('closed', () => {
      this.windows.delete(kind);
      if (kind === 'main') {
        // Closing main window closes secondary windows cleanly
        for (const [k, w] of this.windows) {
          if (k !== 'main' && !w.isDestroyed()) w.close();
        }
      }
    });

    this.windows.set(kind, win);
    return win;
  }

  public setAlwaysOnTop(kind: WindowKind, flag: boolean): void {
    const win = this.windows.get(kind);
    if (win && !win.isDestroyed()) {
      win.setAlwaysOnTop(flag);
    }
  }

  public closeAll(): void {
    for (const win of this.windows.values()) {
      if (!win.isDestroyed()) win.close();
    }
    this.windows.clear();
  }
}
