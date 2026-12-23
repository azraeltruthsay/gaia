import { app, Menu, nativeImage, Tray, type MenuItemConstructorOptions } from 'electron';
import path from 'node:path';
import type { TelemetrySnapshot } from '../server/types.js';
import { deriveTrayStatus, MOOD_COLORS, paintOrb, type TrayMood, type TrayStatus } from './trayStatus.js';
import type { StudioWindowManager } from './windowManager.js';

const ICON_PX = 32; // drawn at 2x; the tray shows it at 16 logical px

/** Login items only exist on Windows and macOS. */
export const supportsLoginItem = process.platform === 'win32' || process.platform === 'darwin';

/**
 * Start-at-login arguments. Unpackaged, Electron's executable needs the entry
 * script passed to it; packaged, the executable is the app itself.
 */
function loginItemArgs(): string[] {
  const args = ['--hidden'];
  return app.isPackaged ? args : [path.resolve(process.argv[1] || ''), ...args];
}

export function isLoginItemEnabled(): boolean {
  if (!supportsLoginItem) return false;
  return app.getLoginItemSettings({ path: process.execPath, args: loginItemArgs() }).openAtLogin;
}

export function setLoginItemEnabled(enabled: boolean): void {
  if (!supportsLoginItem) return;
  app.setLoginItemSettings({ openAtLogin: enabled, path: process.execPath, args: loginItemArgs() });
}

export class StudioTray {
  private readonly tray: Tray;
  private readonly icons = new Map<TrayMood, Electron.NativeImage>();
  private status: TrayStatus = { mood: 'offline', label: 'Connecting…' };
  private timer: NodeJS.Timeout | null = null;

  constructor(
    private readonly windows: StudioWindowManager,
    private readonly getSnapshot: (() => TelemetrySnapshot) | null,
    private readonly onQuit: () => void,
  ) {
    this.tray = new Tray(this.icon(this.status.mood));
    this.tray.setToolTip('GAIA Studio');
    // Windows/macOS: left-click toggles the main window. (Linux app indicators
    // usually only offer the context menu, which carries the same action.)
    this.tray.on('click', () => this.toggleMain());
    this.refresh();
    this.timer = setInterval(() => this.refresh(), 4000);
  }

  private icon(mood: TrayMood): Electron.NativeImage {
    let img = this.icons.get(mood);
    if (!img) {
      img = nativeImage.createFromBitmap(paintOrb(ICON_PX, MOOD_COLORS[mood]), {
        width: ICON_PX,
        height: ICON_PX,
        scaleFactor: 2,
      });
      this.icons.set(mood, img);
    }
    return img;
  }

  public toggleMain(): void {
    const win = this.windows.get('main');
    if (win && win.isVisible() && !win.isMinimized() && win.isFocused()) {
      win.hide();
    } else {
      this.windows.show('main');
    }
    this.rebuildMenu();
  }

  public refresh(): void {
    const next = deriveTrayStatus(this.getSnapshot ? this.getSnapshot() : null);
    if (next.mood !== this.status.mood) this.tray.setImage(this.icon(next.mood));
    const changed = next.label !== this.status.label;
    this.status = next;
    if (changed || !this.menuBuilt) {
      this.tray.setToolTip(`GAIA Studio — ${next.label}`);
      this.rebuildMenu();
    }
  }

  private menuBuilt = false;

  /** Rebuild the context menu (status line, Open/Hide label, checkboxes). */
  public rebuildMenu(): void {
    this.menuBuilt = true;
    const main = this.windows.get('main');
    const mainShown = Boolean(main && main.isVisible());
    const items: MenuItemConstructorOptions[] = [
      { label: `GAIA: ${this.status.label}`, enabled: false },
      { type: 'separator' },
      { label: mainShown ? 'Hide Studio' : 'Open Studio', click: () => this.toggleMain() },
      { label: 'Orb Companion', click: () => this.windows.show('orb') },
      { label: 'Neural Monitor', click: () => this.windows.show('brain') },
      { label: 'Diagnostics', click: () => this.windows.show('diagnostics') },
      { type: 'separator' },
      {
        label: 'Keep Studio on Top',
        type: 'checkbox',
        checked: Boolean(main?.isAlwaysOnTop()),
        enabled: Boolean(main),
        click: (item) => this.windows.setAlwaysOnTop('main', item.checked),
      },
    ];
    if (supportsLoginItem) {
      items.push({
        label: process.platform === 'win32' ? 'Start with Windows' : 'Open at Login',
        type: 'checkbox',
        checked: isLoginItemEnabled(),
        click: (item) => setLoginItemEnabled(item.checked),
      });
    }
    items.push({ type: 'separator' }, { label: 'Quit GAIA Studio', click: () => this.onQuit() });
    this.tray.setContextMenu(Menu.buildFromTemplate(items));
  }

  public destroy(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    if (!this.tray.isDestroyed()) this.tray.destroy();
  }
}
