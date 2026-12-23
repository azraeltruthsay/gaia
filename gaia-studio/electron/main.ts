import { app, BrowserWindow, ipcMain } from 'electron';
import path from 'node:path';
import { startStudioServer, type StudioServerHandle } from '../server/index.js';
import { StudioWindowManager, type WindowKind } from './windowManager.js';
import { StudioTray } from './tray.js';

// Enable smooth Wayland/X11 selection on Arch Linux / KDE Plasma
if (process.platform === 'linux') {
  app.commandLine.appendSwitch('ozone-platform-hint', 'auto');
  app.commandLine.appendSwitch('enable-features', 'UseOzonePlatform,WaylandWindowDecorations');
}

const isDev = process.argv.includes('--dev') || process.env.GAIA_STUDIO_DEV === '1';
const DEV_UI_URL = process.env.GAIA_STUDIO_DEV_URL || 'http://127.0.0.1:6431';

// Started hidden at login: live in the tray until opened.
const startHidden = process.argv.includes('--hidden');
// Close-to-tray can be disabled (closing the main window then quits as before).
const trayEnabled = process.env.GAIA_STUDIO_TRAY !== '0';

let serverHandle: StudioServerHandle | null = null;
let windowManager: StudioWindowManager | null = null;
let tray: StudioTray | null = null;
let quitting = false;

function quitApp(): void {
  quitting = true;
  app.quit();
}

// One Studio per user: a second launch just brings the existing one forward.
if (!app.requestSingleInstanceLock()) {
  app.quit();
  process.exit(0);
}
app.on('second-instance', () => {
  windowManager?.show('main');
});

async function bootstrap(): Promise<void> {
  let baseUrl = DEV_UI_URL;

  if (!isDev) {
    const serverOpts = {
      host: '127.0.0.1',
      staticDistDir: path.resolve(__dirname, '..', 'dist'),
    };
    try {
      serverHandle = await startStudioServer({ ...serverOpts, port: Number(process.env.GAIA_STUDIO_PORT || 6430) });
    } catch (err) {
      // e.g. a browser-mode Studio already on 6430 (WSL2 forwards it to Windows): take any free port
      if ((err as NodeJS.ErrnoException).code !== 'EADDRINUSE') throw err;
      serverHandle = await startStudioServer({ ...serverOpts, port: 0 });
    }
    baseUrl = `http://127.0.0.1:${serverHandle.port}`;
  }

  windowManager = new StudioWindowManager({
    userDataDir: app.getPath('userData'),
    preloadPath: path.join(__dirname, 'preload.cjs'),
    baseUrl,
    // With a tray, closing the main window hides it; the hub keeps running.
    onBeforeClose: (kind, win) => {
      if (kind !== 'main' || quitting || !tray) return false;
      win.hide();
      return true;
    },
  });

  ipcMain.handle('studio:open-window', (_evt, kind: WindowKind, extraQuery?: string) => {
    windowManager?.open(kind, extraQuery || '');
  });

  ipcMain.handle('studio:set-always-on-top', (_evt, kind: WindowKind, flag: boolean) => {
    windowManager?.setAlwaysOnTop(kind, flag);
  });

  ipcMain.handle('studio:close-current', (evt) => {
    const win = BrowserWindow.fromWebContents(evt.sender);
    if (win && !win.isDestroyed()) win.close();
  });

  if (trayEnabled) {
    try {
      const hub = serverHandle?.hub;
      tray = new StudioTray(windowManager, hub ? () => hub.getSnapshot() : null, quitApp);
    } catch (err) {
      // e.g. a Linux desktop without a status-notifier host: run windowed only
      console.warn('[gaia-studio] tray unavailable:', err);
      tray = null;
    }
  }

  const main = windowManager.open('main', '', { show: !(startHidden && tray) });
  main.on('show', () => tray?.rebuildMenu());
  main.on('hide', () => tray?.rebuildMenu());
}

app.whenReady().then(() => {
  void bootstrap();
});

app.on('window-all-closed', () => {
  if (tray && !quitting) return; // keep living in the tray
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('before-quit', () => {
  quitting = true; // lets the main window really close
  tray?.destroy();
  tray = null;
  windowManager?.closeAll();
  if (serverHandle) {
    void serverHandle.close();
    serverHandle = null;
  }
});
