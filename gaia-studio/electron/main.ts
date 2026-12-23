import { app, BrowserWindow, ipcMain } from 'electron';
import path from 'node:path';
import { startStudioServer, type StudioServerHandle } from '../server/index.js';
import { StudioWindowManager, type WindowKind } from './windowManager.js';

// Enable smooth Wayland/X11 selection on Arch Linux / KDE Plasma
if (process.platform === 'linux') {
  app.commandLine.appendSwitch('ozone-platform-hint', 'auto');
  app.commandLine.appendSwitch('enable-features', 'UseOzonePlatform,WaylandWindowDecorations');
}

const isDev = process.argv.includes('--dev') || process.env.GAIA_STUDIO_DEV === '1';
const DEV_UI_URL = process.env.GAIA_STUDIO_DEV_URL || 'http://127.0.0.1:6431';

let serverHandle: StudioServerHandle | null = null;
let windowManager: StudioWindowManager | null = null;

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

  windowManager.open('main');
}

app.whenReady().then(() => {
  void bootstrap();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('before-quit', () => {
  windowManager?.closeAll();
  if (serverHandle) {
    void serverHandle.close();
    serverHandle = null;
  }
});
