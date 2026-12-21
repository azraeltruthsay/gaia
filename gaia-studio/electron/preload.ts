import { contextBridge, ipcRenderer } from 'electron';

export interface GaiaDesktopBridge {
  isDesktop: true;
  platform: string;
  openWindow: (kind: 'diagnostics' | 'orb' | 'brain', extraQuery?: string) => Promise<void>;
  setAlwaysOnTop: (kind: 'main' | 'diagnostics' | 'orb' | 'brain', flag: boolean) => Promise<void>;
  closeCurrentWindow: () => Promise<void>;
}

const bridge: GaiaDesktopBridge = {
  isDesktop: true,
  platform: process.platform,
  openWindow: (kind, extraQuery) => ipcRenderer.invoke('studio:open-window', kind, extraQuery),
  setAlwaysOnTop: (kind, flag) => ipcRenderer.invoke('studio:set-always-on-top', kind, flag),
  closeCurrentWindow: () => ipcRenderer.invoke('studio:close-current'),
};

contextBridge.exposeInMainWorld('gaiaDesktop', bridge);
