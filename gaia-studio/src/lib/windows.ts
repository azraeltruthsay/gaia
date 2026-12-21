export type StudioWindowKind = 'main' | 'diagnostics' | 'orb' | 'brain';

declare global {
  interface Window {
    gaiaDesktop?: {
      isDesktop: true;
      platform: string;
      openWindow: (kind: 'diagnostics' | 'orb' | 'brain', extraQuery?: string) => Promise<void>;
      setAlwaysOnTop: (kind: StudioWindowKind, flag: boolean) => Promise<void>;
      closeCurrentWindow: () => Promise<void>;
    };
  }
}

export function getCurrentWindowKind(): StudioWindowKind {
  const param = new URLSearchParams(window.location.search).get('window');
  if (param === 'diagnostics' || param === 'orb' || param === 'brain') return param;
  return 'main';
}

export function isElectronDesktop(): boolean {
  return Boolean(window.gaiaDesktop?.isDesktop);
}

const POPUP_SPECS: Record<'diagnostics' | 'orb' | 'brain', string> = {
  diagnostics: 'width=1240,height=800,menubar=no,toolbar=no,location=no,status=no',
  orb: 'width=420,height=460,menubar=no,toolbar=no,location=no,status=no',
  brain: 'width=980,height=760,menubar=no,toolbar=no,location=no,status=no',
};

export function openSecondaryWindow(kind: 'diagnostics' | 'orb' | 'brain', extraQuery = ''): void {
  if (window.gaiaDesktop?.isDesktop) {
    void window.gaiaDesktop.openWindow(kind, extraQuery);
    return;
  }
  const url = `${window.location.origin}/?window=${kind}${extraQuery ? `&${extraQuery}` : ''}`;
  const popup = window.open(url, `gaia_studio_${kind}`, POPUP_SPECS[kind]);
  if (popup) popup.focus();
}

export function createSyncChannel(): BroadcastChannel | null {
  if (typeof BroadcastChannel === 'undefined') return null;
  return new BroadcastChannel('gaia-studio-sync');
}
