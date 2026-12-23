// Pure helpers for the system-tray icon: derive a status from the hub snapshot
// and paint a small orb bitmap for it. No Electron imports, so it is testable.
import type { TelemetrySnapshot } from '../server/types.js';

export type TrayMood = 'offline' | 'alarm' | 'asleep' | 'resting' | 'awake' | 'dev';

export interface TrayStatus {
  mood: TrayMood;
  /** One-line human summary for the tooltip and the menu header. */
  label: string;
}

const RESTING = new Set(['meditation', 'parked', 'drowsy']);
const SLEEPING = new Set(['sleep', 'deep_sleep']);

function titleCase(s: string): string {
  return s
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((w) => w[0].toUpperCase() + w.slice(1))
    .join(' ');
}

export function deriveTrayStatus(snap: TelemetrySnapshot | null): TrayStatus {
  if (!snap) return { mood: 'dev', label: 'Dev mode (hub runs separately)' };
  if (!snap.connected.web) return { mood: 'offline', label: 'GAIA unreachable' };

  const lc = (snap.lifecycle?.state || '').toLowerCase();
  const sleepState = String(snap.sleep?.state ?? '').toLowerCase();
  const alarms = snap.doctor?.active_alarms?.length ?? 0;

  let mood: TrayMood = 'awake';
  let base = lc ? titleCase(lc) : 'Connected';
  if (SLEEPING.has(lc) || sleepState === 'asleep') {
    mood = 'asleep';
    base = SLEEPING.has(lc) ? titleCase(lc) : 'Asleep';
  } else if (RESTING.has(lc) || sleepState === 'drowsy') {
    mood = 'resting';
    base = RESTING.has(lc) ? titleCase(lc) : 'Drowsy';
  }

  if (alarms > 0) {
    return { mood: 'alarm', label: `${base} · ${alarms} alarm${alarms === 1 ? '' : 's'}` };
  }
  return { mood, label: base };
}

/** Core colour (RGB) per mood; the orb is shaded from this. */
export const MOOD_COLORS: Record<TrayMood, [number, number, number]> = {
  awake: [56, 214, 230], // cyan
  resting: [168, 132, 255], // violet
  asleep: [86, 104, 220], // indigo
  alarm: [255, 112, 72], // ember
  offline: [128, 134, 148], // grey
  dev: [96, 200, 150], // green
};

/**
 * Paint a size×size orb as raw premultiplied BGRA pixels (Electron's
 * nativeImage.createFromBitmap format on Windows and Linux): a soft-edged sphere
 * with a highlight and a glow ring.
 */
export function paintOrb(size: number, rgb: [number, number, number]): Buffer {
  const buf = Buffer.alloc(size * size * 4);
  const c = (size - 1) / 2;
  const r = size * 0.36; // body radius
  const glowR = size * 0.5; // outer glow radius
  const hx = c - r * 0.35;
  const hy = c - r * 0.4; // highlight centre (upper-left)

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const d = Math.hypot(x - c, y - c);

      // glow layer: the base colour fading out from the body edge
      const gt = Math.min(1, Math.max(0, (d - r) / (glowR - r)));
      const glowA = d <= glowR ? 0.5 * (1 - gt) * (1 - gt) : 0;

      // body layer: anti-aliased sphere, darker toward the rim, lit upper-left
      const bodyA = Math.min(1, Math.max(0, r + 0.5 - d));
      const rim = Math.min(1, d / r);
      const shade = 1 - 0.3 * rim * rim;
      const hl = Math.max(0, 1 - Math.hypot(x - hx, y - hy) / (r * 0.75));
      const lift = hl * hl * 0.65;
      const body = rgb.map((ch) => ch * shade + (255 - ch * shade) * lift);

      // body over glow, premultiplied
      const a = bodyA + glowA * (1 - bodyA);
      const pm = (i: number) => body[i] * bodyA + rgb[i] * glowA * (1 - bodyA);

      // Skia N32 bitmaps are premultiplied BGRA
      const i = (y * size + x) * 4;
      buf[i] = Math.round(Math.min(255, pm(2)));
      buf[i + 1] = Math.round(Math.min(255, pm(1)));
      buf[i + 2] = Math.round(Math.min(255, pm(0)));
      buf[i + 3] = Math.round(Math.min(1, a) * 255);
    }
  }
  return buf;
}
