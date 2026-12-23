/**
 * Raw SAE feature strengths have no fixed scale: on the live stream Core peaks
 * sit around 225–275 while Prime peaks run 730–1080, and both move whenever a
 * model is retrained. Fixed thresholds (the legacy dashboard's 0/5/15) saturate
 * everything. Instead, each tier keeps a rolling window of recent frame peaks
 * and strengths are read relative to that window's 10th–95th percentile.
 */
const WINDOW = 400;
const RECOMPUTE_EVERY = 25;

interface TierWindow {
  peaks: number[];
  sinceRecompute: number;
  lo: number;
  hi: number;
}

const windows = new Map<string, TierWindow>();

function tierKey(tier: string | undefined): string {
  return tier === 'prime' || tier === 'study' ? tier : 'core';
}

function win(tier: string | undefined): TierWindow {
  const key = tierKey(tier);
  let w = windows.get(key);
  if (!w) {
    w = { peaks: [], sinceRecompute: 0, lo: 0, hi: 0 };
    windows.set(key, w);
  }
  return w;
}

function recompute(w: TierWindow): void {
  const sorted = [...w.peaks].sort((a, b) => a - b);
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
  w.lo = at(0.1);
  w.hi = at(0.95);
  w.sinceRecompute = 0;
}

/** Record one frame's peak strength for a tier. */
export function observePeak(tier: string | undefined, peak: number): void {
  if (!Number.isFinite(peak) || peak <= 0) return;
  const w = win(tier);
  w.peaks.push(peak);
  if (w.peaks.length > WINDOW) w.peaks.splice(0, w.peaks.length - WINDOW);
  w.sinceRecompute += 1;
  if (w.peaks.length <= 20 || w.sinceRecompute >= RECOMPUTE_EVERY) recompute(w);
}

/**
 * How strong a frame's peak is against recent frames of the same tier, 0..1.
 * 0 = an ordinary quiet frame, 1 = among the strongest lately.
 */
export function peakEnergy(tier: string | undefined, peak: number): number {
  const w = win(tier);
  if (w.peaks.length < 5 || w.hi <= 0) return 0.5;
  const span = Math.max(w.hi - w.lo, w.hi * 0.05);
  return Math.max(0, Math.min(1, (peak - w.lo) / span));
}

/** A single feature's strength as a fraction of the tier's typical strong peak, 0..1. */
export function featureLevel(tier: string | undefined, strength: number): number {
  const w = win(tier);
  const ref = w.hi > 0 ? w.hi : 15; // before any data, fall back to the legacy scale
  return Math.max(0, Math.min(1, strength / ref));
}

/** Test hook. */
export function resetActivationScale(): void {
  windows.clear();
}
