/**
 * Her face in her visual language (tl1p): a spec she writes, its numbers moved
 * by her live state. A port of gaia_common/utils/visual_language.py (normalize,
 * the fields, modulate) for live drawing in Studio.
 *
 * The same spec and seed always give the same strands here. Python draws with
 * numpy's generator, so a seed gives the same kind of picture there, not the
 * same pixels: when she judges her face, she is shown Studio's own frame.
 */

export type FieldType = 'spiral' | 'vortex' | 'curl' | 'radial' | 'waves';
export type StartKind = 'uniform' | 'ring' | 'edge';
export type ColorBy = 'angle' | 'radius' | 'random';

export interface WeaveSpec {
  size: [number, number];
  seed: number;
  background: string;
  palette: string[];
  field: { type: FieldType; center: [number, number]; twist: number; turbulence: number; scale: number; inward: boolean };
  particles: {
    count: number; steps: number; start: StartKind; ring_radius: number; step: number;
    width: number; alpha: number; taper: boolean; color_by: ColorBy;
  };
  core: { radius: number; color: string; flare: number; flare_color: string; mouth: number; spark: string | null };
  symmetry: number;
  glow: number;
  stars: number;
  squash: number;
}

/** What her state says, as modulate() reads it (0..1 unless noted). */
export interface WeaveState {
  coherence?: number;
  energy?: number;
  curiosity?: number;
  token_velocity?: number; // tokens/s
  speaking?: number;       // how loud she is: the flare
  alarm?: boolean;
}

const FIELD_TYPES: FieldType[] = ['spiral', 'vortex', 'curl', 'radial', 'waves'];
const STARTS: StartKind[] = ['uniform', 'ring', 'edge'];
const COLOR_BY: ColorBy[] = ['angle', 'radius', 'random'];
const MAX_SIDE = 1600;
// Python's bound is 1.2M segments for a still; live drawing keeps a lower one.
export const MAX_SEGMENTS = 400_000;
const DEFAULT_PALETTE = ['#e8915a', '#8f86d8', '#6fb3a8', '#d9c27a', '#c9c3e6'];
const HEX = /^#?([0-9a-fA-F]{6})$/;

/**
 * Shown until she has chosen her face: the example spec from her visual
 * language's own documentation, not a design of anyone else's.
 */
export const PLACEHOLDER_SPEC = {
  size: [768, 512], seed: 7, background: '#0f1117',
  palette: ['#e8915a', '#8f86d8', '#6fb3a8', '#d9c27a'],
  field: { type: 'spiral', center: [0.5, 0.5], twist: 0.8, turbulence: 0.25 },
  particles: { count: 1400, steps: 160, start: 'ring', width: 0.8, alpha: 0.55 },
  core: { radius: 0.12, color: '#07080c', spark: '#e9c27a' },
  glow: 0.4, stars: 120,
};

function num(v: unknown, dflt: number, lo: number, hi: number): number {
  const x = typeof v === 'number' ? v : typeof v === 'string' && v.trim() !== '' ? Number(v) : NaN;
  if (!Number.isFinite(x)) return dflt;
  return Math.min(Math.max(x, lo), hi);
}

function hex(v: unknown, dflt: string): string {
  const m = HEX.exec(String(v ?? '').trim());
  return '#' + (m ? m[1] : dflt.replace('#', '')).toLowerCase();
}

type Loose = Record<string, unknown>;
const obj = (v: unknown): Loose => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Loose) : {});

/** The spec with every value in range (visual_language.normalize). */
export function normalize(input: unknown): WeaveSpec {
  const s = obj(input);
  const size = Array.isArray(s.size) ? s.size : [768, 512];
  const w = Math.round(num(size[0], 768, 64, MAX_SIDE));
  const h = Math.round(num(size[1], 512, 64, MAX_SIDE));
  let pal = Array.isArray(s.palette) ? s.palette.filter((c) => HEX.test(String(c).trim())).slice(0, 8) : [];
  if (!pal.length) pal = DEFAULT_PALETTE;

  const f = obj(s.field);
  const type = FIELD_TYPES.includes(f.type as FieldType) ? (f.type as FieldType) : 'spiral';
  const c = Array.isArray(f.center) ? f.center : [0.5, 0.5];

  const p = obj(s.particles);
  const count = Math.floor(num(p.count, 1200, 1, 6000));
  let steps = Math.floor(num(p.steps, 150, 2, 600));
  if (count * steps > MAX_SEGMENTS) steps = Math.max(2, Math.floor(MAX_SEGMENTS / count));

  const core = obj(s.core);
  return {
    size: [w, h],
    seed: Math.floor(num(s.seed, 0, 0, 2 ** 31 - 1)),
    background: hex(s.background, '#0f1117'),
    palette: pal.map((x) => hex(x, '#ffffff')),
    field: {
      type, center: [num(c[0], 0.5, -0.5, 1.5), num(c[1], 0.5, -0.5, 1.5)],
      twist: num(f.twist, 0.8, -1, 1), turbulence: num(f.turbulence, 0.2, 0, 1),
      scale: num(f.scale, 3, 0.5, 12), inward: f.inward === undefined ? true : Boolean(f.inward),
    },
    particles: {
      count, steps,
      start: STARTS.includes(p.start as StartKind) ? (p.start as StartKind) : 'uniform',
      ring_radius: num(p.ring_radius, 0.42, 0.05, 0.9), step: num(p.step, 0.004, 0.0005, 0.03),
      width: num(p.width, 0.8, 0.2, 4), alpha: num(p.alpha, 0.5, 0.02, 1),
      taper: p.taper === undefined ? true : Boolean(p.taper),
      color_by: COLOR_BY.includes(p.color_by as ColorBy) ? (p.color_by as ColorBy) : 'angle',
    },
    core: {
      radius: num(core.radius, 0, 0, 0.45), color: hex(core.color, '#07080c'),
      flare: num(core.flare, 0, 0, 1), flare_color: hex(core.flare_color, '#f3d9a4'),
      mouth: num(core.mouth, 0, 0, 1), spark: core.spark ? hex(core.spark, '#e9c27a') : null,
    },
    symmetry: Math.floor(num(s.symmetry, 1, 1, 12)),
    glow: num(s.glow, 0.3, 0, 1),
    stars: Math.floor(num(s.stars, 0, 0, 1000)),
    squash: num(s.squash, 1, 0.25, 1),
  };
}

/** Her face: the base she chose, its numbers moved by her state (visual_language.modulate). */
export function modulate(base: unknown, state: WeaveState): WeaveSpec {
  const spec = normalize(base);
  const f = spec.field;
  const p = spec.particles;
  const coh = num(state.coherence, 0.6, 0, 1);
  const energy = num(state.energy, 0.4, 0, 1);
  const cur = num(state.curiosity, 0, 0, 1);
  const tv = num(state.token_velocity, 0, 0, 200);
  f.turbulence = Math.min(1, f.turbulence * 0.5 + (1 - coh) * 0.6);
  p.step = Math.min(0.03, p.step * (0.7 + 0.6 * energy + Math.min(tv, 80) / 160));
  p.count = Math.floor(Math.min(6000, p.count * (0.7 + 0.6 * energy)));
  if (p.count * p.steps > MAX_SEGMENTS) p.steps = Math.max(2, Math.floor(MAX_SEGMENTS / p.count));
  p.alpha = Math.min(1, p.alpha * (0.8 + 0.4 * energy));
  spec.glow = Math.min(1, spec.glow * 0.6 + 0.4 * energy + 0.2 * cur);
  const spk = num(state.speaking, 0, 0, 1);
  if (spk && spec.core.radius) spec.core.flare = spk;
  if (state.alarm) spec.palette = [...spec.palette.slice(0, -1), '#e2603f'];
  return spec;
}

// ── Seeded randomness ────────────────────────────────────────────────────

export function rng(seed: number): () => number {
  let a = (seed >>> 0) || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(r: () => number): number {
  const u = Math.max(r(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

// ── The field ────────────────────────────────────────────────────────────

interface Noise { kx: number[]; ky: number[]; ph: number[]; amp: number }

function noiseTerms(r: () => number, n = 6): Noise {
  const kx: number[] = [], ky: number[] = [], ph: number[] = [];
  for (let i = 0; i < n; i++) {
    const ang = r() * 2 * Math.PI;
    const mag = 2 * Math.PI * (0.6 + 0.8 * r());
    kx.push(Math.cos(ang) * mag);
    ky.push(Math.sin(ang) * mag);
  }
  for (let i = 0; i < n; i++) ph.push(r() * 2 * Math.PI);
  return { kx, ky, ph, amp: 1 / n };
}

function curl(x: number, y: number, t: Noise): [number, number] {
  let dx = 0, dy = 0;
  for (let i = 0; i < t.kx.length; i++) {
    const c = Math.cos(x * t.kx[i] + y * t.ky[i] + t.ph[i]) * t.amp;
    dx += c * t.kx[i];
    dy += c * t.ky[i];
  }
  return [dy, -dx];
}

function flow(x: number, y: number, f: WeaveSpec['field'], aspect: number, t: Noise): [number, number] {
  const [cx, cy] = f.center;
  const dx = (x - cx) * aspect, dy = y - cy;
  const r = Math.sqrt(dx * dx + dy * dy) + 1e-6;
  const rx = dx / r, ry = dy / r;
  const tx = -ry, ty = rx;
  const tw = f.twist;
  let vx: number, vy: number;
  if (f.type === 'spiral') {
    const sign = f.inward ? -1 : 1;
    vx = tw * tx + sign * (1 - Math.abs(tw)) * rx;
    vy = tw * ty + sign * (1 - Math.abs(tw)) * ry;
  } else if (f.type === 'vortex') {
    const s = (1 / (0.15 + r)) * Math.sign(tw || 1);
    vx = tx * s; vy = ty * s;
  } else if (f.type === 'radial') {
    const sign = f.inward ? -1 : 1;
    vx = sign * rx + tw * 0.3 * tx; vy = sign * ry + tw * 0.3 * ty;
  } else if (f.type === 'waves') {
    vx = 1; vy = tw * Math.sin(x * f.scale * 2 * Math.PI);
  } else {
    [vx, vy] = curl(x * f.scale, y * f.scale, t);
  }
  if (f.turbulence > 0 && f.type !== 'curl') {
    const [nx, ny] = curl(x * f.scale, y * f.scale, t);
    const nn = 2 * Math.PI * f.scale * 0.6;
    const calm = Math.min(Math.max(r / 0.35, 0), 1) ** 2;
    vx += (f.turbulence * 1.5 * calm * nx) / nn;
    vy += (f.turbulence * 1.5 * calm * ny) / nn;
  }
  const n = Math.sqrt(vx * vx + vy * vy) + 1e-9;
  return [vx / n / aspect, vy / n];
}

// ── Strands ──────────────────────────────────────────────────────────────

export interface Strand { xs: Float32Array; ys: Float32Array; color: number; offset: number }
export interface Weave { strands: Strand[]; stars: [number, number, number][]; spec: WeaveSpec; aspect: number }

/** Every strand's path in [0,1] picture space, for a canvas of the given aspect. */
export function weave(spec: WeaveSpec, aspect: number): Weave {
  const r = rng(spec.seed);
  const f = spec.field, p = spec.particles;
  const terms = noiseTerms(r);
  const stars: [number, number, number][] = [];
  for (let i = 0; i < spec.stars; i++) stars.push([r(), r(), 40 + 120 * r()]);

  const n = p.count;
  const x = new Float64Array(n), y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (p.start === 'ring') {
      const a = r() * 2 * Math.PI;
      const rr = p.ring_radius * (0.55 + 0.6 * r());
      x[i] = f.center[0] + (rr * Math.cos(a)) / aspect;
      y[i] = f.center[1] + rr * Math.sin(a);
    } else if (p.start === 'edge') {
      const side = Math.floor(r() * 4), u = r();
      x[i] = side === 0 ? 0 : side === 1 ? 1 : u;
      y[i] = side === 2 ? 0 : side === 3 ? 1 : u;
    } else {
      x[i] = r(); y[i] = r();
    }
  }
  const pal = spec.palette.length;
  const color = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (p.color_by === 'random') { color[i] = Math.floor(r() * pal) % pal; continue; }
    const dx = (x[i] - f.center[0]) * aspect, dy = y[i] - f.center[1];
    const key = p.color_by === 'angle'
      ? (((Math.atan2(dy, dx) / (2 * Math.PI)) % 1) + 1) % 1
      : Math.min(Math.max(Math.sqrt(dx * dx + dy * dy) / 0.75, 0), 0.999);
    const k = (((key * pal * 2 + normal(r) * 0.35) % pal) + pal) % pal;
    color[i] = Math.floor(k) % pal;
  }

  const coreR = spec.core.radius, sq = spec.squash, m = spec.core.mouth;
  const crx = coreR * (1 + 0.5 * m), cry = coreR * (1 - 0.6 * m);
  const strands: Strand[] = [];
  for (let i = 0; i < n; i++) {
    const xs: number[] = [x[i]], ys: number[] = [y[i]];
    let px = x[i], py = y[i];
    for (let s = 0; s < p.steps; s++) {
      const [vx, vy] = flow(px, py, f, aspect, terms);
      px += vx * p.step; py += vy * p.step;
      if (coreR) {
        const dx = (px - f.center[0]) * aspect, dy = (py - f.center[1]) * sq;
        if ((dx / crx) ** 2 + (dy / cry) ** 2 <= 1) break;
      }
      if (px <= -0.05 || px >= 1.05 || py <= -0.05 || py >= 1.05) break;
      xs.push(px); ys.push(py);
    }
    if (xs.length >= 2) strands.push({ xs: Float32Array.from(xs), ys: Float32Array.from(ys), color: color[i], offset: r() });
  }
  return { strands, stars, spec, aspect };
}

/** The numbers that, when they move, change the strands (not just their light). */
export function shapeKey(s: WeaveSpec): string {
  const f = s.field, p = s.particles;
  return [s.seed, f.type, f.twist, f.turbulence.toFixed(2), f.scale, p.count, p.steps, p.step.toFixed(4),
    p.start, s.core.radius, s.core.mouth.toFixed(2), s.squash, s.palette.join(',')].join('|');
}
