import React, { useEffect, useRef, useState } from 'react';
import { api } from '@/lib/api';
import { modulate, PLACEHOLDER_SPEC, shapeKey, weave, type Weave, type WeaveSpec, type WeaveState } from '@/lib/weave';
import { useTelemetryStore } from '@/stores/telemetryStore';
import type { ExpressionState } from '@/stores/expressionStore';

/**
 * Her face in her own visual language (tl1p): the spec she chose, its numbers
 * moved by her live state (weave.modulate), drawn as the still weave with
 * light flowing along each strand. Until she has chosen one, the example spec
 * from her language's documentation stands in, and the face says so.
 */

interface WeaveFaceProps {
  compact?: boolean;
}

interface FaceSource {
  spec: unknown;
  placeholder: boolean;
}

/** What her state says, as modulate() reads it. */
export function weaveState(e: ExpressionState, tokenVelocity: number): WeaveState {
  return {
    coherence: e.coherence,
    energy: e.energy,
    curiosity: e.curiosity,
    token_velocity: tokenVelocity,
    speaking: e.activity === 'speaking' ? Math.max(0.25, e.audioLevel) : 0,
    alarm: e.activity === 'alerting',
  };
}

interface Layer {
  canvas: HTMLCanvasElement;
  weave: Weave;
  key: string;
  paths: Path2D[][]; // [color][strand-ish]: whole strands, per symmetry copy
}

const REBUILD_MS = 1500;  // her state is read this often for new strands
const FADE_MS = 1200;     // old and new strands cross over this long

function project(w: Weave, W: number, H: number) {
  const { spec } = w;
  const cx = spec.field.center[0] * W, cy = spec.field.center[1] * H;
  const rot = Array.from({ length: spec.symmetry }, (_, k) => {
    const a = (2 * Math.PI * k) / spec.symmetry;
    return [Math.cos(a), Math.sin(a)] as const;
  });
  return (x: number, y: number, k: number): [number, number] => {
    const [ca, sa] = rot[k];
    const px = x * W - cx, py = y * H - cy;
    return [cx + px * ca - py * sa, cy + (px * sa + py * ca) * spec.squash];
  };
}

function buildLayer(w: Weave, W: number, H: number, dpr: number): Layer {
  const { spec } = w;
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('2d')!;
  const at = project(w, W, H);

  for (const [sx, sy, a] of w.stars) {
    ctx.fillStyle = `rgba(220,225,240,${a / 255})`;
    ctx.beginPath(); ctx.arc(sx * W, sy * H, 0.6 * dpr, 0, 2 * Math.PI); ctx.fill();
  }

  const paths: Path2D[][] = spec.palette.map(() => []);
  for (const s of w.strands) {
    for (let k = 0; k < spec.symmetry; k++) {
      const p = new Path2D();
      let [x, y] = at(s.xs[0], s.ys[0], k);
      p.moveTo(x, y);
      for (let i = 1; i < s.xs.length; i++) { [x, y] = at(s.xs[i], s.ys[i], k); p.lineTo(x, y); }
      paths[s.color].push(p);
    }
  }

  const strands = document.createElement('canvas');
  strands.width = W; strands.height = H;
  const sc = strands.getContext('2d')!;
  sc.lineCap = 'round'; sc.lineJoin = 'round';
  sc.lineWidth = Math.max(1, spec.particles.width * dpr);
  // The still weave sits a little below full strength: the flowing light is drawn over it.
  sc.globalAlpha = spec.particles.alpha * 0.75;
  spec.palette.forEach((col, ci) => {
    sc.strokeStyle = col;
    for (const p of paths[ci]) sc.stroke(p);
  });
  if (spec.glow > 0) {
    ctx.save();
    ctx.filter = `blur(${6 * dpr}px)`;
    ctx.globalAlpha = Math.min(1, spec.glow);
    ctx.drawImage(strands, 0, 0);
    ctx.restore();
  }
  ctx.drawImage(strands, 0, 0);
  return { canvas, weave: w, key: shapeKey(spec), paths };
}

function drawCore(ctx: CanvasRenderingContext2D, spec: WeaveSpec, W: number, H: number, t: number) {
  const r = spec.core.radius;
  if (!r) return;
  const cx = spec.field.center[0] * W, cy = spec.field.center[1] * H;
  const m = spec.core.mouth;
  const rx = r * (1 + 0.5 * m) * H, ry = r * (1 - 0.6 * m) * H;
  ctx.fillStyle = spec.core.color;
  ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI); ctx.fill();
  if (spec.core.flare > 0) {
    // light from the centre toward the rim as she speaks, with a little tremor
    const reach = (0.15 + 0.85 * spec.core.flare) * (0.92 + 0.08 * Math.sin(t * 9));
    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, Math.max(1, reach * Math.max(rx, ry)));
    const a = 0.55 + 0.45 * spec.core.flare;
    g.addColorStop(0, hexA(spec.core.flare_color, a));
    g.addColorStop(1, hexA(spec.core.flare_color, 0));
    ctx.save();
    ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI); ctx.clip();
    ctx.fillStyle = g; ctx.fillRect(cx - rx, cy - ry, 2 * rx, 2 * ry);
    ctx.restore();
  }
  if (spec.core.spark) {
    const sr = Math.max(2, r * H * 0.12);
    ctx.fillStyle = spec.core.spark;
    ctx.beginPath(); ctx.arc(cx + r * H * 0.35, cy - r * H * 0.1, sr, 0, 2 * Math.PI); ctx.fill();
  }
}

function hexA(h: string, a: number): string {
  const n = parseInt(h.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

function drawFlow(ctx: CanvasRenderingContext2D, layer: Layer, W: number, H: number, t: number, alpha: number, dpr: number) {
  const { weave: w } = layer;
  const spec = w.spec;
  const at = project(w, W, H);
  // Faster when she is more energetic (her step length), never frantic.
  const speed = 0.05 + spec.particles.step * 18;
  const win = 0.18;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineWidth = Math.max(1, spec.particles.width * 1.5 * dpr);
  ctx.globalAlpha = Math.min(1, spec.particles.alpha * 1.1) * alpha;
  const byColor: Path2D[] = spec.palette.map(() => new Path2D());
  for (const s of w.strands) {
    const n = s.xs.length;
    if (n < 4) continue;
    const head = ((t * speed + s.offset) % 1) * (1 + win);
    const i1 = Math.min(n - 1, Math.floor(head * n));
    const i0 = Math.max(0, Math.floor((head - win) * n));
    if (i1 - i0 < 2) continue;
    for (let k = 0; k < spec.symmetry; k++) {
      const p = byColor[s.color];
      let [x, y] = at(s.xs[i0], s.ys[i0], k);
      p.moveTo(x, y);
      for (let i = i0 + 1; i <= i1; i++) { [x, y] = at(s.xs[i], s.ys[i], k); p.lineTo(x, y); }
    }
  }
  spec.palette.forEach((col, ci) => { ctx.strokeStyle = col; ctx.stroke(byColor[ci]); });
  ctx.restore();
}

export const WeaveFace: React.FC<WeaveFaceProps> = ({ compact = false }) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const expression = useTelemetryStore((s) => s.expression);
  const tokenVelocity = useTelemetryStore((s) => s.tokenVelocity);
  const [source, setSource] = useState<FaceSource>({ spec: PLACEHOLDER_SPEC, placeholder: true });

  // Her chosen face, when gaia-web has one (her sketch tool sets it); else the placeholder.
  useEffect(() => {
    let live = true;
    const load = () =>
      api.getFace()
        .then((r) => { if (live && r && r.spec) setSource({ spec: r.spec, placeholder: Boolean(r.placeholder) }); })
        .catch(() => undefined);
    load();
    const id = window.setInterval(load, 60_000);
    return () => { live = false; window.clearInterval(id); };
  }, []);

  const stateRef = useRef({ expression, tokenVelocity, source });
  stateRef.current = { expression, tokenVelocity, source };

  useEffect(() => {
    const canvas = canvasRef.current, wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    let raf = 0, disposed = false;
    let W = 0, H = 0, dpr = 1;
    let current: Layer | null = null, previous: Layer | null = null;
    let fadeStart = 0, lastBuild = 0;
    let liveSpec: WeaveSpec | null = null;

    const rebuild = (now: number, force = false) => {
      const { expression: e, tokenVelocity: tv, source: src } = stateRef.current;
      const spec = modulate(src.spec, weaveState(e, tv));
      liveSpec = spec;
      if (!W || !H) return;
      const key = shapeKey(spec) + `|${W}x${H}`;
      if (!force && current && current.key === key) return;
      const layer = buildLayer(weave(spec, W / H), W, H, dpr);
      layer.key = key;
      previous = current; current = layer; fadeStart = now;
    };

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      const r = wrap.getBoundingClientRect();
      const nw = Math.max(64, Math.floor(r.width * dpr)), nh = Math.max(64, Math.floor(r.height * dpr));
      if (nw === W && nh === H) return;
      W = nw; H = nh;
      canvas.width = W; canvas.height = H;
      rebuild(performance.now(), true);
      previous = null;
    };
    const ro = new ResizeObserver(resize);
    ro.observe(wrap);
    resize();

    const frame = (now: number) => {
      if (disposed) return;
      if (now - lastBuild > REBUILD_MS) { lastBuild = now; rebuild(now); }
      const t = now / 1000;
      const spec = liveSpec ?? current?.weave.spec;
      if (current && spec) {
        ctx.fillStyle = spec.background;
        ctx.fillRect(0, 0, W, H);
        const k = Math.min(1, (now - fadeStart) / FADE_MS);
        if (previous && k < 1) {
          ctx.globalAlpha = 1 - k; ctx.drawImage(previous.canvas, 0, 0);
          drawFlow(ctx, previous, W, H, t, 1 - k, dpr);
        } else previous = null;
        ctx.globalAlpha = previous ? k : 1;
        ctx.drawImage(current.canvas, 0, 0);
        ctx.globalAlpha = 1;
        drawFlow(ctx, current, W, H, t, previous ? k : 1, dpr);
        drawCore(ctx, spec, W, H, t);
      }
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => { disposed = true; cancelAnimationFrame(raf); ro.disconnect(); };
  }, []);

  return (
    <div
      ref={wrapRef}
      data-testid="weave-face"
      // sized inline: the canvas's own size must never size its box (a resize loop)
      style={{ position: 'relative', width: '100%', height: '100%', overflow: 'hidden', borderRadius: 'inherit' }}
    >
      <canvas ref={canvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block' }} />
      {source.placeholder && !compact && (
        <div className="absolute bottom-2 left-1/2 -translate-x-1/2 text-[10px] tracking-wide text-white/40 select-none">
          placeholder: she hasn't chosen her face yet
        </div>
      )}
    </div>
  );
};
