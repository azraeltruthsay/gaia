import React, { useEffect, useRef } from 'react';
import { ExternalLink, Maximize2, Minimize2, Sliders, Sparkles } from 'lucide-react';
import { ORB_FRAGMENT_SHADER, ORB_VERTEX_SHADER } from '@/lib/shaders/orbShaders';
import { openSecondaryWindow } from '@/lib/windows';
import {
  ORB_STYLE_META,
  type ConcreteOrbStyle,
} from '@/stores/expressionStore';
import { useLayoutStore, type OrbStyleId } from '@/stores/layoutStore';
import { useTelemetryStore } from '@/stores/telemetryStore';
import { WeaveFace } from './WeaveFace';

function hslToRgb(hDeg: number, s: number, l: number): [number, number, number] {
  const h = (((hDeg % 360) + 360) % 360) / 360;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  const hue2rgb = (t: number) => {
    let tt = t;
    if (tt < 0) tt += 1;
    if (tt > 1) tt -= 1;
    if (tt < 1 / 6) return p + (q - p) * 6 * tt;
    if (tt < 1 / 2) return q;
    if (tt < 2 / 3) return p + (q - p) * (2 / 3 - tt) * 6;
    return p;
  };
  return [hue2rgb(h + 1 / 3), hue2rgb(h), hue2rgb(h - 1 / 3)];
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpHue(a: number, b: number, t: number): number {
  let diff = ((b - a + 540) % 360) - 180;
  return (a + diff * t + 360) % 360;
}

interface MorphingOrbProps {
  compact?: boolean;
  standalone?: boolean;
  expanded?: boolean;
  onToggleExpand?: () => void;
}

const STYLE_KEYS: OrbStyleId[] = ['auto', 'liquid', 'prism', 'nebula', 'lattice', 'corona', 'zen'];

export const MorphingOrb: React.FC<MorphingOrbProps> = ({
  compact = false,
  standalone = false,
  expanded = false,
  onToggleExpand,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const expression = useTelemetryStore((s) => s.expression);
  const topConceptLabel = useTelemetryStore((s) => s.topConceptLabel);
  const orbStyle = useLayoutStore((s) => s.orbStyle);
  const faceKind = useLayoutStore((s) => s.faceKind);
  const setFaceKind = useLayoutStore((s) => s.setFaceKind);
  const weaveOn = faceKind === 'weave';
  const orbTuning = useLayoutStore((s) => s.orbTuning);
  const theme = useLayoutStore((s) => s.theme);
  const setOrbStyle = useLayoutStore((s) => s.setOrbStyle);
  const patchOrbTuning = useLayoutStore((s) => s.patchOrbTuning);
  const customizerOpen = useLayoutStore((s) => s.orbCustomizerOpen);
  const setCustomizerOpen = useLayoutStore((s) => s.setOrbCustomizerOpen);

  // Active target concrete style (either auto-recommended or manually pinned)
  const resolvedStyle: ConcreteOrbStyle = orbStyle === 'auto' ? expression.recommendedStyle : orbStyle;

  // Store latest reactive values in refs so the 60fps rAF loop never tears down WebGL
  const targetRef = useRef({
    expression,
    resolvedStyle,
    orbTuning,
    lightTheme: theme === 'light',
  });
  targetRef.current = {
    expression,
    resolvedStyle,
    orbTuning,
    lightTheme: theme === 'light',
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const use2D = targetRef.current.orbTuning.use2DFallback;
    let gl: WebGLRenderingContext | null = null;
    if (!use2D) {
      gl = canvas.getContext('webgl', { alpha: true, antialias: true, powerPreference: 'low-power' });
    }

    let rafId = 0;
    let disposed = false;

    // Smoothly interpolated animation state
    const anim = {
      time: 0,
      styleFrom: ORB_STYLE_META[targetRef.current.resolvedStyle].index,
      styleTo: ORB_STYLE_META[targetRef.current.resolvedStyle].index,
      styleBlend: 1,
      hueA: targetRef.current.expression.primaryHue,
      hueB: targetRef.current.expression.secondaryHue,
      hueC: targetRef.current.expression.accentHue,
      energy: targetRef.current.expression.energy,
      turbulence: targetRef.current.expression.turbulence,
      glow: targetRef.current.expression.glow,
      audio: targetRef.current.expression.audioLevel,
      think: targetRef.current.expression.thinkDepth,
      pulseRate: targetRef.current.expression.pulseRate,
    };

    const resize = () => {
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      // Cap DPR at 1.75 to keep GPU VRAM & fill-rate featherlight alongside RTX 5080 LLMs
      const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
      const w = Math.max(64, Math.floor(rect.width * dpr));
      const h = Math.max(64, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
    };

    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();

    if (gl) {
      const compile = (type: number, src: string) => {
        const shader = gl!.createShader(type)!;
        gl!.shaderSource(shader, src);
        gl!.compileShader(shader);
        if (!gl!.getShaderParameter(shader, gl!.COMPILE_STATUS)) {
          console.warn('[MorphingOrb] shader compile error:', gl!.getShaderInfoLog(shader));
          gl!.deleteShader(shader);
          return null;
        }
        return shader;
      };

      const vs = compile(gl.VERTEX_SHADER, ORB_VERTEX_SHADER);
      const fs = compile(gl.FRAGMENT_SHADER, ORB_FRAGMENT_SHADER);
      if (vs && fs) {
        const prog = gl.createProgram()!;
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        gl.linkProgram(prog);
        gl.useProgram(prog);

        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
        const aPos = gl.getAttribLocation(prog, 'aPos');
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

        const loc = {
          uResolution: gl.getUniformLocation(prog, 'uResolution'),
          uTime: gl.getUniformLocation(prog, 'uTime'),
          uEnergy: gl.getUniformLocation(prog, 'uEnergy'),
          uTurbulence: gl.getUniformLocation(prog, 'uTurbulence'),
          uGlow: gl.getUniformLocation(prog, 'uGlow'),
          uAudio: gl.getUniformLocation(prog, 'uAudio'),
          uThink: gl.getUniformLocation(prog, 'uThink'),
          uPulseRate: gl.getUniformLocation(prog, 'uPulseRate'),
          uBloom: gl.getUniformLocation(prog, 'uBloom'),
          uLightTheme: gl.getUniformLocation(prog, 'uLightTheme'),
          uStyleFrom: gl.getUniformLocation(prog, 'uStyleFrom'),
          uStyleTo: gl.getUniformLocation(prog, 'uStyleTo'),
          uStyleBlend: gl.getUniformLocation(prog, 'uStyleBlend'),
          uColorA: gl.getUniformLocation(prog, 'uColorA'),
          uColorB: gl.getUniformLocation(prog, 'uColorB'),
          uColorC: gl.getUniformLocation(prog, 'uColorC'),
        };

        let lastTs = performance.now();

        const renderFrame = (now: number) => {
          if (disposed) return;
          rafId = requestAnimationFrame(renderFrame);
          if (document.hidden) {
            lastTs = now;
            return;
          }

          const dt = Math.min(0.05, (now - lastTs) / 1000);
          lastTs = now;

          const { expression: expr, resolvedStyle: targetStyle, orbTuning: tune, lightTheme } = targetRef.current;
          const speed = tune.morphSpeed;
          const smooth = 1 - Math.exp(-dt * 3.8 * speed);

          const desiredIdx = ORB_STYLE_META[targetStyle].index;
          if (desiredIdx !== anim.styleTo) {
            anim.styleFrom = anim.styleBlend > 0.5 ? anim.styleTo : anim.styleFrom;
            anim.styleTo = desiredIdx;
            anim.styleBlend = 0;
          }
          if (anim.styleBlend < 1) {
            anim.styleBlend = Math.min(1, anim.styleBlend + dt * 0.9 * speed);
          }

          const hA = tune.hueOverride ?? expr.primaryHue;
          const hB = tune.hueOverride != null ? (tune.hueOverride + 62) % 360 : expr.secondaryHue;
          const hC = tune.hueOverride != null ? (tune.hueOverride + 145) % 360 : expr.accentHue;

          anim.time += dt * (0.85 + anim.energy * 0.55);
          anim.hueA = lerpHue(anim.hueA, hA, smooth);
          anim.hueB = lerpHue(anim.hueB, hB, smooth);
          anim.hueC = lerpHue(anim.hueC, hC, smooth);
          anim.energy = lerp(anim.energy, expr.energy, smooth);
          anim.turbulence = lerp(anim.turbulence, expr.turbulence * tune.turbulence, smooth);
          anim.glow = lerp(anim.glow, expr.glow, smooth);
          anim.audio = lerp(anim.audio, expr.audioLevel, Math.min(1, dt * 8));
          anim.think = lerp(anim.think, expr.thinkDepth, smooth);
          anim.pulseRate = lerp(anim.pulseRate, expr.pulseRate, smooth);

          const colA = hslToRgb(anim.hueA, 0.88, 0.62);
          const colB = hslToRgb(anim.hueB, 0.85, 0.60);
          const colC = hslToRgb(anim.hueC, 0.9, 0.64);

          gl!.viewport(0, 0, canvas.width, canvas.height);
          gl!.clearColor(0, 0, 0, 0);
          gl!.clear(gl!.COLOR_BUFFER_BIT);

          gl!.uniform2f(loc.uResolution, canvas.width, canvas.height);
          gl!.uniform1f(loc.uTime, anim.time);
          gl!.uniform1f(loc.uEnergy, anim.energy);
          gl!.uniform1f(loc.uTurbulence, anim.turbulence);
          gl!.uniform1f(loc.uGlow, anim.glow);
          gl!.uniform1f(loc.uAudio, anim.audio);
          gl!.uniform1f(loc.uThink, anim.think);
          gl!.uniform1f(loc.uPulseRate, anim.pulseRate);
          gl!.uniform1f(loc.uBloom, tune.bloom);
          gl!.uniform1f(loc.uLightTheme, lightTheme ? 1.0 : 0.0);
          gl!.uniform1f(loc.uStyleFrom, anim.styleFrom);
          gl!.uniform1f(loc.uStyleTo, anim.styleTo);
          gl!.uniform1f(loc.uStyleBlend, anim.styleBlend);
          gl!.uniform3f(loc.uColorA, colA[0], colA[1], colA[2]);
          gl!.uniform3f(loc.uColorB, colB[0], colB[1], colB[2]);
          gl!.uniform3f(loc.uColorC, colC[0], colC[1], colC[2]);

          gl!.drawArrays(gl!.TRIANGLE_STRIP, 0, 4);
        };

        rafId = requestAnimationFrame(renderFrame);

        return () => {
          disposed = true;
          cancelAnimationFrame(rafId);
          ro.disconnect();
          gl?.deleteBuffer(buf);
          gl?.deleteProgram(prog);
          gl?.deleteShader(vs);
          gl?.deleteShader(fs);
        };
      }
    }

    // 2D Canvas lightweight fallback (zero WebGL VRAM)
    const ctx = canvas.getContext('2d');
    let lastTs = performance.now();
    const render2D = (now: number) => {
      if (disposed || !ctx) return;
      rafId = requestAnimationFrame(render2D);
      if (document.hidden) {
        lastTs = now;
        return;
      }
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      anim.time += dt;
      const { expression: expr, orbTuning: tune } = targetRef.current;
      const hA = tune.hueOverride ?? expr.primaryHue;
      const hB = tune.hueOverride != null ? (tune.hueOverride + 62) % 360 : expr.secondaryHue;

      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      const cx = w / 2;
      const cy = h / 2;
      const baseR = Math.min(w, h) * (0.28 + 0.03 * Math.sin(anim.time * expr.pulseRate * 2.2) + expr.audioLevel * 0.04);

      const grad = ctx.createRadialGradient(cx, cy, baseR * 0.1, cx, cy, baseR * 1.55);
      grad.addColorStop(0, `hsla(${hA}, 90%, 72%, ${0.85 * Math.min(1, tune.bloom)})`);
      grad.addColorStop(0.55, `hsla(${hB}, 85%, 56%, 0.45)`);
      grad.addColorStop(1, 'hsla(0,0%,0%,0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, baseR * 1.55, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = `hsla(${hA}, 95%, 76%, 0.85)`;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, baseR, 0, Math.PI * 2);
      ctx.stroke();
    };
    rafId = requestAnimationFrame(render2D);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
    // the canvas is only there for the orb: restart when the face switches back
  }, [orbTuning.use2DFallback, faceKind]);

  const heightClass = standalone
    ? 'h-full min-h-[240px]'
    : expanded
      ? 'h-[420px]'
      : compact
        ? 'h-[172px]'
        : 'h-[210px]';

  return (
    <div className={`relative flex flex-col ${standalone ? 'h-full' : ''}`}>
      {/* Header strip */}
      <div className="flex items-center justify-between px-3 pt-2 pb-1 text-xs">
        <div className="flex items-center gap-2 min-w-0">
          <Sparkles className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent-prime)' }} />
          <span className="font-semibold tracking-wide uppercase text-[10px]" style={{ color: 'var(--text-secondary)' }}>
            Presence
          </span>
          <span
            className="truncate px-2 py-0.5 rounded-full text-[10px] font-medium"
            style={{
              background: 'var(--bg-hover)',
              color: 'var(--text-primary)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            {expression.moodLabel}
          </span>
        </div>

        <div className="flex items-center gap-1 shrink-0 app-no-drag">
          <button
            type="button"
            onClick={() => setCustomizerOpen(!customizerOpen)}
            className="p-1 rounded-md transition-colors hover:bg-white/10"
            style={{ color: customizerOpen ? 'var(--accent-core)' : 'var(--text-muted)' }}
            title="Customize orb-face, morphing & glow"
          >
            <Sliders className="w-3.5 h-3.5" />
          </button>
          {onToggleExpand && !standalone && (
            <button
              type="button"
              onClick={onToggleExpand}
              className="p-1 rounded-md transition-colors hover:bg-white/10"
              style={{ color: 'var(--text-muted)' }}
              title={expanded ? 'Shrink orb' : 'Expand orb'}
            >
              {expanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
            </button>
          )}
          {!standalone && (
            <button
              type="button"
              onClick={() => openSecondaryWindow('orb')}
              className="p-1 rounded-md transition-colors hover:bg-white/10"
              style={{ color: 'var(--text-muted)' }}
              title="Pop out ambient orb companion window"
            >
              <ExternalLink className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* WebGL Canvas Stage */}
      <div className={`relative w-full ${heightClass} flex items-center justify-center overflow-hidden`}>
        {weaveOn ? <WeaveFace compact={compact} /> : <canvas ref={canvasRef} className="w-full h-full block" />}

        {/* Subtle bottom telemetry caption */}
        <div className="pointer-events-none absolute bottom-1.5 left-3 right-3 flex items-center justify-between text-[10px]">
          <span className="truncate opacity-75" style={{ color: 'var(--text-secondary)' }}>
            {weaveOn
              ? 'Weave · her visual language'
              : orbStyle === 'auto'
                ? `Auto · ${ORB_STYLE_META[resolvedStyle].name}`
                : ORB_STYLE_META[resolvedStyle].name}
          </span>
          {topConceptLabel && (
            <span
              className="truncate max-w-[55%] px-1.5 py-0.5 rounded text-[9px]"
              style={{ background: 'rgba(0,0,0,0.35)', color: 'var(--accent-core)' }}
            >
              {topConceptLabel}
            </span>
          )}
        </div>
      </div>

      {/* Quick Orb-Face Pills */}
      <div className="flex items-center gap-1 px-2.5 pb-2 overflow-x-auto app-no-drag">
        <button
          type="button"
          onClick={() => setFaceKind('weave')}
          title="Her face in her own visual language: a weave she composes, moved by her state"
          className="px-2 py-0.5 rounded-full text-[10px] font-medium whitespace-nowrap transition-all cursor-pointer"
          style={{
            background: weaveOn ? 'var(--accent-prime)' : 'var(--bg-input)',
            color: weaveOn ? '#06080f' : 'var(--text-secondary)',
            border: `1px solid ${weaveOn ? 'transparent' : 'var(--border-subtle)'}`,
          }}
        >
          Weave
        </button>
        {STYLE_KEYS.map((id) => {
          const active = !weaveOn && orbStyle === id;
          const label = id === 'auto' ? 'Auto' : ORB_STYLE_META[id].name.split(' ')[0];
          return (
            <button
              key={id}
              type="button"
              onClick={() => { setFaceKind('orb'); setOrbStyle(id); }}
              title={id === 'auto' ? 'Auto-morph orb style from GAIA mood & intent' : `${ORB_STYLE_META[id].name} — ${ORB_STYLE_META[id].idealFor}`}
              className="px-2 py-0.5 rounded-full text-[10px] font-medium whitespace-nowrap transition-all cursor-pointer"
              style={{
                background: active ? 'var(--accent-prime)' : 'var(--bg-input)',
                color: active ? '#06080f' : 'var(--text-secondary)',
                border: `1px solid ${active ? 'transparent' : 'var(--border-subtle)'}`,
              }}
            >
              {label}
            </button>
          );
        })}
      </div>

      {/* Orb Customizer Popover */}
      {customizerOpen && (
        <div
          className="mx-2.5 mb-2.5 p-2.5 rounded-xl text-[11px] space-y-2 app-no-drag"
          style={{
            background: 'var(--bg-surface)',
            border: '1px solid var(--border-strong)',
          }}
        >
          <div className="flex items-center justify-between">
            <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
              Orb Appearance & Morphing
            </span>
            <button
              type="button"
              onClick={() =>
                patchOrbTuning({ bloom: 1.15, turbulence: 1.0, morphSpeed: 1.0, hueOverride: null, use2DFallback: false })
              }
              className="text-[10px] underline cursor-pointer"
              style={{ color: 'var(--accent-core)' }}
            >
              Reset
            </button>
          </div>

          <label className="flex items-center justify-between gap-2">
            <span style={{ color: 'var(--text-secondary)' }}>Glow / Bloom</span>
            <input
              type="range"
              min={0.3}
              max={2.0}
              step={0.05}
              value={orbTuning.bloom}
              onChange={(e) => patchOrbTuning({ bloom: Number(e.target.value) })}
              className="w-32 accent-sky-400"
            />
          </label>

          <label className="flex items-center justify-between gap-2">
            <span style={{ color: 'var(--text-secondary)' }}>Texture / Motion</span>
            <input
              type="range"
              min={0.2}
              max={2.0}
              step={0.05}
              value={orbTuning.turbulence}
              onChange={(e) => patchOrbTuning({ turbulence: Number(e.target.value) })}
              className="w-32 accent-purple-400"
            />
          </label>

          <label className="flex items-center justify-between gap-2">
            <span style={{ color: 'var(--text-secondary)' }}>Morph Speed</span>
            <input
              type="range"
              min={0.2}
              max={2.0}
              step={0.05}
              value={orbTuning.morphSpeed}
              onChange={(e) => patchOrbTuning({ morphSpeed: Number(e.target.value) })}
              className="w-32 accent-emerald-400"
            />
          </label>

          <div className="flex items-center justify-between gap-2">
            <span style={{ color: 'var(--text-secondary)' }}>Hue Override</span>
            <div className="flex items-center gap-1.5">
              <input
                type="range"
                min={0}
                max={360}
                step={2}
                value={orbTuning.hueOverride ?? expression.primaryHue}
                onChange={(e) => patchOrbTuning({ hueOverride: Number(e.target.value) })}
                className="w-24 accent-pink-400"
              />
              <button
                type="button"
                onClick={() => patchOrbTuning({ hueOverride: null })}
                className="px-1.5 py-0.5 rounded text-[9px] cursor-pointer"
                style={{
                  background: orbTuning.hueOverride === null ? 'var(--accent-core)' : 'var(--bg-input)',
                  color: orbTuning.hueOverride === null ? '#06080f' : 'var(--text-secondary)',
                }}
              >
                Auto
              </button>
            </div>
          </div>

          <label className="flex items-center justify-between gap-2 pt-1 border-t" style={{ borderColor: 'var(--border-subtle)' }}>
            <span style={{ color: 'var(--text-secondary)' }}>Ultra-low VRAM (2D Canvas)</span>
            <input
              type="checkbox"
              checked={orbTuning.use2DFallback}
              onChange={(e) => patchOrbTuning({ use2DFallback: e.target.checked })}
            />
          </label>
        </div>
      )}
    </div>
  );
};
