import { describe, expect, it } from 'vitest';
import { modulate, normalize, PLACEHOLDER_SPEC, shapeKey, weave } from '../src/lib/weave';

// Reference numbers from gaia_common/utils/visual_language.py (modulate, normalize), 2026-12-24.
describe('weave matches her visual language', () => {
  it('modulate moves the same numbers as the Python version, at rest', () => {
    const s = modulate(PLACEHOLDER_SPEC, {});
    expect(s.field.turbulence).toBeCloseTo(0.365, 6);
    expect(s.particles.step).toBeCloseTo(0.00376, 8);
    expect(s.particles.count).toBe(1316);
    expect(s.particles.alpha).toBeCloseTo(0.528, 6);
    expect(s.glow).toBeCloseTo(0.4, 6);
    expect(s.core.flare).toBe(0);
  });

  it('modulate moves the same numbers as the Python version, speaking and alarmed', () => {
    const s = modulate(PLACEHOLDER_SPEC, {
      coherence: 0.3, energy: 0.9, curiosity: 0.5, token_velocity: 40, speaking: 0.7, alarm: true,
    });
    expect(s.field.turbulence).toBeCloseTo(0.545, 6);
    expect(s.particles.step).toBeCloseTo(0.00596, 8);
    expect(s.particles.count).toBe(1736);
    expect(s.particles.alpha).toBeCloseTo(0.638, 6);
    expect(s.glow).toBeCloseTo(0.7, 6);
    expect(s.core.flare).toBe(0.7);
    expect(s.palette[s.palette.length - 1]).toBe('#e2603f');
  });

  it('normalize keeps values in range like the Python version', () => {
    const s = normalize({ field: { type: 'nope', twist: 5 }, particles: { count: 9000 } });
    expect(s.field).toEqual({ type: 'spiral', center: [0.5, 0.5], twist: 1, turbulence: 0.2, scale: 3, inward: true });
    expect(s.particles.count).toBe(6000);
  });

  it('only numbers move: her composition, palette and seed stay hers', () => {
    const calm = modulate(PLACEHOLDER_SPEC, { energy: 0.1 });
    const busy = modulate(PLACEHOLDER_SPEC, { energy: 1, coherence: 0.1 });
    expect(busy.seed).toBe(calm.seed);
    expect(busy.palette).toEqual(calm.palette);
    expect(busy.field.type).toBe(calm.field.type);
  });

  it('the same spec and seed give the same strands', () => {
    const spec = normalize({ ...PLACEHOLDER_SPEC, particles: { count: 60, steps: 40, start: 'ring' } });
    const a = weave(spec, 1.5), b = weave(spec, 1.5);
    expect(a.strands.length).toBe(b.strands.length);
    expect(Array.from(a.strands[3].xs)).toEqual(Array.from(b.strands[3].xs));
    const other = weave({ ...spec, seed: 8 }, 1.5);
    expect(Array.from(other.strands[3].xs)).not.toEqual(Array.from(a.strands[3].xs));
  });

  it('strands stop at the still centre and stay in the picture', () => {
    const spec = normalize({ ...PLACEHOLDER_SPEC, particles: { count: 200, steps: 200, start: 'ring' } });
    const w = weave(spec, 1.5);
    for (const s of w.strands) {
      for (let i = 0; i < s.xs.length; i++) {
        const dx = (s.xs[i] - 0.5) * 1.5, dy = s.ys[i] - 0.5;
        expect(Math.hypot(dx, dy)).toBeGreaterThan(0.12 * 0.999);
        expect(s.xs[i]).toBeGreaterThan(-0.06);
        expect(s.xs[i]).toBeLessThan(1.06);
      }
    }
  });

  it('a shift in her state that changes the strands changes the key', () => {
    const a = modulate(PLACEHOLDER_SPEC, { coherence: 0.9 });
    const b = modulate(PLACEHOLDER_SPEC, { coherence: 0.2 });
    expect(shapeKey(a)).not.toBe(shapeKey(b));
    expect(shapeKey(a)).toBe(shapeKey(modulate(PLACEHOLDER_SPEC, { coherence: 0.9 })));
  });
});
