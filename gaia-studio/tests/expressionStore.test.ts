import { describe, expect, it } from 'vitest';
import { computeExpressionState, type ExpressionInputs } from '@/stores/expressionStore';

const BASE: ExpressionInputs = {
  lifecycleState: 'awake',
  transitioning: false,
  audioState: 'idle',
  audioMuted: false,
  inThink: false,
  isGenerating: false,
  activeRole: 'core',
  tokenVelocity: 0,
  activationEnergy: 0.1,
  dominantRegion: null,
  topConceptLabel: null,
  affectDrives: {},
  serenityScore: 9,
  serenityThreshold: 10,
  alarmCount: 0,
  trainingActive: false,
};

describe('ExpressionState Fusion Engine', () => {
  it('recommends Zen Ring and low energy during sleep', () => {
    const res = computeExpressionState({ ...BASE, lifecycleState: 'deep_sleep' }, 'balanced');
    expect(res.activity).toBe('sleeping');
    expect(res.recommendedStyle).toBe('zen');
    expect(res.energy).toBeLessThan(0.25);
  });

  it('recommends Neural Nebula with Prime amethyst hue during <think>', () => {
    const res = computeExpressionState(
      { ...BASE, inThink: true, isGenerating: true, activeRole: 'prime', tokenVelocity: 35 },
      'balanced',
    );
    expect(res.activity).toBe('thinking');
    expect(res.recommendedStyle).toBe('nebula');
    expect(res.thinkDepth).toBe(1);
    expect(res.primaryHue).toBe(274);
  });

  it('recommends Prism Halo and high audio level when TTS is speaking', () => {
    const res = computeExpressionState({ ...BASE, audioState: 'synthesizing' }, 'balanced');
    expect(res.activity).toBe('speaking');
    expect(res.recommendedStyle).toBe('prism');
    expect(res.audioLevel).toBeGreaterThan(0.7);
  });

  it('recommends Crystalline Lattice when generating in Motor Cortex (code/tools)', () => {
    const res = computeExpressionState(
      { ...BASE, isGenerating: true, dominantRegion: 'Motor Cortex', tokenVelocity: 40 },
      'balanced',
    );
    expect(res.activity).toBe('working');
    expect(res.recommendedStyle).toBe('lattice');
  });

  it('recommends Solar Corona with gold hue during training/meditation', () => {
    const res = computeExpressionState({ ...BASE, trainingActive: true }, 'balanced');
    expect(res.activity).toBe('meditating');
    expect(res.recommendedStyle).toBe('corona');
    expect(res.primaryHue).toBe(42);
  });

  it('prioritizes Doctor alarms with alerting state and crimson hue', () => {
    const res = computeExpressionState({ ...BASE, alarmCount: 2, inThink: true }, 'balanced');
    expect(res.activity).toBe('alerting');
    expect(res.primaryHue).toBe(350);
  });

  it('scales energy and glow across Calm, Balanced, and Flashy intensities', () => {
    const zen = computeExpressionState({ ...BASE, isGenerating: true, tokenVelocity: 25 }, 'zen');
    const bal = computeExpressionState({ ...BASE, isGenerating: true, tokenVelocity: 25 }, 'balanced');
    const rad = computeExpressionState({ ...BASE, isGenerating: true, tokenVelocity: 25 }, 'radiant');
    expect(zen.glow).toBeLessThan(bal.glow);
    expect(bal.glow).toBeLessThanOrEqual(rad.glow);
  });
});
