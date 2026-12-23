import { describe, expect, it } from 'vitest';
import { deriveTrayStatus, paintOrb } from '../electron/trayStatus';
import type { TelemetrySnapshot } from '../server/types';

function snap(over: Partial<TelemetrySnapshot> = {}): TelemetrySnapshot {
  return {
    connected: { web: true, activations: true, generation: true, autonomous: true, audio: true },
    lifecycle: { state: 'awake' },
    consciousness: {},
    services: [],
    sleep: { state: 'active' },
    doctor: null,
    serenity: null,
    training: null,
    audio: null,
    affect: { drives: {}, feels: [], curious_about: [], updatedAt: 0 },
    recentGenerations: [],
    ...over,
  };
}

describe('deriveTrayStatus', () => {
  it('reports dev mode without an in-process hub and offline when gaia-web is down', () => {
    expect(deriveTrayStatus(null).mood).toBe('dev');
    expect(deriveTrayStatus(snap({ connected: { web: false, activations: false, generation: false, autonomous: false, audio: false } })).mood).toBe('offline');
  });

  it('maps lifecycle and sleep cycle to moods', () => {
    expect(deriveTrayStatus(snap())).toEqual({ mood: 'awake', label: 'Awake' });
    expect(deriveTrayStatus(snap({ lifecycle: { state: 'deep_sleep' } }))).toEqual({ mood: 'asleep', label: 'Deep Sleep' });
    // sleep cycle can be asleep while the lifecycle still says awake
    expect(deriveTrayStatus(snap({ sleep: { state: 'asleep' } }))).toEqual({ mood: 'asleep', label: 'Asleep' });
    expect(deriveTrayStatus(snap({ lifecycle: { state: 'meditation' } })).mood).toBe('resting');
    expect(deriveTrayStatus(snap({ sleep: { state: 'drowsy' } }))).toEqual({ mood: 'resting', label: 'Drowsy' });
  });

  it('lets doctor alarms override the mood but keeps the state in the label', () => {
    const s = deriveTrayStatus(snap({ lifecycle: { state: 'sleep' }, doctor: { active_alarms: ['gaia-core', 'gaia-mcp'] } }));
    expect(s).toEqual({ mood: 'alarm', label: 'Sleep · 2 alarms' });
  });
});

describe('paintOrb', () => {
  it('paints a premultiplied BGRA orb: opaque centre, clear corners', () => {
    const size = 32;
    const px = paintOrb(size, [56, 214, 230]);
    expect(px.length).toBe(size * size * 4);
    const at = (x: number, y: number) => Array.from(px.subarray((y * size + x) * 4, (y * size + x) * 4 + 4));
    expect(at(0, 0)[3]).toBe(0);
    expect(at(16, 16)[3]).toBe(255);
    for (let i = 0; i < px.length; i += 4) {
      expect(Math.max(px[i], px[i + 1], px[i + 2])).toBeLessThanOrEqual(px[i + 3]);
    }
  });
});
