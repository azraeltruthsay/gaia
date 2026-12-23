import { describe, expect, it } from 'vitest';
import {
  DEFAULT_BRAIN_REGIONS,
  generateNeuronBundles,
  mapFeatureToNeuron,
  mapSynapseGraphToEdges,
} from '@/components/brain/brainGeometry';
import { parseNdjsonChunk } from '@/stores/chatStore';
import { decayedLevel, normalizeTraining, parseAffectTriples } from '../server/telemetryHub';

describe('Neural Brain Geometry & Synapse Graph Mapping', () => {
  it('generates deterministic Core and Prime neuron bundles including shared Somatosensory', () => {
    const neurons = generateNeuronBundles(DEFAULT_BRAIN_REGIONS);
    const core = neurons.filter((n) => n.tier === 'core');
    const prime = neurons.filter((n) => n.tier === 'prime');
    expect(core.length).toBeGreaterThanOrEqual(35);
    expect(prime.length).toBeGreaterThanOrEqual(45);
    expect(core.some((n) => n.region === 'Somatosensory')).toBe(true);
    expect(prime.some((n) => n.region === 'Somatosensory')).toBe(true);
  });

  it('maps features to neurons matching layer range', () => {
    const neurons = generateNeuronBundles(DEFAULT_BRAIN_REGIONS);
    const n = mapFeatureToNeuron(neurons, 'prime', 30, 123);
    expect(n).not.toBeNull();
    expect(n!.tier).toBe('prime');
    expect(n!.region).toBe('Prefrontal');
  });

  it('converts synapse_graph.json nodes and edges into renderable structural synapses', () => {
    const neurons = generateNeuronBundles(DEFAULT_BRAIN_REGIONS);
    const edges = mapSynapseGraphToEdges(
      'prime',
      {
        nodes: [
          { id: '35:100', layer: 35, feature: 100, region: 'Prefrontal', label: 'deliberation' },
          { id: '12:200', layer: 12, feature: 200, region: "Broca's Area", label: 'speech' },
        ],
        edges: [
          { source: '35:100', target: '12:200', kind: 'causal', weight: 0.85, polarity: 'inhibitory' },
          { source: '12:200', target: '35:100', kind: 'coactivation', jaccard: 0.4, cofire: 12 },
        ],
      },
      neurons,
    );
    expect(edges).toHaveLength(2);
    expect(edges[0].kind).toBe('causal');
    expect(edges[1].kind).toBe('coactivation');
    expect(edges[1].weight).toBeCloseTo(0.4); // coactivation strength comes from jaccard
    expect(edges[0].polarity).toBe(-1);
    expect(edges[0].srcLabel).toBe('deliberation');
  });
});

describe('Telemetry Affect & NDJSON Parsers', () => {
  // Shapes below are copied from live /api/palace/graph?fact_type=affect_* rows.
  const NOW = Date.parse('2026-12-22T14:19:13Z');
  it('reads drive levels from confidence and names from the predicate', () => {
    const snap = parseAffectTriples(
      [
        { subject: 'self', predicate: 'drive_novelty', object: 'drive_state', confidence: 0.35, valid_from: '2026-12-22T14:19:13+00:00', fact_type: 'affect_drive' },
        { subject: 'self', predicate: 'drive_competence', object: 'drive_state', confidence: 0.6, valid_from: '2026-12-21T14:19:13+00:00', fact_type: 'affect_drive' },
        { subject: 'self', predicate: 'curious_about_shader_morphing', object: 'attention_state', confidence: 0.55, valid_from: '2026-12-22T14:19:13+00:00', fact_type: 'affect_curious_about' },
        { subject: 'self', predicate: 'feels_calm', object: 'affect_state', confidence: 0.5, valid_from: '2026-12-22T14:19:13+00:00', fact_type: 'affect_feels' },
        { subject: 'azrael', predicate: 'drive_novelty', object: 'drive_state', confidence: 0.99, fact_type: 'affect_drive' },
      ],
      NOW,
    );
    expect(snap.drives.novelty).toBeCloseTo(0.35); // fresh: no decay; someone else's triple ignored
    expect(snap.drives.competence).toBeCloseTo(0.3); // one 24h half-life old
    expect(snap.curious_about).toEqual(['shader morphing']);
    expect(snap.curiosity).toBeCloseTo(0.55);
    expect(snap.feels).toEqual(['calm']);
  });

  it('decays like recency.decayed_relevance', () => {
    const t = { predicate: 'feels_irritation', confidence: 0.8, valid_from: '2026-12-22T02:19:13Z' };
    expect(decayedLevel(t, NOW)).toBeCloseTo(0.4); // 12h = one affect_feels half-life
    expect(decayedLevel({ predicate: 'drive_x', confidence: 0.4 }, NOW)).toBeCloseTo(0.4); // no timestamp, no decay
    expect(decayedLevel({ predicate: 'drive_x', object: '0.9' }, NOW)).toBeNull();
  });

  it('merges training manager and progress file, letting old failures go idle', () => {
    const raw = {
      manager: { state: 'idle', progress: 0, subprocess_step: 0, subprocess_loss: 0 },
      progress_file: { state: 'failed', step: 0, total_steps: 0, loss: 0, adapter_dir: '/m/gaia_persona_v1', error: 'Failed to setup QLoRA trainer', timestamp: 1796154375 },
    };
    const weeksLater = normalizeTraining(raw, 1796154375_000 + 21 * 86400_000);
    expect(weeksLater.state).toBe('idle');
    expect(weeksLater.error).toContain('QLoRA');
    expect(weeksLater.adapter).toBe('gaia_persona_v1');
    expect(weeksLater.loss).toBeNull();
    expect(normalizeTraining(raw, 1796154375_000 + 60_000).state).toBe('failed');
    const live = normalizeTraining({ manager: { state: 'training', progress: 0.25 }, progress_file: { state: 'training', step: 50, total_steps: 200, loss: 1.2 } });
    expect(live).toMatchObject({ state: 'training', progress: 0.25, step: 50, total_steps: 200, loss: 1.2 });
  });

  it('parses valid NDJSON chat chunks and ignores empty/malformed lines', () => {
    expect(parseNdjsonChunk('')).toBeNull();
    expect(parseNdjsonChunk('not-json')).toBeNull();
    expect(parseNdjsonChunk('{"type":"token","value":"Hello"}')).toEqual({ type: 'token', value: 'Hello' });
    expect(parseNdjsonChunk('{"type":"reply_done"}')).toEqual({ type: 'reply_done' });
  });
});
