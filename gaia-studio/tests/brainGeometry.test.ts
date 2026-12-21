import { describe, expect, it } from 'vitest';
import {
  DEFAULT_BRAIN_REGIONS,
  generateNeuronBundles,
  mapFeatureToNeuron,
  mapSynapseGraphToEdges,
} from '@/components/brain/brainGeometry';
import { parseNdjsonChunk } from '@/stores/chatStore';
import { parseAffectTriples } from '../server/telemetryHub';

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
        ],
      },
      neurons,
    );
    expect(edges).toHaveLength(1);
    expect(edges[0].kind).toBe('causal');
    expect(edges[0].polarity).toBe(-1);
    expect(edges[0].srcLabel).toBe('deliberation');
  });
});

describe('Telemetry Affect & NDJSON Parsers', () => {
  it('extracts Affect KG drives, curiosities, and feels cleanly', () => {
    const snap = parseAffectTriples([
      { predicate: 'drive_curiosity', object: '0.72' },
      { predicate: 'drive_coherence', object: '0.94' },
      { predicate: 'curious_about', object: 'shader_morphing' },
      { predicate: 'feels', object: 'serene' },
    ]);
    expect(snap.drives.curiosity).toBeCloseTo(0.72);
    expect(snap.drives.coherence).toBeCloseTo(0.94);
    expect(snap.curious_about).toContain('shader_morphing');
    expect(snap.feels).toContain('serene');
  });

  it('parses valid NDJSON chat chunks and ignores empty/malformed lines', () => {
    expect(parseNdjsonChunk('')).toBeNull();
    expect(parseNdjsonChunk('not-json')).toBeNull();
    expect(parseNdjsonChunk('{"type":"token","value":"Hello"}')).toEqual({ type: 'token', value: 'Hello' });
    expect(parseNdjsonChunk('{"type":"reply_done"}')).toEqual({ type: 'reply_done' });
  });
});
