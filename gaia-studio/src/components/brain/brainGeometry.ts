export interface BrainRegion {
  id?: number;
  name: string;
  tier: string;
  tiers: string[];
  function: string;
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  domains: string[];
  layerRange: [number, number];
  layerRanges?: Record<string, [number, number]>;
  features: Array<{ index: number; strength: number; label: string; layer?: number; signal?: string; tier?: string }>;
}

export interface NeuronBundle {
  id: number;
  tier: 'core' | 'prime';
  region: string;
  targetRegion: string | null;
  layerRange: [number, number];
  x: number;
  y: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  synX: number;
  synY: number;
  fiberLen: number;
  angle: number;
  points: Array<[number, number]>;
}

export interface StructuralSynapseEdge {
  id: string;
  tier: 'core' | 'prime';
  kind: 'coactivation' | 'causal';
  weight: number;
  polarity: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  srcRegion: string;
  dstRegion: string;
  srcLabel: string;
  dstLabel: string;
}

export const BRAIN_VIEWBOX = { w: 280, h: 225, imgY: 20, imgAspect: 732 / 1024 };

export const TIER_COLORS: Record<string, string> = {
  core: '#38bdf8',
  prime: '#c084fc',
  study: '#fbbf24',
};

export const CONSCIOUSNESS_BRIGHTNESS: Record<string, number> = {
  conscious: 1.0,
  subconscious: 0.42,
  unconscious: 0.14,
};

export const CONCEPT_PALETTE = [
  '#f43f5e', '#ec4899', '#a855f7', '#8b5cf6', '#6366f1',
  '#38bdf8', '#06b6d4', '#14b8a6', '#10b981', '#84cc16',
  '#eab308', '#f59e0b', '#f97316', '#ef4444', '#22d3ee',
];

export const DEFAULT_BRAIN_REGIONS: BrainRegion[] = [
  { name: 'Prefrontal', tier: 'prime', tiers: ['prime'], function: 'Executive reasoning & planning', layerRange: [27, 35], cx: 36, cy: 108, rx: 14, ry: 28, domains: ['deliberation', 'curiosity_gap'], features: [] },
  { name: 'Orbitofrontal', tier: 'prime', tiers: ['prime'], function: 'Values, safety & affect', layerRange: [18, 26], cx: 30, cy: 155, rx: 16, ry: 18, domains: ['safety', 'emotion'], features: [] },
  { name: "Broca's Area", tier: 'prime', tiers: ['prime'], function: 'Expressive synthesis & voice', layerRange: [9, 18], cx: 60, cy: 165, rx: 18, ry: 12, domains: ['creative'], features: [] },
  { name: 'Motor Cortex', tier: 'prime', tiers: ['prime'], function: 'Code & structured execution', layerRange: [0, 9], cx: 88, cy: 46, rx: 24, ry: 14, domains: ['code'], features: [] },
  { name: 'Somatosensory', tier: 'core', tiers: ['core', 'prime'], function: 'Self-concept & identity', layerRange: [0, 12], cx: 165, cy: 42, rx: 18, ry: 12, domains: ['identity_self'], features: [] },
  { name: 'Parietal', tier: 'core', tiers: ['core'], function: 'Spatial & architectural integration', layerRange: [12, 22], cx: 148, cy: 48, rx: 26, ry: 14, domains: ['architecture', 'reasoning'], features: [] },
  { name: "Wernicke's Area", tier: 'core', tiers: ['core'], function: 'Language comprehension', layerRange: [22, 32], cx: 145, cy: 155, rx: 20, ry: 12, domains: ['comprehension'], features: [] },
  { name: 'Temporal', tier: 'core', tiers: ['core'], function: 'Episodic memory & recall', layerRange: [0, 14], cx: 108, cy: 155, rx: 40, ry: 11, domains: ['memory', 'factual'], features: [] },
  { name: 'Occipital', tier: 'core', tiers: ['core'], function: 'Perception & grounding', layerRange: [26, 36], cx: 222, cy: 88, rx: 18, ry: 28, domains: ['factual'], features: [] },
  { name: 'Visual Cortex', tier: 'core', tiers: ['core'], function: 'Multimodal vision processing', layerRange: [34, 41], cx: 232, cy: 135, rx: 14, ry: 22, domains: ['vision'], features: [] },
  { name: 'Thalamus', tier: 'core', tiers: ['core'], function: 'Routing & triage relay', layerRange: [12, 24], cx: 140, cy: 120, rx: 16, ry: 14, domains: ['routing'], features: [] },
  { name: 'Cerebellum', tier: 'core', tiers: ['core'], function: 'Tool reflexes & coordination', layerRange: [24, 38], cx: 205, cy: 178, rx: 36, ry: 18, domains: ['tools'], features: [] },
  { name: 'Brain Stem', tier: 'core', tiers: ['core'], function: 'Autonomic loop & heartbeat', layerRange: [0, 10], cx: 152, cy: 192, rx: 16, ry: 20, domains: ['autonomic'], features: [] },
];

export const REGION_EDGES: Record<string, { start: Array<[number, number]>; end: Array<[number, number]> }> = {
  Prefrontal: {
    start: [[135.7, 33.0], [152.8, 34.2], [171.0, 35.6], [186.2, 40.1]],
    end: [[28.6, 77.0], [19.0, 89.6], [11.6, 104.5], [10.6, 121.3]],
  },
  'Motor Cortex': {
    start: [[135.7, 33.0], [152.8, 34.2], [171.0, 35.6], [186.2, 40.1]],
    end: [[54.7, 55.0], [39.3, 64.4], [28.6, 77.0], [19.0, 89.6]],
  },
  Temporal: {
    start: [[39.8, 170.9], [58.5, 171.2], [76.7, 175.0], [88.0, 187.4], [101.4, 194.4]],
    end: [[121.0, 191.9], [135.0, 184.3], [149.3, 176.8], [163.5, 172.7], [183.7, 170.6]],
  },
  Parietal: {
    start: [[215.9, 54.5], [201.6, 45.3], [186.2, 40.1], [171.0, 35.6]],
    end: [[152.8, 34.2], [135.7, 33.0], [119.2, 35.3], [102.5, 37.1]],
  },
  Occipital: {
    start: [[183.7, 170.6], [198.0, 165.7], [214.4, 163.3], [230.6, 161.5], [248.2, 160.5]],
    end: [[260.0, 136.1], [259.0, 119.7], [255.0, 104.5], [248.0, 91.2], [230.3, 65.3]],
  },
  Cerebellum: {
    start: [[150.7, 176.1], [154.2, 188.6], [161.8, 193.5], [174.8, 200.5], [186.5, 204.3]],
    end: [[204.7, 160.8], [219.6, 160.1], [236.5, 160.1], [243.9, 169.2], [241.7, 179.4]],
  },
  'Brain Stem': {
    start: [[141.6, 178.3], [147.4, 189.8], [157.0, 195.8]],
    end: [[165.7, 204.3], [173.8, 214.5], [184.3, 208.4]],
  },
  Orbitofrontal: {
    start: [[13.2, 137.6], [18.0, 154.1], [29.0, 165.3]],
    end: [[39.8, 170.9], [29.0, 165.3], [18.0, 154.1]],
  },
  "Broca's Area": {
    start: [[39.8, 170.9], [58.5, 171.2], [76.7, 175.0]],
    end: [[88.0, 187.4], [76.7, 175.0], [58.5, 171.2]],
  },
  Somatosensory: {
    start: [[186.2, 40.1], [171.0, 35.6], [152.8, 34.2]],
    end: [[152.8, 34.2], [148.0, 40.0], [145.0, 48.0]],
  },
  "Wernicke's Area": {
    start: [[121.0, 148.0], [135.0, 155.0], [149.3, 160.0]],
    end: [[163.5, 162.0], [149.3, 155.0], [135.0, 148.0]],
  },
  'Visual Cortex': {
    start: [[248.2, 160.5], [245.0, 148.0], [240.0, 138.0]],
    end: [[235.0, 128.0], [230.0, 140.0], [228.0, 155.0]],
  },
  Thalamus: {
    start: [[125.0, 112.0], [132.0, 118.0], [140.0, 120.0]],
    end: [[148.0, 122.0], [155.0, 118.0], [155.0, 112.0]],
  },
};

export const CAUSAL_DIRECTIONS: Record<string, string> = {
  'Brain Stem': 'Thalamus',
  Thalamus: 'Cerebellum',
  Somatosensory: 'Parietal',
  Parietal: "Wernicke's Area",
  'Motor Cortex': "Broca's Area",
  "Broca's Area": 'Orbitofrontal',
  Orbitofrontal: 'Prefrontal',
  Temporal: 'Occipital',
  Occipital: 'Visual Cortex',
  Cerebellum: 'Brain Stem',
  'Visual Cortex': 'Occipital',
};

function interpEdge(edge: Array<[number, number]>, t: number): [number, number] {
  const n = edge.length - 1;
  const idx = t * n;
  const i = Math.min(Math.floor(idx), n - 1);
  const frac = idx - i;
  return [
    edge[i][0] + (edge[i + 1][0] - edge[i][0]) * frac,
    edge[i][1] + (edge[i + 1][1] - edge[i][1]) * frac,
  ];
}

function insetPoint(x: number, y: number, refX: number, refY: number, dist: number): [number, number] {
  const dx = refX - x;
  const dy = refY - y;
  const len = Math.sqrt(dx * dx + dy * dy) || 1;
  return [x + (dx / len) * dist, y + (dy / len) * dist];
}

function buildLightningPoints(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  segments: number,
  jitter: number,
  seed: number,
): Array<[number, number]> {
  let s = seed;
  const rand = () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.sqrt(dx * dx + dy * dy) || 1;
  const perpX = -dy / len;
  const perpY = dx / len;

  const pts: Array<[number, number]> = [[x1, y1]];
  for (let i = 1; i < segments; i++) {
    const t = i / segments;
    const offset = (rand() - 0.5) * 2 * jitter;
    pts.push([x1 + dx * t + perpX * offset, y1 + dy * t + perpY * offset]);
  }
  pts.push([x2, y2]);
  return pts;
}

export function generateNeuronBundles(regions: BrainRegion[]): NeuronBundle[] {
  const regionCenters = new Map(regions.map((r) => [r.name, { cx: r.cx, cy: r.cy }]));
  const counts: Record<'core' | 'prime', number> = { core: 40, prime: 50 };
  const all: NeuronBundle[] = [];

  for (const tier of ['core', 'prime'] as const) {
    const tierRegions = regions.filter((r) => (r.tiers || [r.tier]).includes(tier));
    if (tierRegions.length === 0) continue;
    const perRegion = Math.ceil(counts[tier] / tierRegions.length);
    let seed = tier === 'core' ? 137 : 271;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    for (const region of tierRegions) {
      const edges = REGION_EDGES[region.name];
      if (!edges) continue;
      const targetName = CAUSAL_DIRECTIONS[region.name] || null;
      const target = targetName ? regionCenters.get(targetName) || null : null;

      for (let i = 0; i < perRegion; i++) {
        const t = perRegion > 1 ? i / (perRegion - 1) : 0.5;
        const tClamped = Math.max(0, Math.min(1, t + (rand() - 0.5) * 0.02));
        const [x1, y1] = interpEdge(edges.start, tClamped);
        const [sx2, sy2] = interpEdge(edges.end, tClamped);
        const [ex, ey] = insetPoint(sx2, sy2, region.cx, region.cy, 4);

        const x2 = target ? ex * 0.6 + target.cx * 0.4 : ex;
        const y2 = target ? ey * 0.6 + target.cy * 0.4 : ey - 8;
        const dx = x2 - x1;
        const dy = y2 - y1;
        const fiberLen = Math.sqrt(dx * dx + dy * dy);
        const segments = Math.max(5, Math.min(8, Math.round(fiberLen / 8)));
        const jitter = Math.max(2, fiberLen * 0.08);
        const points = buildLightningPoints(x1, y1, x2, y2, segments, jitter, seed + i * 7 + 31);

        all.push({
          id: all.length,
          tier,
          region: region.name,
          targetRegion: targetName,
          layerRange: (region.layerRanges && region.layerRanges[tier]) || region.layerRange,
          x: (x1 + x2) / 2,
          y: (y1 + y2) / 2,
          x1,
          y1,
          x2,
          y2,
          synX: sx2,
          synY: sy2,
          fiberLen,
          angle: Math.atan2(dy, dx),
          points,
        });
      }
    }
  }

  return all;
}

export function mapFeatureToNeuron(
  neurons: NeuronBundle[],
  tier: string,
  layer: number,
  idx: number,
): NeuronBundle | null {
  const tierNeurons = neurons.filter((n) => n.tier === tier);
  if (tierNeurons.length === 0) return null;
  const candidates = tierNeurons.filter((n) => layer >= n.layerRange[0] && layer <= n.layerRange[1]);
  const pool = candidates.length > 0 ? candidates : tierNeurons;
  return pool[Math.abs(idx) % pool.length];
}

export function mapSynapseGraphToEdges(
  tier: 'core' | 'prime',
  graph: {
    nodes?: Array<{ id?: string; layer: number; feature: number; region?: string; label?: string }>;
    edges?: Array<{
      source?: string;
      target?: string;
      src?: string;
      dst?: string;
      kind?: string;
      weight?: number;
      /** coactivation edges carry co-fire overlap instead of a weight */
      jaccard?: number;
      cofire?: number;
      polarity?: number | string;
    }>;
  },
  neurons: NeuronBundle[],
  maxEdges = 80,
): StructuralSynapseEdge[] {
  if (!graph.nodes?.length || !graph.edges?.length) return [];

  const nodeMap = new Map<string, { layer: number; feature: number; region?: string; label?: string }>();
  for (const n of graph.nodes) {
    const key = n.id || `${n.layer}:${n.feature}`;
    nodeMap.set(key, n);
  }

  // Causal edges carry `weight`; coactivation edges carry `jaccard`. Rank each kind
  // on its own scale and keep both, so 200 causal edges can't crowd out the
  // 2800-edge coactivation backbone (or the reverse).
  const strength = (e: (typeof graph.edges)[number]) => Math.abs(e.weight ?? e.jaccard ?? 0);
  const byStrength = (a: (typeof graph.edges)[number], b: (typeof graph.edges)[number]) => strength(b) - strength(a);
  const causal = graph.edges.filter((e) => e.kind === 'causal').sort(byStrength);
  const coact = graph.edges.filter((e) => e.kind !== 'causal').sort(byStrength);
  const causalQuota = Math.min(causal.length, Math.round(maxEdges * 0.4));
  const sorted = [...causal.slice(0, causalQuota), ...coact.slice(0, maxEdges - causalQuota)];
  const out: StructuralSynapseEdge[] = [];

  for (let i = 0; i < sorted.length; i++) {
    const e = sorted[i];
    const srcKey = e.source || e.src || '';
    const dstKey = e.target || e.dst || '';
    const nA = nodeMap.get(srcKey);
    const nB = nodeMap.get(dstKey);
    if (!nA || !nB) continue;

    const bA = mapFeatureToNeuron(neurons, tier, nA.layer, nA.feature);
    const bB = mapFeatureToNeuron(neurons, tier, nB.layer, nB.feature);
    if (!bA || !bB || bA.id === bB.id) continue;

    const pol =
      typeof e.polarity === 'number'
        ? e.polarity
        : String(e.polarity || '').toLowerCase().startsWith('inhib') || String(e.polarity) === '-'
          ? -1
          : 1;

    out.push({
      id: `${tier}_sg_${i}`,
      tier,
      kind: e.kind === 'causal' ? 'causal' : 'coactivation',
      weight: Math.min(1, strength(e) || 0.5),
      polarity: pol,
      x1: bA.x,
      y1: bA.y,
      x2: bB.x,
      y2: bB.y,
      srcRegion: nA.region || bA.region,
      dstRegion: nB.region || bB.region,
      srcLabel: nA.label || `L${nA.layer}#${nA.feature}`,
      dstLabel: nB.label || `L${nB.layer}#${nB.feature}`,
    });
  }

  return out;
}
