import { featureLevel } from '@/lib/activationScale';
import React, { useEffect, useRef, useState } from 'react';
import { Brain, ExternalLink, Layers, Maximize2, Minimize2, Pause, Play, RotateCcw } from 'lucide-react';
import { api } from '@/lib/api';
import { openSecondaryWindow } from '@/lib/windows';
import { useLayoutStore } from '@/stores/layoutStore';
import { subscribeActivations, useTelemetryStore } from '@/stores/telemetryStore';
import {
  BRAIN_VIEWBOX,
  CONCEPT_PALETTE,
  CONSCIOUSNESS_BRIGHTNESS,
  DEFAULT_BRAIN_REGIONS,
  generateNeuronBundles,
  mapFeatureToNeuron,
  mapSynapseGraphToEdges,
  TIER_COLORS,
  type BrainRegion,
  type NeuronBundle,
  type StructuralSynapseEdge,
} from './brainGeometry';

interface ActiveNeuronState {
  label: string;
  /** raw SAE strength, shown in the inspector */
  strength: number;
  /** strength against this tier's recent peaks, 0..1, used for drawing */
  level: number;
  layer: number;
  featureIdx: number;
  tier: 'core' | 'prime' | 'study';
  timestamp: number;
  color: string;
}

interface DynamicSynapse {
  id: string;
  pairKey: string;
  x: number;
  y: number;
  strength: number;
  neuronA: number;
  neuronB: number;
  tier: 'core' | 'prime';
  coCount: number;
  lastActive: number;
}

interface PathwayArc {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  kind: 'depth' | 'coactive';
  strength: number;
  color: string;
  timestamp: number;
}

interface InspectedItem {
  kind: 'neuron' | 'synapse' | 'region';
  title: string;
  tier: string;
  subtitle: string;
  strength?: number;
  coCount?: number;
  domains?: string[];
  features?: Array<{ index: number; label: string; strength?: number }>;
}

const conceptColorCache = new Map<string, string>();
function getConceptColor(label: string): string | null {
  if (!label || label.startsWith('neuron_') || label.startsWith('feature_')) return null;
  let c = conceptColorCache.get(label);
  if (!c) {
    c = CONCEPT_PALETTE[conceptColorCache.size % CONCEPT_PALETTE.length];
    conceptColorCache.set(label, c);
  }
  return c;
}

/** level: strength relative to the tier's recent peaks (see lib/activationScale), 0..1 */
function strengthColor(level: number): string {
  if (level < 0.45) return '#38bdf8';
  if (level < 0.8) return '#fbbf24';
  return '#f43f5e';
}

interface NeuralBrainMapProps {
  expanded?: boolean;
  standalone?: boolean;
  onToggleExpand?: () => void;
}

export const NeuralBrainMap: React.FC<NeuralBrainMapProps> = ({
  expanded = false,
  standalone = false,
  onToggleExpand,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [live, setLive] = useState(true);
  const [showStructural, setShowStructural] = useState(true);
  const [showRegions, setShowRegions] = useState(true);
  const [showPathways, setShowPathways] = useState(true);
  const [layerMenuOpen, setLayerMenuOpen] = useState(false);
  const [synapseCount, setSynapseCount] = useState(0);
  const [activeConcepts, setActiveConcepts] = useState<Array<{ label: string; color: string; strength: number }>>([]);
  const [inspected, setInspected] = useState<InspectedItem | null>(null);

  const consciousness = useTelemetryStore((s) => s.consciousness);
  const intensity = useLayoutStore((s) => s.intensity);
  const theme = useLayoutStore((s) => s.theme);

  // Mutable 60fps simulation refs (zero React re-renders per token)
  const simRef = useRef({
    regions: DEFAULT_BRAIN_REGIONS as BrainRegion[],
    neurons: generateNeuronBundles(DEFAULT_BRAIN_REGIONS) as NeuronBundle[],
    structuralEdges: [] as StructuralSynapseEdge[],
    featureLabels: { core: {} as Record<string, string>, prime: {} as Record<string, string> },
    activeNeurons: new Map<number, ActiveNeuronState>(),
    cooccurrence: new Map<string, number>(),
    dynamicSynapses: [] as DynamicSynapse[],
    pathways: [] as PathwayArc[],
    brainImg: null as HTMLImageElement | null,
    brainImgLoaded: false,
    hasSeenActivity: false,
    // View transform (zoom + pan in viewBox space)
    zoom: 1,
    panX: 0,
    panY: 0,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
    live: true,
    showStructural: true,
    showRegions: true,
    showPathways: true,
    consciousness: {} as Record<string, { actual?: string }>,
    intensity: 'radiant' as string,
    lightTheme: false,
  });

  simRef.current.live = live;
  simRef.current.showStructural = showStructural;
  simRef.current.showRegions = showRegions;
  simRef.current.showPathways = showPathways;
  simRef.current.consciousness = consciousness;
  simRef.current.intensity = intensity;
  simRef.current.lightTheme = theme === 'light';

  // Load anatomical brain SVG, hybrid region atlas, per-tier SAE labels, and real synapse graphs
  useEffect(() => {
    let cancelled = false;

    const img = new Image();
    img.onload = () => {
      if (!cancelled) {
        simRef.current.brainImg = img;
        simRef.current.brainImgLoaded = true;
      }
    };
    img.src = '/static/brain.svg';

    void (async () => {
      let regions = DEFAULT_BRAIN_REGIONS;
      try {
        const atlas = await api.getBrainRegionAtlas();
        if (!cancelled && atlas.regions?.length) {
          regions = atlas.regions.map((r) => ({
            id: r.id,
            name: r.name,
            tier: r.tier,
            tiers: r.tiers || [r.tier],
            function: r.function || '',
            cx: r.cx,
            cy: r.cy,
            rx: r.rx,
            ry: r.ry,
            domains: r.domains || [],
            layerRange: r.layerRange || [0, 0],
            layerRanges: r.layerRanges,
            features: r.features || [],
          }));
        }
      } catch {
        // keep fallback regions
      }

      if (cancelled) return;
      const neurons = generateNeuronBundles(regions);
      simRef.current.regions = regions;
      simRef.current.neurons = neurons;

      // Load per-tier SAE labels & structural synapse_graph.json in parallel
      const [coreAtlas, primeAtlas, coreGraph, primeGraph] = await Promise.all([
        api.getActivationAtlas('core').catch(() => null),
        api.getActivationAtlas('prime').catch(() => null),
        api.getSynapseGraph('core').catch(() => null),
        api.getSynapseGraph('prime').catch(() => null),
      ]);

      if (cancelled) return;
      const extractFlat = (a: typeof coreAtlas) => {
        const flat: Record<string, string> = { ...(a?.labels || {}) };
        if (a?.layers) {
          for (const L of Object.keys(a.layers)) {
            Object.assign(flat, a.layers[L]?.features || {});
          }
        }
        return flat;
      };
      simRef.current.featureLabels = {
        core: extractFlat(coreAtlas),
        prime: extractFlat(primeAtlas),
      };

      const edges: StructuralSynapseEdge[] = [
        ...(coreGraph && !coreGraph.error ? mapSynapseGraphToEdges('core', coreGraph, neurons, 55) : []),
        ...(primeGraph && !primeGraph.error ? mapSynapseGraphToEdges('prime', primeGraph, neurons, 55) : []),
      ];
      simRef.current.structuralEdges = edges;
      setSynapseCount(edges.length);
    })();

    return () => {
      cancelled = true;
    };
  }, []);

  // Subscribe to live per-token activations from the multiplexed Telemetry Hub
  useEffect(() => {
    let lastLegendPush = 0;

    return subscribeActivations((rec) => {
      const sim = simRef.current;
      if (!sim.live || !Array.isArray(rec.features)) return;

      const tier: 'core' | 'prime' = rec.tier === 'prime' ? 'prime' : 'core';
      const now = Date.now();
      sim.hasSeenActivity = true;

      const frameActiveIds: number[] = [];
      const frameByRegion = new Map<string, { id: number; str: number }>();
      const frameByFeature = new Map<number, Array<{ id: number; layer: number; str: number }>>();

      for (const feat of rec.features) {
        const label =
          feat.label ||
          sim.featureLabels[tier]?.[String(feat.idx)] ||
          `feature_${feat.idx}`;
        const neuron = mapFeatureToNeuron(sim.neurons, tier, feat.layer ?? 0, feat.idx);
        if (!neuron) continue;

        const level = featureLevel(rec.tier, feat.strength);
        const color = getConceptColor(label) || strengthColor(level);
        frameActiveIds.push(neuron.id);
        sim.activeNeurons.set(neuron.id, {
          label,
          strength: feat.strength,
          level,
          layer: feat.layer ?? 0,
          featureIdx: feat.idx,
          tier,
          timestamp: now,
          color,
        });

        const prevReg = frameByRegion.get(neuron.region);
        if (!prevReg || level > prevReg.str) {
          frameByRegion.set(neuron.region, { id: neuron.id, str: level });
        }

        const list = frameByFeature.get(feat.idx) || [];
        list.push({ id: neuron.id, layer: feat.layer ?? 0, str: level });
        frameByFeature.set(feat.idx, list);
      }

      // Temporal co-occurrence for dynamic synapses
      const uniqueIds = Array.from(new Set(frameActiveIds));
      for (let i = 0; i < uniqueIds.length; i++) {
        for (let j = i + 1; j < uniqueIds.length; j++) {
          const a = Math.min(uniqueIds[i], uniqueIds[j]);
          const b = Math.max(uniqueIds[i], uniqueIds[j]);
          const key = `${a}-${b}`;
          const count = (sim.cooccurrence.get(key) || 0) + 1;
          sim.cooccurrence.set(key, count);
          if (count >= 3) {
            const nA = sim.neurons[a];
            const nB = sim.neurons[b];
            if (nA && nB) {
              const existing = sim.dynamicSynapses.find((s) => s.pairKey === key);
              if (existing) {
                existing.strength = Math.min(1, count / 15);
                existing.coCount = count;
                existing.lastActive = now;
              } else if (sim.dynamicSynapses.length < 40) {
                sim.dynamicSynapses.push({
                  id: `syn-${key}`,
                  pairKey: key,
                  x: (nA.synX + nB.synX) / 2,
                  y: (nA.synY + nB.synY) / 2,
                  strength: Math.min(1, count / 15),
                  neuronA: a,
                  neuronB: b,
                  tier: nA.tier,
                  coCount: count,
                  lastActive: now,
                });
              }
            }
          }
        }
      }
      if (sim.cooccurrence.size > 450) {
        for (const [k, v] of sim.cooccurrence) {
          if (v <= 1) sim.cooccurrence.delete(k);
          else sim.cooccurrence.set(k, Math.floor(v * 0.8));
        }
      }

      // Cross-layer depth pathways & inter-region co-activation arcs
      for (const [, entries] of frameByFeature) {
        if (entries.length < 2) continue;
        entries.sort((a, b) => a.layer - b.layer);
        for (let i = 0; i < entries.length - 1; i++) {
          const nA = sim.neurons[entries[i].id];
          const nB = sim.neurons[entries[i + 1].id];
          if (nA && nB && nA.id !== nB.id) {
            sim.pathways.push({
              x1: nA.x,
              y1: nA.y,
              x2: nB.x,
              y2: nB.y,
              kind: 'depth',
              strength: (entries[i].str + entries[i + 1].str) / 2,
              color: strengthColor((entries[i].str + entries[i + 1].str) / 2),
              timestamp: now,
            });
          }
        }
      }

      const regEntries = Array.from(frameByRegion.values());
      for (let i = 0; i < regEntries.length; i++) {
        for (let j = i + 1; j < regEntries.length; j++) {
          const nA = sim.neurons[regEntries[i].id];
          const nB = sim.neurons[regEntries[j].id];
          if (nA && nB) {
            sim.pathways.push({
              x1: nA.x,
              y1: nA.y,
              x2: nB.x,
              y2: nB.y,
              kind: 'coactive',
              strength: (regEntries[i].str + regEntries[j].str) / 2,
              color: TIER_COLORS[tier],
              timestamp: now,
            });
          }
        }
      }
      if (sim.pathways.length > 90) {
        sim.pathways.splice(0, sim.pathways.length - 90);
      }

      // Update dynamic concept legend at ~4 Hz
      if (now - lastLegendPush > 250) {
        lastLegendPush = now;
        const map = new Map<string, { label: string; color: string; strength: number }>();
        for (const [, info] of sim.activeNeurons) {
          if (now - info.timestamp > 3200) continue;
          const col = getConceptColor(info.label);
          if (!col) continue;
          const prev = map.get(info.label);
          if (!prev || info.strength > prev.strength) {
            map.set(info.label, { label: info.label, color: col, strength: info.strength });
          }
        }
        setActiveConcepts(
          Array.from(map.values())
            .sort((a, b) => b.strength - a.strength)
            .slice(0, 8),
        );
      }
    });
  }, []);

  // 60fps Canvas render loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let disposed = false;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(120, Math.floor(rect.width * dpr));
      const h = Math.max(120, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
    };

    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();

    const draw = () => {
      if (disposed) return;
      rafId = requestAnimationFrame(draw);
      if (document.hidden) return;

      const sim = simRef.current;
      const now = Date.now();
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      // Compute uniform fit transform from 280x225 viewBox into canvas
      const baseScale = Math.min(w / BRAIN_VIEWBOX.w, h / BRAIN_VIEWBOX.h);
      const scale = baseScale * sim.zoom;
      const offsetX = (w - BRAIN_VIEWBOX.w * scale) / 2 + sim.panX * scale;
      const offsetY = (h - BRAIN_VIEWBOX.h * scale) / 2 + sim.panY * scale;

      ctx.save();
      ctx.translate(offsetX, offsetY);
      ctx.scale(scale, scale);

      // 1. Anatomical brain SVG backdrop
      if (sim.brainImg && sim.brainImgLoaded) {
        ctx.save();
        ctx.globalAlpha = sim.lightTheme ? 0.28 : 0.24;
        if (!sim.lightTheme) ctx.filter = 'invert(0.85) hue-rotate(180deg) brightness(0.95)';
        ctx.drawImage(sim.brainImg, 0, BRAIN_VIEWBOX.imgY, BRAIN_VIEWBOX.w, BRAIN_VIEWBOX.w * BRAIN_VIEWBOX.imgAspect);
        ctx.restore();
      }

      // Compute per-region live heat for subtle region glow
      const regionHeat = new Map<string, number>();
      for (const [nid, act] of sim.activeNeurons) {
        const age = now - act.timestamp;
        if (age > 3200) {
          sim.activeNeurons.delete(nid);
          continue;
        }
        const n = sim.neurons[nid];
        if (!n) continue;
        const decay = 1 - age / 3200;
        regionHeat.set(n.region, Math.max(regionHeat.get(n.region) || 0, decay));
      }

      // 2. Anatomical Region ellipses
      if (sim.showRegions) {
        for (const r of sim.regions) {
          const col = TIER_COLORS[r.tier] || TIER_COLORS.core;
          const heat = regionHeat.get(r.name) || 0;
          ctx.save();
          ctx.beginPath();
          ctx.ellipse(r.cx, r.cy, r.rx, r.ry, 0, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.globalAlpha = 0.045 + heat * 0.16;
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 0.45 + heat * 0.6;
          ctx.globalAlpha = 0.2 + heat * 0.55;
          ctx.stroke();
          ctx.restore();
        }
      }

      // 3. Structural Synapse Graph backbone (/api/activations/synapse_graph)
      if (sim.showStructural && sim.structuralEdges.length > 0) {
        for (const e of sim.structuralEdges) {
          const srcHeat = regionHeat.get(e.srcRegion) || 0;
          const dstHeat = regionHeat.get(e.dstRegion) || 0;
          const boost = Math.max(srcHeat, dstHeat);
          ctx.save();
          ctx.beginPath();
          const mx = (e.x1 + e.x2) / 2;
          const my = (e.y1 + e.y2) / 2;
          const cpx = mx - (e.y2 - e.y1) * 0.14;
          const cpy = my + (e.x2 - e.x1) * 0.14;
          ctx.moveTo(e.x1, e.y1);
          ctx.quadraticCurveTo(cpx, cpy, e.x2, e.y2);
          ctx.strokeStyle =
            e.kind === 'causal'
              ? e.polarity < 0
                ? '#f43f5e'
                : '#fbbf24'
              : TIER_COLORS[e.tier];
          if (e.kind === 'coactivation') ctx.setLineDash([2, 2.5]);
          ctx.lineWidth = 0.35 + boost * 0.75;
          ctx.globalAlpha = 0.07 + boost * 0.38;
          ctx.stroke();
          ctx.restore();
        }
      }

      // 4. Live Depth & Co-activation Pathway Arcs
      if (sim.showPathways) {
        sim.pathways = sim.pathways.filter((p) => now - p.timestamp < 2400);
        for (const p of sim.pathways) {
          const decay = 1 - (now - p.timestamp) / 2400;
          const mx = (p.x1 + p.x2) / 2;
          const my = (p.y1 + p.y2) / 2;
          const curv = p.kind === 'depth' ? 0.28 : 0.15;
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(p.x1, p.y1);
          ctx.quadraticCurveTo(mx - (p.y2 - p.y1) * curv, my + (p.x2 - p.x1) * curv, p.x2, p.y2);
          ctx.strokeStyle = p.color;
          if (p.kind === 'coactive') ctx.setLineDash([3, 3]);
          ctx.lineWidth = p.kind === 'depth' ? 1.15 : 0.65;
          ctx.globalAlpha = (p.kind === 'depth' ? 0.58 : 0.28) * decay;
          ctx.stroke();
          ctx.restore();
        }
      }

      // 5. Neurons (idle soma + active lightning impulse + traveling spark + arrowhead)
      const glowMult = sim.intensity === 'zen' ? 0.4 : sim.intensity === 'radiant' ? 1.35 : 1.0;

      for (const n of sim.neurons) {
        const act = sim.activeNeurons.get(n.id);
        const tierColor = TIER_COLORS[n.tier];
        const cState = sim.consciousness[n.tier]?.actual || 'conscious';
        const cBright = CONSCIOUSNESS_BRIGHTNESS[cState] ?? 0.4;

        if (!act) {
          // Faint resting soma + axon hint
          ctx.save();
          ctx.beginPath();
          ctx.arc(n.x1, n.y1, 1.4, 0, Math.PI * 2);
          ctx.fillStyle = tierColor;
          ctx.globalAlpha = 0.18 * cBright;
          ctx.fill();
          ctx.restore();
          continue;
        }

        const age = now - act.timestamp;
        const decay = Math.max(0, 1 - age / 3200);
        const travel = Math.min(1, age / 420); // 420ms signal pulse propagation

        ctx.save();
        if (glowMult > 0.6 && decay > 0.25) {
          ctx.shadowColor = act.color;
          ctx.shadowBlur = 7 * decay * glowMult;
        }

        // Lightning axon path (drawn progressively up to `travel`)
        ctx.beginPath();
        const pts = n.points;
        const maxIdx = Math.max(1, Math.floor(travel * (pts.length - 1)));
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i <= maxIdx; i++) {
          ctx.lineTo(pts[i][0], pts[i][1]);
        }
        ctx.strokeStyle = act.color;
        ctx.lineWidth = 0.9 + act.level * 1.4;
        ctx.globalAlpha = (0.15 + 0.78 * decay) * cBright;
        ctx.stroke();

        // Soma dot
        ctx.beginPath();
        ctx.arc(n.x1, n.y1, 1.8 + 1.4 * decay, 0, Math.PI * 2);
        ctx.fillStyle = act.color;
        ctx.globalAlpha = 0.92 * decay * cBright;
        ctx.fill();

        // Traveling action-potential spark
        if (travel < 1) {
          const sparkPt = pts[maxIdx] || pts[pts.length - 1];
          ctx.beginPath();
          ctx.arc(sparkPt[0], sparkPt[1], 2.0, 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.globalAlpha = 0.95 * cBright;
          ctx.fill();
        } else {
          // End arrowhead when signal arrives
          const size = 2.6;
          const a = n.angle;
          ctx.beginPath();
          ctx.moveTo(n.x2, n.y2);
          ctx.lineTo(n.x2 - Math.cos(a - 0.5) * size, n.y2 - Math.sin(a - 0.5) * size);
          ctx.lineTo(n.x2 - Math.cos(a + 0.5) * size, n.y2 - Math.sin(a + 0.5) * size);
          ctx.closePath();
          ctx.fillStyle = act.color;
          ctx.globalAlpha = 0.85 * decay * cBright;
          ctx.fill();
        }
        ctx.restore();
      }

      // 6. Dynamic co-firing synapse nodes
      sim.dynamicSynapses = sim.dynamicSynapses.filter((s) => now - s.lastActive < 10_000);
      for (const s of sim.dynamicSynapses) {
        const fade = Math.max(0.15, 1 - (now - s.lastActive) / 10_000);
        ctx.save();
        ctx.beginPath();
        ctx.arc(s.x, s.y, 1.8 + s.strength * 2.4, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.shadowColor = TIER_COLORS[s.tier];
        ctx.shadowBlur = 5 * glowMult;
        ctx.globalAlpha = (0.3 + s.strength * 0.55) * fade;
        ctx.fill();
        ctx.restore();
      }

      // Waiting label when idle
      if (!sim.hasSeenActivity) {
        ctx.save();
        ctx.font = '9px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillStyle = sim.lightTheme ? '#64748b' : '#7b8db0';
        ctx.globalAlpha = 0.65;
        ctx.fillText('Listening for neural activations…', 140, 118);
        ctx.restore();
      }

      ctx.restore();
    };

    rafId = requestAnimationFrame(draw);
    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  // Convert pointer event into 280x225 viewBox coordinates for hover hit-testing
  const pointerToViewBox = (e: React.MouseEvent<HTMLCanvasElement>): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const dpr = canvas.width / Math.max(1, rect.width);
    const cx = (e.clientX - rect.left) * dpr;
    const cy = (e.clientY - rect.top) * dpr;
    const sim = simRef.current;
    const baseScale = Math.min(canvas.width / BRAIN_VIEWBOX.w, canvas.height / BRAIN_VIEWBOX.h);
    const scale = baseScale * sim.zoom;
    const offsetX = (canvas.width - BRAIN_VIEWBOX.w * scale) / 2 + sim.panX * scale;
    const offsetY = (canvas.height - BRAIN_VIEWBOX.h * scale) / 2 + sim.panY * scale;
    return [(cx - offsetX) / scale, (cy - offsetY) / scale];
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const sim = simRef.current;
    if (sim.dragging) {
      const dx = (e.clientX - sim.dragStartX) / Math.max(0.5, sim.zoom * 1.4);
      const dy = (e.clientY - sim.dragStartY) / Math.max(0.5, sim.zoom * 1.4);
      sim.panX += dx;
      sim.panY += dy;
      sim.dragStartX = e.clientX;
      sim.dragStartY = e.clientY;
      return;
    }

    const pt = pointerToViewBox(e);
    if (!pt) return;
    const [vx, vy] = pt;

    // 1. Dynamic synapse hit test
    for (const s of sim.dynamicSynapses) {
      if (Math.hypot(vx - s.x, vy - s.y) < 6) {
        const a = sim.activeNeurons.get(s.neuronA);
        const b = sim.activeNeurons.get(s.neuronB);
        setInspected({
          kind: 'synapse',
          title: `${a?.label || `neuron_${s.neuronA}`} ↔ ${b?.label || `neuron_${s.neuronB}`}`,
          tier: s.tier.toUpperCase(),
          subtitle: 'Functional co-activation synapse',
          strength: s.strength,
          coCount: s.coCount,
        });
        return;
      }
    }

    // 2. Active/idle neuron soma hit test
    for (const n of sim.neurons) {
      if (Math.hypot(vx - n.x1, vy - n.y1) < 5.5) {
        const act = sim.activeNeurons.get(n.id);
        setInspected({
          kind: 'neuron',
          title: act ? act.label : `neuron_${n.id}`,
          tier: n.tier.toUpperCase(),
          subtitle: `${n.region}${act ? ` · Layer ${act.layer}` : ` · L${n.layerRange[0]}–${n.layerRange[1]}`}`,
          strength: act?.strength ?? 0,
        });
        return;
      }
    }

    // 3. Anatomical region ellipse hit test
    for (const r of sim.regions) {
      const norm = ((vx - r.cx) / Math.max(1, r.rx)) ** 2 + ((vy - r.cy) / Math.max(1, r.ry)) ** 2;
      if (norm <= 1) {
        setInspected({
          kind: 'region',
          title: r.name,
          tier: (r.tiers || [r.tier]).join(' + ').toUpperCase(),
          subtitle: r.function,
          domains: r.domains,
          features: r.features.slice(0, 4),
        });
        return;
      }
    }

    setInspected(null);
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const sim = simRef.current;
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    sim.zoom = Math.max(0.6, Math.min(5, sim.zoom * factor));
  };

  const resetView = () => {
    simRef.current.zoom = 1;
    simRef.current.panX = 0;
    simRef.current.panY = 0;
  };

  const canvasHeight = standalone ? 'flex-1 min-h-[360px]' : expanded ? 'h-[420px]' : 'h-[215px]';

  return (
    <div className={`flex flex-col ${standalone ? 'h-full' : ''}`}>
      {/* Header */}
      <div className="flex items-center justify-between px-3 py-1.5 text-xs">
        <div className="flex items-center gap-1.5">
          <Brain className="w-3.5 h-3.5" style={{ color: 'var(--accent-core)' }} />
          <span className="font-semibold tracking-wide uppercase text-[10px]" style={{ color: 'var(--text-secondary)' }}>
            Neural Map
          </span>
          {synapseCount > 0 && (
            <span className="text-[9px] px-1.5 py-0.5 rounded-full" style={{ background: 'var(--bg-input)', color: 'var(--text-muted)' }}>
              {synapseCount} synapses
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setLayerMenuOpen((v) => !v)}
            className="p-1 rounded hover:bg-white/10 cursor-pointer"
            style={{ color: layerMenuOpen ? 'var(--accent-core)' : 'var(--text-muted)' }}
            title="Toggle neural layers"
          >
            <Layers className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={resetView}
            className="p-1 rounded hover:bg-white/10 cursor-pointer"
            style={{ color: 'var(--text-muted)' }}
            title="Reset zoom & pan"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={() => setLive((v) => !v)}
            className="p-1 rounded hover:bg-white/10 cursor-pointer"
            style={{ color: live ? 'var(--accent-ok)' : 'var(--text-muted)' }}
            title={live ? 'Pause live activations' : 'Resume live activations'}
          >
            {live ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </button>
          {onToggleExpand && !standalone && (
            <button
              type="button"
              onClick={onToggleExpand}
              className="p-1 rounded hover:bg-white/10 cursor-pointer"
              style={{ color: 'var(--text-muted)' }}
              title={expanded ? 'Shrink brain' : 'Expand brain'}
            >
              {expanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
            </button>
          )}
          {!standalone && (
            <button
              type="button"
              onClick={() => openSecondaryWindow('brain')}
              className="p-1 rounded hover:bg-white/10 cursor-pointer"
              style={{ color: 'var(--text-muted)' }}
              title="Pop out full neural monitor window"
            >
              <ExternalLink className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Tier legend + optional layer toggles */}
      <div className="flex items-center justify-between px-3 pb-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
        <div className="flex items-center gap-2.5">
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full inline-block" style={{ background: TIER_COLORS.core }} />Core</span>
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full inline-block" style={{ background: TIER_COLORS.prime }} />Prime</span>
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full inline-block" style={{ background: TIER_COLORS.study }} />Study</span>
          <span className="flex items-center gap-1"><span className="w-1.5 h-1.5 rounded-full inline-block bg-white" />Synapse</span>
        </div>
        <span className="text-[9px] opacity-60">scroll zoom · drag pan</span>
      </div>

      {layerMenuOpen && (
        <div
          className="mx-3 mb-1.5 px-2.5 py-1.5 rounded-lg flex flex-wrap gap-3 text-[10px]"
          style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}
        >
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={showRegions} onChange={(e) => setShowRegions(e.target.checked)} />
            Regions
          </label>
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={showStructural} onChange={(e) => setShowStructural(e.target.checked)} />
            Synapse Graph
          </label>
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={showPathways} onChange={(e) => setShowPathways(e.target.checked)} />
            Pathways
          </label>
        </div>
      )}

      {/* Dynamic active concepts strip */}
      {activeConcepts.length > 0 && (
        <div className="flex flex-wrap gap-1 px-3 pb-1">
          {activeConcepts.map((c) => (
            <span
              key={c.label}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[9px] font-medium"
              style={{ border: `1px solid ${c.color}`, color: c.color }}
            >
              <span className="w-1.5 h-1.5 rounded-full" style={{ background: c.color }} />
              {c.label}
            </span>
          ))}
        </div>
      )}

      {/* Hardware-accelerated Canvas */}
      <div className={`relative w-full ${canvasHeight} overflow-hidden`}>
        <canvas
          ref={canvasRef}
          className="w-full h-full block cursor-grab active:cursor-grabbing"
          onWheel={handleWheel}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => {
            simRef.current.dragging = false;
            setInspected(null);
          }}
          onMouseDown={(e) => {
            simRef.current.dragging = true;
            simRef.current.dragStartX = e.clientX;
            simRef.current.dragStartY = e.clientY;
          }}
          onMouseUp={() => {
            simRef.current.dragging = false;
          }}
          onDoubleClick={resetView}
        />
      </div>

      {/* Fixed-height Neural Inspector (never resizes layout on hover) */}
      <div
        className="mx-2.5 mb-2 p-2 rounded-lg text-[10px] h-[78px] overflow-y-auto"
        style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}
      >
        {inspected ? (
          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <strong className="truncate text-[11px]" style={{ color: 'var(--text-primary)' }}>
                {inspected.title}
              </strong>
              <span
                className="px-1.5 py-0.5 rounded text-[9px] font-semibold shrink-0"
                style={{ background: 'var(--bg-hover)', color: 'var(--accent-core)' }}
              >
                {inspected.tier}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2" style={{ color: 'var(--text-secondary)' }}>
              <span className="truncate">{inspected.subtitle}</span>
              {inspected.strength !== undefined && (
                <span className="font-mono shrink-0" style={{ color: 'var(--accent-study)' }}>
                  str {inspected.strength.toFixed(1)}
                  {inspected.coCount ? ` · co:${inspected.coCount}` : ''}
                </span>
              )}
            </div>
            {inspected.domains && inspected.domains.length > 0 && (
              <div className="flex flex-wrap gap-1 pt-0.5">
                {inspected.domains.map((d) => (
                  <span key={d} className="px-1.5 py-0.5 rounded text-[9px]" style={{ background: 'var(--bg-hover)', color: 'var(--text-secondary)' }}>
                    {d}
                  </span>
                ))}
              </div>
            )}
            {inspected.features && inspected.features.length > 0 && (
              <div className="space-y-0.5 pt-0.5 opacity-85">
                {inspected.features.slice(0, 2).map((f) => (
                  <div key={f.index} className="flex items-center justify-between gap-2 truncate">
                    <span className="truncate">#{f.index} {f.label}</span>
                    {f.strength != null && <span className="font-mono">{Number(f.strength).toFixed(1)}</span>}
                  </div>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="h-full flex items-center justify-center text-center" style={{ color: 'var(--text-muted)' }}>
            Hover any neuron, synapse, or cortical region to inspect SAE features & signals
          </div>
        )}
      </div>
    </div>
  );
};
