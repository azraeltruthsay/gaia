import type { OrbStyleId, VisualIntensity } from './layoutStore';

export type ConcreteOrbStyle = Exclude<OrbStyleId, 'auto'>;

export type GaiaActivity =
  | 'idle'
  | 'sleeping'
  | 'waking'
  | 'listening'
  | 'thinking'
  | 'speaking'
  | 'working'
  | 'meditating'
  | 'alerting';

export interface ExpressionInputs {
  lifecycleState: string;
  /** Cognitive sleep cycle from /api/hooks/sleep/status: active | drowsy | asleep */
  sleepState?: string;
  transitioning: boolean;
  audioState: string;
  audioMuted: boolean;
  inThink: boolean;
  isGenerating: boolean;
  activeRole: 'core' | 'prime' | 'study' | 'idle';
  tokenVelocity: number; // tokens/sec smoothed
  activationEnergy: number; // 0..1 normalized recent SAE activation energy
  dominantRegion: string | null;
  topConceptLabel: string | null;
  /** Decayed drive levels from the Affect KG: coherence, competence, novelty, investment */
  affectDrives: Record<string, number>;
  /** Strongest current curious_about level, if any */
  affectCuriosity?: number | null;
  serenityScore: number | null;
  serenityThreshold: number | null;
  alarmCount: number;
  trainingActive: boolean;
}

export interface ExpressionState {
  activity: GaiaActivity;
  moodLabel: string;
  recommendedStyle: ConcreteOrbStyle;
  primaryHue: number;    // 0..360
  secondaryHue: number;  // 0..360
  accentHue: number;     // 0..360
  energy: number;        // 0..1
  turbulence: number;    // 0..1
  glow: number;          // 0..1
  pulseRate: number;     // Hz
  audioLevel: number;    // 0..1
  thinkDepth: number;    // 0..1
  coherence: number;     // 0..1
  curiosity: number;     // 0..1
}

export const ORB_STYLE_META: Record<
  ConcreteOrbStyle,
  { name: string; tagline: string; index: number; idealFor: string }
> = {
  liquid: {
    name: 'Liquid Aura',
    tagline: 'Organic iridescent fluid sphere',
    index: 0,
    idealFor: 'Warm conversation & idle presence',
  },
  prism: {
    name: 'Prism Halo',
    tagline: 'Luminous voice-reactive spectral rings',
    index: 1,
    idealFor: 'Speaking, listening & live cadence',
  },
  nebula: {
    name: 'Neural Nebula',
    tagline: 'Volumetric particle cloud & thought filaments',
    index: 2,
    idealFor: 'Deep focus & <think> deliberation',
  },
  lattice: {
    name: 'Crystalline Lattice',
    tagline: 'Faceted geometric polyhedron core',
    index: 3,
    idealFor: 'Code, tools & architectural precision',
  },
  corona: {
    name: 'Solar Corona',
    tagline: 'Radiant plasma & aurora filaments',
    index: 4,
    idealFor: 'High activation energy & study/training',
  },
  zen: {
    name: 'Zen Ring',
    tagline: 'Minimalist breathing light circle',
    index: 5,
    idealFor: 'Sleep, rest & calm focus',
  },
};

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

/**
 * Pure deterministic fusion function: converts live GAIA telemetry into
 * continuous expressive parameters + an automatically recommended orb-face.
 */
export function computeExpressionState(
  inputs: ExpressionInputs,
  intensity: VisualIntensity = 'balanced',
): ExpressionState {
  const lc = (inputs.lifecycleState || '').toLowerCase();
  const audio = (inputs.audioState || 'idle').toLowerCase();
  // Below GAIA's own prompt threshold (0.15) a decayed drive is noise, not a reading.
  const drive = (name: string, fallback: number) => {
    const v = inputs.affectDrives[name];
    return typeof v === 'number' && v >= 0.15 ? clamp01(v) : fallback;
  };
  const novelty = drive('novelty', 0.3);
  const curiosity = clamp01(Math.max(inputs.affectCuriosity ?? 0, novelty));
  const coherence = drive('coherence', 0.85);
  const competence = drive('competence', 0.5);
  const sleepState = (inputs.sleepState || '').toLowerCase();
  const serenityRatio =
    inputs.serenityScore != null && inputs.serenityThreshold
      ? clamp01(inputs.serenityScore / Math.max(0.1, inputs.serenityThreshold))
      : 0.85;

  // 1. Determine discrete activity state (ordered by expressiveness priority)
  let activity: GaiaActivity = 'idle';
  if (inputs.alarmCount > 0) {
    activity = 'alerting';
  } else if (inputs.trainingActive || lc === 'meditation') {
    activity = 'meditating';
  } else if (audio === 'synthesizing') {
    activity = 'speaking';
  } else if (audio === 'transcribing') {
    activity = 'listening';
  } else if (inputs.inThink) {
    activity = 'thinking';
  } else if (inputs.isGenerating) {
    activity =
      inputs.dominantRegion === 'Motor Cortex' || inputs.dominantRegion === 'Cerebellum'
        ? 'working'
        : 'speaking';
  } else if (inputs.transitioning) {
    activity = 'waking';
  } else if (lc === 'sleep' || lc === 'deep_sleep' || sleepState === 'asleep') {
    activity = 'sleeping';
  } else if (lc === 'listening') {
    activity = 'listening';
  }

  // 2. Choose recommended orb-face based on activity + dominant brain region + drives
  let recommendedStyle: ConcreteOrbStyle = 'liquid';
  let moodLabel = 'Present & Calm';

  switch (activity) {
    case 'sleeping':
      recommendedStyle = 'zen';
      moodLabel = lc === 'deep_sleep' ? 'Deep Rest' : sleepState === 'asleep' ? 'Asleep' : 'Resting';
      break;
    case 'waking':
      recommendedStyle = 'prism';
      moodLabel = 'Shifting Gears';
      break;
    case 'listening':
      recommendedStyle = 'prism';
      moodLabel = audio === 'transcribing' ? 'Listening Closely' : 'Attentive';
      break;
    case 'thinking':
      recommendedStyle = 'nebula';
      moodLabel = inputs.activeRole === 'prime' ? 'Deep Deliberation' : 'Contemplating';
      break;
    case 'working':
      recommendedStyle = 'lattice';
      moodLabel = 'Engineering & Tools';
      break;
    case 'speaking':
      recommendedStyle = audio === 'synthesizing' || inputs.tokenVelocity > 15 ? 'prism' : 'liquid';
      moodLabel = audio === 'synthesizing' ? 'Speaking Aloud' : 'Articulating';
      break;
    case 'meditating':
      recommendedStyle = 'corona';
      moodLabel = inputs.trainingActive ? 'Learning & Adapting' : 'Meditating';
      break;
    case 'alerting':
      recommendedStyle = 'corona';
      moodLabel = `Alert (${inputs.alarmCount})`;
      break;
    default:
      if (curiosity > 0.65) {
        recommendedStyle = 'nebula';
        moodLabel = 'Curious & Exploring';
      } else if (sleepState === 'drowsy' || lc === 'parked') {
        recommendedStyle = 'zen';
        moodLabel = sleepState === 'drowsy' ? 'Drowsy' : 'Parked & Quiet';
      } else if (lc === 'focusing') {
        recommendedStyle = 'lattice';
        moodLabel = 'Focused (Prime)';
      } else if (inputs.activationEnergy > 0.65) {
        recommendedStyle = 'corona';
        moodLabel = 'Energetic';
      } else {
        recommendedStyle = 'liquid';
        moodLabel = serenityRatio > 0.75 ? 'Serene & Present' : 'Reflective';
      }
      break;
  }

  // 3. Hue palette driven by active tier, activity, and dominant region
  let primaryHue = 198;   // Cyan (Core)
  let secondaryHue = 276; // Amethyst (Prime)
  let accentHue = 165;    // Mint/Teal

  if (inputs.activeRole === 'prime' || lc === 'focusing') {
    primaryHue = 274;
    secondaryHue = 205;
    accentHue = 315;
  }
  if (activity === 'meditating') {
    primaryHue = 42;
    secondaryHue = 28;
    accentHue = 280;
  } else if (activity === 'alerting') {
    primaryHue = 350;
    secondaryHue = 28;
    accentHue = 48;
  } else if (activity === 'sleeping') {
    primaryHue = 225;
    secondaryHue = 258;
    accentHue = 195;
  } else if (activity === 'listening') {
    primaryHue = 186;
    secondaryHue = 158;
    accentHue = 212;
  } else if (inputs.dominantRegion === 'Orbitofrontal' || inputs.dominantRegion === 'Temporal') {
    secondaryHue = 328; // warm magenta-rose tint
  } else if (inputs.dominantRegion === 'Motor Cortex') {
    accentHue = 148; // emerald tech tint
  }

  // 4. Continuous energy, turbulence, glow, pulse rate
  const intensityScale = intensity === 'zen' ? 0.52 : intensity === 'radiant' ? 1.32 : 1.0;
  const velNorm = clamp01(inputs.tokenVelocity / 65);
  const baseEnergy =
    activity === 'sleeping'
      ? 0.14
      : activity === 'idle'
        ? 0.28 + inputs.activationEnergy * 0.35 + curiosity * 0.12
        : activity === 'thinking'
          ? 0.58 + inputs.activationEnergy * 0.3 + velNorm * 0.12
          : activity === 'speaking' || activity === 'working'
            ? 0.65 + velNorm * 0.25 + inputs.activationEnergy * 0.15
            : activity === 'listening'
              ? 0.52 + inputs.activationEnergy * 0.2
              : activity === 'meditating'
                ? 0.72
                : 0.85;

  const energy = clamp01(baseEnergy * intensityScale);
  const turbulence = clamp01(
    (activity === 'sleeping'
      ? 0.12
      : 0.24 + inputs.activationEnergy * 0.45 + (1 - coherence) * 0.22 + competence * 0.12 + velNorm * 0.22) *
      intensityScale,
  );
  const glow = clamp01((activity === 'sleeping' ? 0.28 : 0.5 + energy * 0.48) * intensityScale);
  const pulseRate =
    activity === 'sleeping'
      ? 0.25
      : activity === 'thinking'
        ? 0.85 + velNorm * 0.5
        : activity === 'speaking'
          ? 1.35 + velNorm * 1.1
          : activity === 'listening'
            ? 1.05
            : activity === 'alerting'
              ? 2.1
              : 0.55;

  const audioLevel =
    audio === 'synthesizing'
      ? 0.85
      : audio === 'transcribing'
        ? 0.65
        : inputs.isGenerating
          ? 0.35 + velNorm * 0.55
          : 0.08;

  return {
    activity,
    moodLabel,
    recommendedStyle,
    primaryHue,
    secondaryHue,
    accentHue,
    energy,
    turbulence,
    glow,
    pulseRate,
    audioLevel: inputs.audioMuted ? 0.04 : clamp01(audioLevel),
    thinkDepth: inputs.inThink ? 1.0 : 0.0,
    coherence,
    curiosity,
  };
}
