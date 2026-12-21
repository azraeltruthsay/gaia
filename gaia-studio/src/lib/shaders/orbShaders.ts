export const ORB_VERTEX_SHADER = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

/**
 * Unified 6-face procedural orb fragment shader.
 * Renders any of the 6 orb-faces AND smoothly cross-morphs between uStyleFrom
 * and uStyleTo via uStyleBlend on a single fullscreen quad (~minimal VRAM).
 *
 * Styles:
 *   0 = Liquid Aura        (iridescent organic fluid sphere)
 *   1 = Prism Halo         (spectral concentric voice-reactive rings)
 *   2 = Neural Nebula      (volumetric particle cloud + thought filaments)
 *   3 = Crystalline Lattice(faceted geodesic polyhedron + wireframe glow)
 *   4 = Solar Corona       (radiant plasma tendrils & aurora flares)
 *   5 = Zen Ring           (minimalist breathing light circle)
 */
export const ORB_FRAGMENT_SHADER = `
precision highp float;

varying vec2 vUv;

uniform vec2  uResolution;
uniform float uTime;
uniform float uEnergy;
uniform float uTurbulence;
uniform float uGlow;
uniform float uAudio;
uniform float uThink;
uniform float uPulseRate;
uniform float uBloom;
uniform float uLightTheme;
uniform float uStyleFrom;
uniform float uStyleTo;
uniform float uStyleBlend;
uniform vec3  uColorA;
uniform vec3  uColorB;
uniform vec3  uColorC;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p = rot * p * 2.02;
    a *= 0.5;
  }
  return v;
}

mat2 rot2(float a) {
  float c = cos(a), s = sin(a);
  return mat2(c, -s, s, c);
}

// 0: Liquid Aura — organic iridescent fluid sphere
vec4 renderLiquid(vec2 p, float r, float ang, float t) {
  float breathe = 1.0 + 0.035 * sin(t * uPulseRate * 2.2) + uAudio * 0.055 * sin(t * 9.0 + ang * 3.0);
  float wobble = (fbm(p * (2.4 + uTurbulence * 1.4) + vec2(t * 0.45, -t * 0.32)) - 0.5) * (0.14 + uTurbulence * 0.14);
  float rad = 0.54 * breathe + wobble;

  float d = r - rad;
  float mask = smoothstep(0.025, -0.02, d);

  // Pseudo-3D spherical normal with fluid swirl
  vec2 q = p / max(rad, 0.001);
  float z = sqrt(max(0.0, 1.0 - dot(q, q)));
  float swirl = fbm(q * 2.8 + vec2(t * 0.35, t * 0.25));
  float swirl2 = fbm(q * 4.2 - vec2(t * 0.28, -t * 0.4));

  vec3 baseCol = mix(uColorA, uColorB, smoothstep(0.25, 0.8, swirl));
  baseCol = mix(baseCol, uColorC, smoothstep(0.55, 0.92, swirl2) * (0.45 + 0.45 * uEnergy));

  // Iridescent Fresnel rim + specular highlight
  float fresnel = pow(1.0 - z, 2.3);
  vec3 lightDir = normalize(vec3(-0.45, 0.6, 0.7));
  vec3 norm = normalize(vec3(q.x + (swirl - 0.5) * 0.35, q.y + (swirl2 - 0.5) * 0.35, z));
  float spec = pow(max(dot(norm, lightDir), 0.0), 14.0);

  vec3 col = baseCol * (0.55 + 0.65 * z) + mix(uColorA, vec3(1.0), 0.5) * fresnel * (0.8 + uGlow * 0.7) + vec3(1.0) * spec * 0.55;
  col *= mask;

  // Soft atmospheric outer glow
  float halo = exp(-max(d, 0.0) * (5.2 - uGlow * 1.8)) * (0.35 + uGlow * 0.45);
  col += mix(uColorA, uColorB, 0.5 + 0.5 * sin(ang + t)) * halo;
  float alpha = clamp(mask + halo * 0.85, 0.0, 1.0);
  return vec4(col, alpha);
}

// 1: Prism Halo — modern voice-reactive spectral rings
vec4 renderPrism(vec2 p, float r, float ang, float t) {
  float wave1 = sin(ang * 4.0 + t * 2.6) * (0.015 + uAudio * 0.045);
  float wave2 = cos(ang * 7.0 - t * 3.8) * (0.01 + uAudio * 0.032);
  float wave3 = sin(ang * 11.0 + t * 5.1) * (uTurbulence * 0.018 + uAudio * 0.02);

  float baseR = 0.50 + 0.025 * sin(t * uPulseRate * 2.4);
  float rR = baseR + wave1 + wave2;
  float rG = baseR + wave1 * 0.85 - wave2 * 0.6 + wave3;
  float rB = baseR - wave1 * 0.7 + wave2 * 1.1 - wave3;

  float thickness = 0.016 + uEnergy * 0.014;
  float ringR = exp(-abs(r - rR) / thickness);
  float ringG = exp(-abs(r - rG) / thickness);
  float ringB = exp(-abs(r - rB) / thickness);

  // Secondary inner harmonic ring
  float innerR = baseR * 0.68 + sin(ang * 3.0 - t * 2.1) * (0.02 + uAudio * 0.04);
  float innerRing = exp(-abs(r - innerR) / (0.012 + uEnergy * 0.008)) * (0.45 + uAudio * 0.55);

  // Subtle translucent core aura
  float coreGlow = exp(-r * r * 5.5) * (0.28 + uEnergy * 0.42);

  vec3 spectral = uColorA * ringR + uColorB * ringG + uColorC * ringB;
  vec3 col = spectral * (0.85 + uGlow * 0.45)
           + mix(uColorB, uColorC, 0.5 + 0.5 * sin(ang * 2.0 + t)) * innerRing
           + mix(uColorA, uColorB, 0.5) * coreGlow;

  // Radial voice tick harmonics when speaking/listening
  float ticks = pow(max(0.0, cos(ang * 24.0 + t * 1.2)), 12.0) * exp(-abs(r - (baseR + 0.11)) / 0.025);
  col += mix(uColorA, vec3(1.0), 0.35) * ticks * (0.15 + uAudio * 0.75);

  float alpha = clamp(max(max(ringR, ringG), ringB) + innerRing * 0.7 + coreGlow * 0.7, 0.0, 1.0);
  return vec4(col, alpha);
}

// 2: Neural Nebula — volumetric particle cloud & thought filaments
vec4 renderNebula(vec2 p, float r, float ang, float t) {
  float spin = t * (0.4 + uThink * 0.65 + uEnergy * 0.35);
  vec2 rp = rot2(spin * 0.35) * p;

  // Swirling nebula filaments
  float angleTwist = ang + (1.4 + uThink * 1.4) * exp(-r * 2.0) + t * 0.5;
  vec2 q = vec2(cos(angleTwist), sin(angleTwist)) * r;
  float cloud1 = fbm(q * (3.2 + uTurbulence * 1.5) + vec2(t * 0.25, -t * 0.2));
  float cloud2 = fbm(rp * 5.0 - vec2(t * 0.3, t * 0.35));

  float radialEnv = exp(-r * r * (3.6 - uGlow * 0.9));
  float filaments = pow(smoothstep(0.32, 0.85, cloud1 * 0.65 + cloud2 * 0.45), 1.6) * radialEnv;

  vec3 col = mix(uColorB, uColorA, cloud1) * filaments * 1.45;
  col += uColorC * pow(cloud2, 2.5) * radialEnv * (0.55 + uThink * 0.7);

  // Orbiting synaptic star-particles
  float sparks = 0.0;
  for (int i = 0; i < 14; i++) {
    float fi = float(i);
    float orbitR = 0.14 + 0.44 * fract(fi * 0.371 + 0.13);
    orbitR *= mix(1.0, 0.72, uThink * 0.5); // condense during <think>
    float speed = (0.45 + fract(fi * 0.613) * 0.9) * (mod(fi, 2.0) < 0.5 ? 1.0 : -1.0);
    float a = fi * 2.39996 + t * speed * (0.8 + uEnergy * 0.8);
    vec2 pos = vec2(cos(a), sin(a)) * orbitR;
    pos.y *= 0.82 + 0.18 * sin(t * 0.6 + fi);
    float dist = length(p - pos);
    float size = 0.012 + 0.01 * sin(t * 3.0 + fi * 1.7);
    sparks += exp(-dist / size) * (0.6 + 0.4 * uGlow);
  }

  // Central bright nucleus
  float nucleus = exp(-r * r * 14.0) * (0.55 + uThink * 0.65 + uEnergy * 0.35);
  col += mix(uColorA, vec3(1.0), 0.55) * sparks * 0.65;
  col += mix(uColorB, vec3(1.0), 0.65) * nucleus;

  float alpha = clamp(filaments * 1.2 + sparks * 0.6 + nucleus, 0.0, 1.0);
  return vec4(col, alpha);
}

// 3: Crystalline Lattice — faceted geodesic polyhedron & wireframe glow
vec4 renderLattice(vec2 p, float r, float ang, float t) {
  vec2 rp = rot2(t * 0.32) * p;
  float sides = 6.0;
  float sector = TAU / sides;
  float a = mod(atan(rp.y, rp.x) + PI, sector) - sector * 0.5;
  float polyR = cos(a) * r;

  float targetR = 0.50 + 0.025 * sin(t * uPulseRate * 2.0);
  float outerEdge = exp(-abs(polyR - targetR) / (0.011 + uEnergy * 0.008));

  // Inner counter-rotating triangle/hex lattice
  vec2 rp2 = rot2(-t * 0.48) * p;
  float a2 = mod(atan(rp2.y, rp2.x) + PI, TAU / 3.0) - (TAU / 6.0);
  float triR = cos(a2) * r;
  float innerEdge = exp(-abs(triR - targetR * 0.56) / 0.010);

  // Radial crystal facet spokes
  float spoke = exp(-abs(sin(atan(rp.y, rp.x) * 3.0)) * r / 0.012) * smoothstep(targetR + 0.02, targetR - 0.02, polyR);
  float inside = smoothstep(targetR + 0.01, targetR - 0.01, polyR);

  // Faceted glass shading
  float facetId = floor((atan(rp.y, rp.x) + PI) / sector);
  float facetShade = 0.45 + 0.35 * sin(facetId * 1.9 + t * 1.1 + r * 3.0);
  vec3 glassCol = mix(uColorA, uColorB, facetShade) * inside * (0.35 + uEnergy * 0.35);

  // Vertex glints
  float verts = 0.0;
  for (int i = 0; i < 6; i++) {
    float va = float(i) * sector + t * 0.32;
    vec2 vp = vec2(cos(va), sin(va)) * (targetR / cos(sector * 0.5));
    verts += exp(-length(p - vp) / (0.022 + uEnergy * 0.012));
  }

  vec3 col = glassCol
           + mix(uColorA, vec3(1.0), 0.45) * outerEdge * (0.9 + uGlow * 0.5)
           + mix(uColorC, uColorB, 0.5) * innerEdge * (0.65 + uAudio * 0.5)
           + uColorA * spoke * 0.45
           + vec3(1.0) * verts * (0.4 + uGlow * 0.5);

  float outerHalo = exp(-max(polyR - targetR, 0.0) * 6.5) * (0.28 + uGlow * 0.35);
  col += mix(uColorA, uColorC, 0.5) * outerHalo;

  float alpha = clamp(inside * 0.72 + outerEdge + innerEdge * 0.75 + outerHalo, 0.0, 1.0);
  return vec4(col, alpha);
}

// 4: Solar Corona — radiant plasma tendrils & aurora flares
vec4 renderCorona(vec2 p, float r, float ang, float t) {
  float coreR = 0.38 + 0.02 * sin(t * uPulseRate * 2.5);
  float coreMask = smoothstep(coreR + 0.03, coreR - 0.02, r);

  // Radial streaking plasma noise
  vec2 polar = vec2(ang * 2.6, r * 3.8 - t * (1.1 + uEnergy * 1.1));
  float flares = fbm(polar * (1.4 + uTurbulence * 0.8));
  float flares2 = fbm(vec2(ang * 5.0 - t * 0.6, r * 5.0 - t * 1.6));

  float reach = 0.22 + uEnergy * 0.30 + uAudio * 0.16;
  float coronaBand = exp(-max(r - coreR, 0.0) / (reach * (0.55 + flares * 0.95)));
  float rays = pow(flares * 0.65 + flares2 * 0.5, 1.4) * coronaBand;

  // Photosphere surface granulation
  float surface = fbm(p * 7.5 + vec2(t * 0.6, -t * 0.45));
  vec3 coreCol = mix(uColorA, vec3(1.0, 0.98, 0.92), 0.35 + surface * 0.55);
  vec3 flareCol = mix(uColorB, uColorA, flares) + uColorC * pow(flares2, 2.0) * 0.6;

  vec3 col = coreCol * coreMask * (1.0 + uGlow * 0.3)
           + flareCol * rays * (1.15 + uGlow * 0.75);

  float rim = exp(-abs(r - coreR) / 0.022);
  col += vec3(1.0) * rim * (0.55 + uAudio * 0.45);

  float alpha = clamp(coreMask + rays * 0.95 + rim * 0.6, 0.0, 1.0);
  return vec4(col, alpha);
}

// 5: Zen Ring — minimalist breathing light circle
vec4 renderZen(vec2 p, float r, float ang, float t) {
  float breathe = 0.48 + 0.035 * sin(t * max(0.35, uPulseRate) * 1.6) + uAudio * 0.03 * sin(ang * 2.0 + t * 4.0);
  float ring = exp(-abs(r - breathe) / (0.014 + uEnergy * 0.01));
  float softHalo = exp(-abs(r - breathe) / (0.095 + uGlow * 0.06)) * (0.35 + uGlow * 0.35);
  float innerMist = exp(-r * r * 4.2) * (0.12 + uEnergy * 0.16);

  float grad = 0.5 + 0.5 * sin(ang + t * 0.4);
  vec3 ringCol = mix(uColorA, uColorB, grad);

  vec3 col = mix(ringCol, vec3(1.0), 0.35) * ring * (0.9 + uGlow * 0.35)
           + ringCol * softHalo
           + mix(uColorB, uColorC, 0.5) * innerMist;

  float alpha = clamp(ring + softHalo * 0.8 + innerMist, 0.0, 1.0);
  return vec4(col, alpha);
}

vec4 evalStyle(int id, vec2 p, float r, float ang, float t) {
  if (id == 0) return renderLiquid(p, r, ang, t);
  if (id == 1) return renderPrism(p, r, ang, t);
  if (id == 2) return renderNebula(p, r, ang, t);
  if (id == 3) return renderLattice(p, r, ang, t);
  if (id == 4) return renderCorona(p, r, ang, t);
  return renderZen(p, r, ang, t);
}

void main() {
  vec2 p = (gl_FragCoord.xy - 0.5 * uResolution) / min(uResolution.x, uResolution.y) * 2.0;
  float r = length(p);
  float ang = atan(p.y, p.x);

  int sFrom = int(floor(uStyleFrom + 0.5));
  int sTo   = int(floor(uStyleTo + 0.5));

  vec4 cFrom = evalStyle(sFrom, p, r, ang, uTime);
  vec4 outCol = cFrom;
  if (sFrom != sTo && uStyleBlend > 0.001) {
    vec4 cTo = evalStyle(sTo, p, r, ang, uTime);
    float b = smoothstep(0.0, 1.0, uStyleBlend);
    outCol = mix(cFrom, cTo, b);
  }

  // Bloom / vibrancy adjustment
  vec3 rgb = outCol.rgb * (0.72 + uBloom * 0.42);
  // Subtle filmic tone mapping so bright peaks stay lush instead of clipping flat
  rgb = rgb / (1.0 + rgb * 0.25);

  // Soft radial edge fade so the orb never hits canvas edges
  float edgeFade = smoothstep(1.0, 0.78, r);
  float alpha = clamp(outCol.a * edgeFade, 0.0, 1.0);

  // In light theme, slightly deepen saturation for contrast on bright glass
  if (uLightTheme > 0.5) {
    rgb = pow(max(rgb, 0.0), vec3(1.12)) * 0.92;
  }

  gl_FragColor = vec4(rgb * alpha, alpha);
}
`;
