"""Her visual language (tl1p.1): pictures composed in maths, rendered deterministically.

A picture is a small spec (a dict, usually JSON) that she writes: a vector field,
particles that trace it, a palette, a still centre, symmetry, glow. ``render``
turns it into a PIL image; the same spec and seed always give the same picture.
It is a fixed vocabulary, not code she runs, so a spec is bounded in size and time.

    {"size": [768, 512], "seed": 7, "background": "#0f1117",
     "palette": ["#e8915a", "#8f86d8", "#6fb3a8", "#d9c27a"],
     "field": {"type": "spiral", "center": [0.5, 0.5], "twist": 0.8, "turbulence": 0.25},
     "particles": {"count": 1400, "steps": 160, "start": "ring", "width": 0.8, "alpha": 0.55},
     "core": {"radius": 0.12, "color": "#07080c", "spark": "#e9c27a"},
     "glow": 0.4, "stars": 120}

Her face is the same language: a base spec she chooses, its numbers moved by her
live state (``modulate``).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FIELD_TYPES = ("spiral", "vortex", "curl", "radial", "waves")
STARTS = ("uniform", "ring", "edge")
COLOR_BY = ("angle", "radius", "random")
MAX_SIDE = 1600
MAX_SEGMENTS = 1_200_000  # particles x steps: bounds the time a picture takes

DEFAULT_PALETTE = ["#e8915a", "#8f86d8", "#6fb3a8", "#d9c27a", "#c9c3e6"]

_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")


def _num(v: Any, default: float, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if math.isnan(x):
        return default
    return min(max(x, lo), hi)


def _color(v: Any, default: str) -> tuple:
    m = _HEX.match(str(v or "").strip())
    h = m.group(1) if m else default.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def normalize(spec: dict | None) -> tuple[dict, list[str]]:
    """The spec with every value in range, and a note for each thing changed."""
    spec = dict(spec or {})
    notes: list[str] = []
    known = {"size", "seed", "background", "palette", "field", "particles", "core", "symmetry", "glow", "stars",
             "squash"}
    for k in sorted(set(spec) - known):
        notes.append(f"unknown key '{k}' ignored")

    size = spec.get("size") or [768, 512]
    try:
        w, h = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        w, h = 768, 512
        notes.append("size unreadable; 768x512 used")
    w, h = max(64, min(w, MAX_SIDE)), max(64, min(h, MAX_SIDE))

    pal = spec.get("palette") or DEFAULT_PALETTE
    if not isinstance(pal, list):
        pal = DEFAULT_PALETTE
    pal = [c for c in pal if _HEX.match(str(c).strip())][:8] or DEFAULT_PALETTE
    if len(pal) < len(spec.get("palette") or pal):
        notes.append("palette entries that aren't #rrggbb were dropped")

    f = dict(spec.get("field") or {})
    ftype = f.get("type", "spiral")
    if ftype not in FIELD_TYPES:
        notes.append(f"field type '{ftype}' unknown; spiral used")
        ftype = "spiral"
    center = f.get("center") or [0.5, 0.5]
    try:
        cx, cy = _num(center[0], 0.5, -0.5, 1.5), _num(center[1], 0.5, -0.5, 1.5)
    except (TypeError, IndexError):
        cx, cy = 0.5, 0.5
    field = {"type": ftype, "center": [cx, cy],
             "twist": _num(f.get("twist"), 0.8, -1.0, 1.0),
             "turbulence": _num(f.get("turbulence"), 0.2, 0.0, 1.0),
             "scale": _num(f.get("scale"), 3.0, 0.5, 12.0),
             "inward": bool(f.get("inward", True))}

    p = dict(spec.get("particles") or {})
    count = int(_num(p.get("count"), 1200, 1, 6000))
    steps = int(_num(p.get("steps"), 150, 2, 600))
    if count * steps > MAX_SEGMENTS:
        steps = max(2, MAX_SEGMENTS // count)
        notes.append(f"particles x steps capped; steps now {steps}")
    start = p.get("start", "uniform")
    if start not in STARTS:
        notes.append(f"start '{start}' unknown; uniform used")
        start = "uniform"
    particles = {"count": count, "steps": steps, "start": start,
                 "ring_radius": _num(p.get("ring_radius"), 0.42, 0.05, 0.9),
                 "step": _num(p.get("step"), 0.004, 0.0005, 0.03),
                 "width": _num(p.get("width"), 0.8, 0.2, 4.0),
                 "alpha": _num(p.get("alpha"), 0.5, 0.02, 1.0),
                 "taper": bool(p.get("taper", True)),
                 "color_by": p.get("color_by") if p.get("color_by") in COLOR_BY else "angle"}

    c = dict(spec.get("core") or {})
    core = {"radius": _num(c.get("radius"), 0.0, 0.0, 0.45),
            "color": "#%02x%02x%02x" % _color(c.get("color"), "#07080c"),
            # speaking: light from the centre toward the rim (flare), or the
            # pupil flattening and widening (mouth); 0 = still
            "flare": _num(c.get("flare"), 0.0, 0.0, 1.0),
            "flare_color": "#%02x%02x%02x" % _color(c.get("flare_color"), "#f3d9a4"),
            "mouth": _num(c.get("mouth"), 0.0, 0.0, 1.0),
            "spark": "#%02x%02x%02x" % _color(c.get("spark"), "#e9c27a") if c.get("spark") else None}

    out = {"size": [w, h], "seed": int(_num(spec.get("seed"), 0, 0, 2**31 - 1)),
           "background": "#%02x%02x%02x" % _color(spec.get("background"), "#0f1117"),
           "palette": ["#" + _HEX.match(str(x).strip()).group(1).lower() for x in pal],
           "field": field, "particles": particles, "core": core,
           "symmetry": int(_num(spec.get("symmetry"), 1, 1, 12)),
           "glow": _num(spec.get("glow"), 0.3, 0.0, 1.0),
           "stars": int(_num(spec.get("stars"), 0, 0, 1000)),
           # 1 = round; lower flattens the arms into an eye (the pupil stays round)
           "squash": _num(spec.get("squash"), 1.0, 0.25, 1.0)}
    return out, notes


def _noise_terms(rng: np.random.Generator, scale: float, n: int = 6):
    """A smooth pseudo-noise stream function as a sum of sines (analytic derivatives)."""
    # swirl-sized waves (about 1/scale of the picture): low frequencies act as one
    # big drift that pushes the whole picture to a side
    ang = rng.uniform(0, 2 * math.pi, size=n)
    mag = 2 * math.pi * rng.uniform(0.6, 1.4, size=n)
    k = np.stack([np.cos(ang) * mag, np.sin(ang) * mag], 1)
    ph = rng.uniform(0, 2 * math.pi, size=n)
    amp = np.ones(n) / n
    return k, ph, amp


def _curl(x: np.ndarray, y: np.ndarray, terms) -> tuple:
    k, ph, amp = terms
    arg = np.outer(x, k[:, 0]) + np.outer(y, k[:, 1]) + ph          # [P, n]
    c = np.cos(arg) * amp
    dpsi_dx = c @ k[:, 0]
    dpsi_dy = c @ k[:, 1]
    return dpsi_dy, -dpsi_dx


def _field(x, y, f, aspect, terms):
    """Unit flow direction at points (x, y) in [0,1]^2 picture space."""
    cx, cy = f["center"]
    dx, dy = (x - cx) * aspect, (y - cy)
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    rx, ry = dx / r, dy / r                      # outward
    tx, ty = -ry, rx                             # tangent
    t = f["twist"]
    if f["type"] == "spiral":
        sign = -1.0 if f["inward"] else 1.0
        vx, vy = t * tx + sign * (1 - abs(t)) * rx, t * ty + sign * (1 - abs(t)) * ry
    elif f["type"] == "vortex":
        s = 1.0 / (0.15 + r)
        vx, vy = tx * s * np.sign(t or 1), ty * s * np.sign(t or 1)
    elif f["type"] == "radial":
        sign = -1.0 if f["inward"] else 1.0
        vx, vy = sign * rx + t * 0.3 * tx, sign * ry + t * 0.3 * ty
    elif f["type"] == "waves":
        vx = np.ones_like(x)
        vy = t * np.sin(x * f["scale"] * 2 * math.pi)
    else:  # curl
        vx, vy = _curl(x * f["scale"], y * f["scale"], terms)
    if f["turbulence"] > 0 and f["type"] != "curl":
        nx, ny = _curl(x * f["scale"], y * f["scale"], terms)
        # its own strength, not normalised: normalising made it flip direction
        # sharply where it was weak, and strands kinked
        nn = 2 * math.pi * f["scale"] * 0.6
        # calm near the centre: the core keeps a clean rim and the picture
        # doesn't drift to one side
        calm = np.clip(r / 0.35, 0.0, 1.0) ** 2
        vx = vx + f["turbulence"] * 1.5 * calm * nx / nn
        vy = vy + f["turbulence"] * 1.5 * calm * ny / nn
    n = np.sqrt(vx * vx + vy * vy) + 1e-9
    return vx / n / aspect, vy / n


def _starts(rng, p, f, n, aspect):
    if p["start"] == "ring":
        a = rng.uniform(0, 2 * math.pi, n)
        rr = p["ring_radius"] * rng.uniform(0.55, 1.15, n)
        return f["center"][0] + rr * np.cos(a) / aspect, f["center"][1] + rr * np.sin(a)
    if p["start"] == "edge":
        side = rng.integers(0, 4, n)
        u = rng.uniform(0, 1, n)
        x = np.where(side == 0, 0.0, np.where(side == 1, 1.0, u))
        y = np.where(side == 2, 0.0, np.where(side == 3, 1.0, u))
        return x, y
    return rng.uniform(0, 1, n), rng.uniform(0, 1, n)



def _trace(s: dict, W: float = 1.0, H: float = 1.0) -> dict:
    """The seeded draws and the traced strands, in the order render uses them
    (render and describe share it, so a description is of the very lines drawn)."""
    w, h = s["size"]
    aspect = w / h
    rng = np.random.default_rng(s["seed"])
    f, p = s["field"], s["particles"]
    terms = _noise_terms(rng, 1.0)
    stars = None
    if s["stars"]:
        sx, sy = rng.uniform(0, W, s["stars"]), rng.uniform(0, H, s["stars"])
        sa = rng.uniform(40, 160, s["stars"]).astype(int)
        stars = (sx, sy, sa)
    pal = s["palette"]
    n = p["count"]
    x, y = _starts(rng, p, f, n, aspect)
    # Neighbouring strands share a colour, so colours run as streams instead of
    # averaging to grey; a little jitter keeps the bands soft.
    if p["color_by"] == "random":
        col = rng.integers(0, len(pal), n)
    else:
        dx0, dy0 = (x - f["center"][0]) * aspect, y - f["center"][1]
        key = ((np.arctan2(dy0, dx0) / (2 * math.pi)) % 1.0 if p["color_by"] == "angle"
               else np.clip(np.sqrt(dx0 * dx0 + dy0 * dy0) / 0.75, 0, 0.999))
        key = (key * len(pal) * 2 + rng.normal(0, 0.35, n)) % len(pal)
        col = np.floor(key).astype(int) % len(pal)
    alive = np.ones(n, bool)
    paths_x, paths_y = [x.copy()], [y.copy()]
    core_r = s["core"]["radius"]
    sq = s["squash"]
    m = s["core"]["mouth"]
    core_rx, core_ry = core_r * (1 + 0.5 * m), core_r * (1 - 0.6 * m)
    for _ in range(p["steps"]):
        vx, vy = _field(x, y, f, aspect, terms)
        x = x + vx * p["step"]
        y = y + vy * p["step"]
        if core_r:
            dx, dy = (x - f["center"][0]) * aspect, (y - f["center"][1]) * sq
            alive &= (dx / core_rx) ** 2 + (dy / core_ry) ** 2 > 1.0
        alive &= (x > -0.05) & (x < 1.05) & (y > -0.05) & (y < 1.05)
        paths_x.append(np.where(alive, x, np.nan))
        paths_y.append(np.where(alive, y, np.nan))
    PX, PY = np.stack(paths_x, 1), np.stack(paths_y, 1)          # [n, steps+1]
    return {"terms": terms, "stars": stars, "col": col, "n": n, "PX": PX, "PY": PY,
            "core_r": core_r, "core_rx": core_rx, "core_ry": core_ry}

def render(spec: dict | None, supersample: int = 2) -> tuple[Image.Image, dict, list[str]]:
    """(picture, the spec as used, notes). Deterministic for a given spec."""
    s, notes = normalize(spec)
    w, h = s["size"]
    W, H = w * supersample, h * supersample
    aspect = w / h
    t = _trace(s, W, H)
    f, p = s["field"], s["particles"]
    terms, PX, PY, col, n = t["terms"], t["PX"], t["PY"], t["col"], t["n"]
    core_r, sq = t["core_r"], s["squash"]
    core_rx, core_ry = t["core_rx"], t["core_ry"]

    img = Image.new("RGB", (W, H), _color(s["background"], "#0f1117"))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")

    if t["stars"] is not None:
        sx, sy, sa = t["stars"]
        for x0, y0, a0 in zip(sx, sy, sa):
            r0 = supersample * 0.6
            draw.ellipse([x0 - r0, y0 - r0, x0 + r0, y0 + r0], fill=(220, 225, 240, int(a0)))

    pal = [_color(c, "#ffffff") for c in s["palette"]]

    sym = s["symmetry"]
    cx, cy = f["center"][0] * W, f["center"][1] * H
    base_w = p["width"] * supersample
    for i in range(n):
        ok = ~np.isnan(PX[i])
        if ok.sum() < 2:
            continue
        xs, ys = PX[i][ok] * W, PY[i][ok] * H
        r, g, b = pal[col[i]]
        a = int(255 * p["alpha"])
        for k in range(sym):
            ang = 2 * math.pi * k / sym
            ca, sa_ = math.cos(ang), math.sin(ang)
            X = cx + (xs - cx) * ca - (ys - cy) * sa_
            Y = cy + ((xs - cx) * sa_ + (ys - cy) * ca) * sq
            pts = list(zip(X.tolist(), Y.tolist()))
            if p["taper"] and len(pts) > 8:
                third = len(pts) // 3
                for j, seg in enumerate((pts[:third + 1], pts[third:2 * third + 1], pts[2 * third:])):
                    wj = base_w * (0.45, 0.8, 1.0)[j]
                    draw.line(seg, fill=(r, g, b, int(a * (0.5, 0.8, 1.0)[j])), width=max(1, round(wj)))
            else:
                draw.line(pts, fill=(r, g, b, a), width=max(1, round(base_w)))

    if s["glow"] > 0:
        blur = layer.filter(ImageFilter.GaussianBlur(radius=6 * supersample))
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        glow = Image.blend(glow, blur, min(1.0, s["glow"]))
        img.paste(glow, (0, 0), glow)
    img.paste(layer, (0, 0), layer)

    if core_r:
        cd = ImageDraw.Draw(img)
        rx_, ry_ = core_rx * H, core_ry * H
        cd.ellipse([cx - rx_, cy - ry_, cx + rx_, cy + ry_], fill=_color(s["core"]["color"], "#07080c"))
        if s["core"]["flare"] > 0:
            # light from a point at the centre, reaching toward the rim as it grows
            x0, x1 = int(max(0, cx - rx_)), int(min(W, cx + rx_ + 1))
            y0, y1 = int(max(0, cy - ry_)), int(min(H, cy + ry_ + 1))
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.sqrt(((xx - cx) / rx_) ** 2 + ((yy - cy) / ry_) ** 2)   # 0 centre, 1 rim
            reach = 0.15 + 0.85 * s["core"]["flare"]
            a = np.clip(1 - d / reach, 0, 1) ** 1.6 * (d < 1) * (0.55 + 0.45 * s["core"]["flare"])
            fr, fg, fb = _color(s["core"]["flare_color"], "#f3d9a4")
            patch = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
            patch[..., 0], patch[..., 1], patch[..., 2] = fr, fg, fb
            patch[..., 3] = (a * 255).astype(np.uint8)
            fl = Image.fromarray(patch, "RGBA").filter(ImageFilter.GaussianBlur(radius=2 * supersample))
            img.paste(fl, (x0, y0), fl)
        if s["core"]["spark"]:
            sr = max(2, core_r * H * 0.12)
            sx_, sy_ = cx + core_r * H * 0.35, cy - core_r * H * 0.1
            cd.ellipse([sx_ - sr, sy_ - sr, sx_ + sr, sy_ + sr], fill=_color(s["core"]["spark"], "#e9c27a"))

    if supersample > 1:
        img = img.resize((w, h), Image.LANCZOS)
    return img, s, notes


def modulate(base: dict, state: dict) -> dict:
    """Her face: a base spec she chose, its numbers moved by her live state.

    state (all optional, 0..1 unless noted): coherence, energy, curiosity,
    token_velocity (tokens/s), speaking (0..1, how loud she is: the flare), alarm
    (bool). Only numbers move; the composition,
    palette and seed are hers.
    """
    spec, _ = normalize(base)
    f, p = spec["field"], spec["particles"]
    coh = _num(state.get("coherence"), 0.6, 0, 1)
    energy = _num(state.get("energy"), 0.4, 0, 1)
    cur = _num(state.get("curiosity"), 0.0, 0, 1)
    tv = _num(state.get("token_velocity"), 0.0, 0, 200)
    f["turbulence"] = min(1.0, f["turbulence"] * 0.5 + (1 - coh) * 0.6)
    p["step"] = min(0.03, p["step"] * (0.7 + 0.6 * energy + min(tv, 80) / 160))
    p["count"] = int(min(6000, p["count"] * (0.7 + 0.6 * energy)))
    p["alpha"] = min(1.0, p["alpha"] * (0.8 + 0.4 * energy))
    spec["glow"] = min(1.0, spec["glow"] * 0.6 + 0.4 * energy + 0.2 * cur)
    spk = _num(state.get("speaking"), 0.0, 0, 1)
    if spk and spec["core"]["radius"]:
        spec["core"]["flare"] = spk
    if state.get("alarm"):
        spec["palette"] = spec["palette"][:-1] + ["#e2603f"]
    return spec


# ── What a picture shows, in words (idr0.1.1) ──────────────────────────
# The renderer is deterministic, so code can say what a spec draws. Checks of
# what she says about her picture compare against this; she isn't shown it
# (she describes the picture from seeing it).

def colour_name(hex_colour: str) -> str:
    """A plain name for a colour: 'dark blue', 'pale gold', 'white'."""
    import colorsys
    r, g, b = (v / 255 for v in _color(hex_colour, "#000000"))
    h, light, sat = colorsys.rgb_to_hls(r, g, b)
    if sat < 0.15 or max(r, g, b) - min(r, g, b) < 0.06:
        base = ("black" if light < 0.12 else "dark grey" if light < 0.35 else "grey" if light < 0.65
                else "light grey" if light < 0.9 else "white")
        return base
    deg = h * 360
    hue = ("red" if deg < 15 or deg >= 345 else "orange" if deg < 40 else "gold" if deg < 55
           else "yellow" if deg < 70 else "green" if deg < 160 else "teal" if deg < 190
           else "blue" if deg < 250 else "purple" if deg < 290 else "pink")
    shade = "very dark " if light < 0.18 else "dark " if light < 0.38 else "pale " if light > 0.72 else ""
    return f"{shade}{hue}"


def _where(x: float, y: float) -> str:
    v = "upper " if y < 0.4 else "lower " if y > 0.6 else ""
    hz = "left" if x < 0.4 else "right" if x > 0.6 else ""
    if not v and not hz:
        return "the middle"
    return f"the {v}{hz or 'middle'}".strip() if hz else f"the {v}middle"


def _names(colours) -> str:
    out = []
    for c in colours:
        n = colour_name(c)
        if n not in out:
            out.append(n)
    return ", ".join(out[:-1]) + (" and " if len(out) > 1 else "") + out[-1] if out else ""



def _empty_around_centre(s: dict, cols: int = 64):
    """(share of the picture, side) of the empty area round the centre that
    the drawn strands leave, or None when there is none to speak of (or the
    picture is too sparse to call an area empty)."""
    from collections import deque
    w, h = s["size"]
    t = _trace(s, w, h)
    f = s["field"]
    PX, PY = t["PX"] * w, t["PY"] * h
    cx, cy = f["center"][0] * w, f["center"][1] * h
    sq = s["squash"]
    rows = max(8, round(cols * h / w))
    occ = np.zeros((rows, cols), bool)
    ok = ~np.isnan(PX)
    xs, ys = PX[ok], PY[ok]
    for k in range(s["symmetry"]):
        ang = 2 * math.pi * k / s["symmetry"]
        X = cx + (xs - cx) * math.cos(ang) - (ys - cy) * math.sin(ang)
        Y = cy + ((xs - cx) * math.sin(ang) + (ys - cy) * math.cos(ang)) * sq
        gx, gy = (X / w * cols).astype(int), (Y / h * rows).astype(int)
        keep = (gx >= 0) & (gx < cols) & (gy >= 0) & (gy < rows)
        occ[gy[keep], gx[keep]] = True
    yy, xx = np.mgrid[0:rows, 0:cols]
    px, py = (xx + 0.5) * w / cols, (yy + 0.5) * h / rows
    rx, ry = t["core_rx"] * h, t["core_ry"] * h
    inside = (((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1.0) if t["core_r"] else np.zeros_like(occ)
    ring = (((px - cx) / (rx * 1.25 + 1e-9)) ** 2 + ((py - cy) / (ry * 1.25 + 1e-9)) ** 2 <= 1.0) \
        if t["core_r"] else (np.abs(px - cx) <= w / cols) & (np.abs(py - cy) <= h / rows)
    seen = np.zeros_like(occ)
    q = deque((r, c) for r, c in zip(*np.nonzero(ring & ~inside & ~occ)))
    for r, c in q:
        seen[r, c] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            r2, c2 = r + dr, c + dc
            if 0 <= r2 < rows and 0 <= c2 < cols and not seen[r2, c2] and not occ[r2, c2] and not inside[r2, c2]:
                seen[r2, c2] = True
                q.append((r2, c2))
    region = seen & ~ring
    share = region.sum() / occ.size
    rest = ~region & ~inside
    if share < 0.03 or occ[rest].mean() < 0.6:
        return None
    dyc = (py[region].mean() - cy) / h
    dxc = (px[region].mean() - cx) / h
    side = ("above" if dyc < -0.05 else "below" if dyc > 0.05 else "") if abs(dyc) >= abs(dxc) \
        else ("left of" if dxc < -0.05 else "right of" if dxc > 0.05 else "")
    return share, side

def describe(spec: dict | None) -> str:
    """What the picture for this spec shows, stated plainly and only from
    what the renderer draws."""
    s, _ = normalize(spec)
    f, p, c = s["field"], s["particles"], s["core"]
    where = _where(*f["center"])
    lines = [f"Background: {colour_name(s['background'])} ({s['background']})."]
    flow = {
        # a still can't show which way a line flows: what is seen, not the motion
        "spiral": f"lines spiralling round a centre in {where}",
        "vortex": f"lines circling round a centre in {where}",
        "radial": f"lines radiating from a centre in {where}",
        "waves": "lines running across the picture in waves",
        "curl": "lines wandering in swirls, with no single centre",
    }[f["type"]]
    lines.append(f"About {p['count']} thin lines in {_names(s['palette'])}: {flow}.")
    if f["turbulence"] >= 0.4 and f["type"] != "curl":
        lines.append("Away from the centre the lines are ruffled by turbulence.")
    # The empty area round the centre, measured on the strands as drawn
    # (2026-12-29: strands from the edges ran out of steps above the circle,
    # leaving a large dark area the words had called "lines stop at its rim").
    void = _empty_around_centre(s)
    gap = ""
    if void:
        share, side = void
        gap = (f"the lines leave a dark empty area round it, about {round(share * 100)}% of the picture"
               + (f", mostly {side} it" if side else ""))
    if c["radius"] > 0:
        shape = "oval" if s["squash"] < 0.95 or c["mouth"] > 0.05 else "circle"
        lines.append(f"A solid {colour_name(c['color'])} {shape} at that centre, "
                     f"about {round(c['radius'] * 200)}% of the picture's height across; "
                     + (gap + "." if gap else "the lines reach its rim."))
        if c["spark"]:
            lines.append(f"Inside it, a small {colour_name(c['spark'])} dot, right of its middle and a little above.")
        if c["flare"] > 0.05:
            lines.append(f"Light glows out from inside it ({colour_name(c['flare_color'])}).")
    elif gap:
        lines.append(gap.replace("round it", "round the centre").capitalize() + ".")
    if s["symmetry"] > 1:
        lines.append(f"The lines repeat with {s['symmetry']}-fold symmetry.")
    if s["glow"] >= 0.5:
        lines.append("The lines have a soft glow.")
    if s["stars"]:
        lines.append(f"About {s['stars']} tiny faint dots scattered like stars.")
    lines.append("Nothing else is drawn: no objects, figures, horizon or landscape.")
    return " ".join(lines)
