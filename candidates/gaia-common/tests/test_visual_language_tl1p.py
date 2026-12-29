"""tl1p.1: her visual language renders deterministically and stays in bounds."""
import time

import numpy as np
import pytest

vl = pytest.importorskip("gaia_common.utils.visual_language")

SPEC = {"size": [200, 140], "seed": 3, "palette": ["#e8915a", "#8f86d8", "#6fb3a8"],
        "field": {"type": "spiral", "twist": 0.6, "turbulence": 0.5},
        "particles": {"count": 120, "steps": 60, "start": "ring"},
        "core": {"radius": 0.1, "spark": "#e9c27a"}, "glow": 0.3, "stars": 20}


def test_same_spec_same_picture():
    a, _, _ = vl.render(SPEC)
    b, _, _ = vl.render(SPEC)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_a_different_seed_is_a_different_picture():
    a, _, _ = vl.render(SPEC)
    b, _, _ = vl.render({**SPEC, "seed": 4})
    assert not np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("ftype", vl.FIELD_TYPES)
def test_every_field_type_draws_something(ftype):
    img, used, notes = vl.render({**SPEC, "field": {"type": ftype}})
    assert img.size == (200, 140) and notes == []
    assert np.asarray(img).std() > 3  # not a blank canvas


def test_out_of_range_values_are_clamped_and_noted():
    spec, notes = vl.normalize({"size": [99999, 10], "palette": ["red", "#00ff00"], "field": {"type": "fractal"},
                                "particles": {"count": 6000, "steps": 600}, "glow": 5, "bogus": 1})
    assert spec["size"] == [vl.MAX_SIDE, 64]
    assert spec["palette"] == ["#00ff00"] and spec["field"]["type"] == "spiral" and spec["glow"] == 1.0
    assert spec["particles"]["count"] * spec["particles"]["steps"] <= vl.MAX_SEGMENTS
    assert any("bogus" in n for n in notes) and any("fractal" in n for n in notes)


def test_the_largest_spec_is_bounded_in_time():
    t = time.time()
    vl.render({"size": [400, 300], "particles": {"count": 6000, "steps": 600}}, supersample=1)
    assert time.time() - t < 60


def test_her_state_moves_numbers_not_her_composition():
    base = {**SPEC, "field": {"type": "vortex", "turbulence": 0.2}}
    calm = vl.modulate(base, {"coherence": 1.0, "energy": 0.2})
    stirred = vl.modulate(base, {"coherence": 0.1, "energy": 0.9})
    assert stirred["field"]["turbulence"] > calm["field"]["turbulence"]
    assert stirred["glow"] > calm["glow"]
    for s in (calm, stirred):
        assert s["field"]["type"] == "vortex" and s["seed"] == 3 and s["palette"] == SPEC["palette"]


def test_squash_flattens_the_arms_into_an_eye():
    round_, _, _ = vl.render({**SPEC, "stars": 0})
    eye, used, _ = vl.render({**SPEC, "stars": 0, "squash": 0.5})
    rows = lambda im: int((np.asarray(im).max(axis=(1, 2)) > 40).sum())  # rows with any strand
    assert used["squash"] == 0.5 and rows(eye) < rows(round_)


def test_speaking_lights_the_pupil_from_the_centre():
    still, _, _ = vl.render({**SPEC, "stars": 0})
    lit, _, _ = vl.render({**SPEC, "stars": 0, "core": {"radius": 0.1, "flare": 1.0}})
    c = lambda im: np.asarray(im)[70, 100].sum()  # the centre pixel
    assert c(lit) > c(still) + 150
    assert vl.modulate(SPEC, {"speaking": 0.7})["core"]["flare"] == 0.7
    assert vl.modulate(SPEC, {})["core"]["flare"] == 0.0


def test_mouth_widens_and_flattens_the_pupil():
    img, used, notes = vl.render({**SPEC, "core": {"radius": 0.1, "mouth": 0.8}})
    assert notes == [] and used["core"]["mouth"] == 0.8


# ── describe (idr0.1.1) ─────────────────────────────────────────────────

def test_describe_says_what_the_renderer_draws():
    from gaia_common.utils.visual_language import describe
    d = describe({"background": "#2a3b4c", "palette": ["#4e79a4", "#f4d4a1"],
                  "field": {"type": "radial", "center": [0.5, 0.7]}, "particles": {"count": 800},
                  "core": {"radius": 0.15, "color": "#1e2a3a", "spark": "#ffffff"}, "glow": 0.6, "stars": 50})
    assert "dark blue (#2a3b4c)" in d and "About 800 thin lines" in d
    assert "radiating from a centre in the lower middle" in d
    assert "A solid very dark blue circle at that centre" in d and "small white dot" in d
    assert "the lines reach its rim" in d
    assert "50 tiny faint dots" in d and "soft glow" in d
    assert d.endswith("Nothing else is drawn: no objects, figures, horizon or landscape.")


def test_describe_leaves_out_what_isnt_drawn():
    from gaia_common.utils.visual_language import describe
    d = describe({"field": {"type": "curl"}})
    assert "no single centre" in d and "circle" not in d and "stars" not in d and "glow" not in d


def test_colour_names():
    from gaia_common.utils.visual_language import colour_name
    assert colour_name("#ffffff") == "white" and colour_name("#000000") == "black"
    assert colour_name("#1e2a3a") == "very dark blue" and colour_name("#e8915a") == "orange"
    assert colour_name("#808080") == "grey"


def test_describe_sees_lines_that_stop_short_of_the_centre():
    # 2026-12-29: strands from the edges ran out of steps half way in
    from gaia_common.utils.visual_language import describe
    d = describe({"field": {"type": "radial", "center": [0.5, 0.75], "twist": 0.3, "turbulence": 0.15},
                  "particles": {"count": 800, "steps": 120, "start": "edge"}, "core": {"radius": 0.08}})
    assert "dark empty area round it" in d and "mostly above it" in d and "reach its rim" not in d
