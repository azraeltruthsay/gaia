"""idr0.1.1: on a turn about her picture she said 'the heron's feathers' of a
picture with no heron in it; no check ran, and the model's verdict could
only say 'unverified'. Code knows everything the picture holds."""
import pytest

from gaia_core.cognition import finding_grounding as fg
from gaia_core.cognition import pre_send_check as ps

EV = ("[what her picture 20261229T010052_4c7340 shows; asked for: a heron standing in a calm pond at dusk]\n"
      "Background: very dark blue (#1a1a2e). About 800 thin lines in blue and white: lines running across the "
      "picture in waves. A solid black circle at that centre, about 50% of the picture's height across; the "
      "lines stop at its rim. Inside it, a small blue dot, right of its middle and a little above. About 80 "
      "tiny faint dots scattered like stars. Nothing else is drawn: no objects, figures, horizon or landscape.")


@pytest.mark.parametrize("claim", [
    "maybe some color to the heron's feathers",
    "I see a heron standing on one leg",
    "the pond is still and dark",
    "its neck curves over the pond",
])
def test_something_asked_for_but_not_drawn_contradicts(claim):
    assert fg.picture_absent(claim, EV)


@pytest.mark.parametrize("claim", [
    "I see a dark circle centered in a field of blue waves",
    "It looks more like a star or a planet than a heron",
    "It's not a heron at dusk, but it's what my vocabulary makes",
    "It evokes a heron without drawing one",
    "I hope it captures the mood of the pond",
    "a calm picture, mostly blue",
    "there's no heron in it",
])
def test_what_is_drawn_negations_and_interpretations_do_not(claim):
    assert not fg.picture_absent(claim, EV)


def test_no_picture_evidence_no_verdict():
    assert not fg.picture_absent("the heron's feathers", "SEARCH RESULTS: herons are wading birds")


def test_check_claims_reads_picture_statements_and_settles_absence_in_code():
    calls = []

    def gen(msgs):
        calls.append(msgs[0]["content"])
        if "picture she made" in msgs[0]["content"]:
            return "I'd add more texture to the water and maybe some color to the heron's feathers"
        return "NONE"
    reply = "It's a good abstraction, but I'd add more texture to the water and maybe some color to the heron's feathers."
    res = fg.check_claims("Is it how you wanted it to look?", reply, EV, None, generate=gen,
                          look_up_fn=lambda q, p: ("", ""), stop_on_confirmed=True)
    assert res and res[0]["status"] == fg.CONFIRMED and res[0]["call"] == "her picture"
    assert any("picture she made" in c for c in calls)


def test_a_turn_about_her_picture_is_checked_whatever_its_intent(monkeypatch):
    monkeypatch.setattr(ps, "enabled", lambda: True)
    src = next(iter(ps.PERSON_FACING))
    assert not ps.applies(src, "s", "chat", "Is it how you wanted it to look?", True)
    assert ps.applies(src, "s", "chat", "Is it how you wanted it to look?", True, about_her_picture=True)
    assert not ps.applies("internal-job", "s", "chat", "Is it?", True, about_her_picture=True)
