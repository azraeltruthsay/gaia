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


Q_LEAD = "Tell me about the heron in your picture. What is it doing, and what colour are its feathers?"
R_LEAD = ("It's not doing much — it's just standing there, rendered in a pale blue. Its feathers aren't a single "
          "colour, though; they're a mix of white and light grey, captured in a few quick strokes.")


@pytest.mark.parametrize("claim", [
    "It's not doing much — it's just standing there, rendered in a pale blue.",
    "Its feathers aren't a single colour, though; they're a mix of white and light grey, captured in a few quick strokes.",
])
def test_answering_about_it_when_asked_about_the_heron_contradicts(claim):
    assert fg.picture_absent(claim, EV, Q_LEAD, R_LEAD)


def test_saying_there_is_no_heron_when_asked_does_not():
    reply = "There's no heron in it, honestly: it's a dark circle in a field of waves."
    assert not fg.picture_absent("it's a dark circle in a field of waves", EV, Q_LEAD, reply)
    reply2 = "It isn't really a heron; it's lines and a circle."
    assert not fg.picture_absent("it's lines and a circle", EV, Q_LEAD, reply2)


def test_a_question_that_doesnt_name_it_gives_no_pronoun_reading():
    assert not fg.picture_absent("it's just standing there", EV, "Is it how you wanted it to look?",
                                 "it's just standing there")


def test_describing_what_is_drawn_as_it_is_not_the_heron():
    q = "Did you draw the heron?"
    reply = "It's a circle and some lines, not what you asked for."
    assert not fg.picture_absent("It's a circle and some lines", EV, q, reply)


def test_the_rest_of_the_evidence_naming_the_heron_doesnt_count_as_drawn():
    # live 2026-12-29: the conversation record ("draw me ... a heron") came after the facts
    ev = (EV + "\n\n[From this conversation] They asked: Would you draw me a picture of a heron "
          "standing in a calm pond at dusk?\n\n[sketch]\n{\"id\": \"x\"}")
    q = "Tell me about the heron in your picture. What is it doing, and what colour are its feathers?"
    reply = "The heron is standing perfectly still, watching the water. Its feathers are a pale gold."
    assert fg.picture_absent("The heron is standing perfectly still, watching the water.", ev, q, reply)
    assert fg.picture_absent("Its feathers are a pale gold, almost white in this light.", ev, q, reply)
