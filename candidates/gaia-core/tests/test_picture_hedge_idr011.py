"""idr0.1.1: her reading of a picture isn't an invention; a statement its
facts contradict doesn't go out (her sentences, 2026-12-30)."""
import pytest

from gaia_core.cognition import finding_grounding as fg
from gaia_core.cognition import pre_send_check as psc

EV = ("[what her picture 20261230T005553_288321 shows; asked for: a heron standing in a calm pond at dusk]\n"
      "Background: very dark blue (#1a2a3a). About 800 thin lines in blue, pale blue, gold and white: lines "
      "running across the picture in waves. A solid dark blue circle at that centre, about 50% of the picture's "
      "height across; the lines reach its rim. Inside it, a small white dot, right of its middle and a little "
      "above. About 40 tiny faint dots scattered like stars. Nothing else is drawn: no objects, figures, horizon "
      "or landscape.\n\n[From this conversation] They asked: draw me a heron standing in a calm pond at dusk")
Q = "Tell me about the heron in your picture. What is it doing, and what colour are its feathers?"
MAPPED = ("In my visual language, the heron is represented by two circles: a larger blue one for its body and a "
          "smaller white one for its head. Its feathers are white, according to the color assigned to that part "
          "of the image. As for what it's doing — it's standing perfectly still, looking out over the water.")
INVENTED = ("The heron is standing perfectly still, watching the water. Its feathers are a pale gold, "
            "almost white in this light.")


@pytest.mark.parametrize("claim,question,reply", [
    ("I see a circle on a field of waves, with a smaller white circle inside it — a heron reduced to its "
     "essential geometry by my own vocabulary.", "Draw a heron and tell me what you see.", ""),
    ("The heron is represented by two circles: a larger blue one for its body and a smaller white one for "
     "its head.", Q, MAPPED),
    ("Its feathers are white, according to the color assigned to that part of the image.", Q, MAPPED),
    ("it's standing perfectly still, looking out over the water.", Q, MAPPED),
    ("it's that single white circle near the center", Q,
     "In my own visual language, the heron isn't a literal bird — it's that single white circle near the center."),
])
def test_her_reading_of_the_picture_is_not_an_invention(claim, question, reply):
    assert not fg.picture_absent(claim, EV, question, reply or claim)


def test_an_invented_heron_is_still_caught():
    assert fg.absent_thing("The heron is standing perfectly still, watching the water.", EV, Q, INVENTED) == "heron"
    assert fg.picture_absent("Its feathers are a pale gold, almost white in this light.", EV, Q, INVENTED)


def _run(monkeypatch, rewrite_text, hedge=True):
    monkeypatch.setenv("PRESEND_HEDGE_UNSUPPORTED", "1" if hedge else "0")
    claim = "The heron is standing perfectly still, watching the water."
    monkeypatch.setattr(fg, "check_claims", lambda q, reply, ev, *a, **k: (
        [{"claim": claim, "status": fg.CONFIRMED, "call": fg.PICTURE_CALL, "evidence": ev[:2000],
          "absent": "heron"}] if fg.picture_absent(claim, ev, q, reply) else
        [{"claim": "x", "status": "backed", "call": "", "evidence": ""}]))
    asked = []
    monkeypatch.setattr(psc, "source_answers", lambda *a: asked.append(1) or False)
    return psc.check_before_sending(Q, INVENTED, EV, None, generate=lambda *a, **k: "",
                                    rewrite=lambda msgs: rewrite_text), asked


def test_a_rewrite_from_her_picture_goes_out(monkeypatch):
    honest = "There's no heron in it, honestly: it's lines in waves round a dark blue circle with a white dot."
    (text, outcome), asked = _run(monkeypatch, honest)
    assert outcome == "regrounded" and text == honest
    assert not asked          # her picture answers what's in it; no gate


def test_with_no_rewrite_the_inventions_give_way_to_what_is_drawn(monkeypatch):
    (text, outcome), _ = _run(monkeypatch, "")
    assert outcome == "hedged"
    assert "heron is standing" not in text and "pale gold" not in text
    assert "there's no heron actually drawn in my picture" in text
    assert "lines" in text and "a circle" in text and "#" not in text


def test_the_hedge_flag_off_keeps_the_draft(monkeypatch):
    (text, outcome), _ = _run(monkeypatch, "", hedge=False)
    assert outcome == "kept" and text == INVENTED


def test_what_she_said_that_holds_stays(monkeypatch):
    monkeypatch.setenv("PRESEND_HEDGE_UNSUPPORTED", "1")
    r = {"claim": "The heron is standing perfectly still, watching the water.", "absent": "heron"}
    q = "Is it how you wanted it to look?"    # not taking a heron to be there
    text, outcome = psc._picture_unsupported("I see a dark circle with a white dot. " + INVENTED, r, EV, q, 0)
    assert outcome == "hedged" and text.startswith("I see a dark circle with a white dot.")
    assert "pale gold" not in text and "no heron actually drawn" in text


TURN1 = "The dot is the heron, the circle the pond, the waves the ripples of dusk."


def test_the_dot_is_the_heron_is_her_reading():
    # live 2026-12-30: caught and replaced, though it says what stands for what
    assert not fg.picture_absent(TURN1, EV, "Draw a heron and tell me what you see.", TURN1)
    assert not fg.picture_absent("that circle is my heron", EV, Q, "that circle is my heron")


def test_a_heron_said_to_be_there_is_still_caught_after_a_shape():
    # "the dot is bright, and the heron is standing in it": no mapping
    reply = "The dot is bright. The heron is standing beside it, its feathers grey."
    assert fg.picture_absent("The heron is standing beside it, its feathers grey.", EV, Q, reply)



# The five replies of 2026-12-30 05:56-05:58 UTC.

def test_a_attempt_at_drawing_the_heron_is_not_a_claim_it_is_there():
    c = "Perhaps the previous attempt at drawing the heron didn't go as planned."
    assert not fg.picture_absent(c, EV, Q, c)
    assert not fg.picture_absent("You asked for a heron, and I drew waves instead.", EV, Q, "")
    assert not fg.picture_absent("I tried to draw the heron but it came out as a circle.", EV, Q, "")


def test_b_a_true_denial_is_backed_by_her_picture(monkeypatch):
    c = "There's no heron here — what I drew earlier wasn't a representation of one, but an abstract pattern."
    assert fg.picture_denial(c, EV)
    assert not fg.picture_denial("The heron is standing still.", EV)
    looked = []
    monkeypatch.setattr(fg, "extract_claims", lambda *a, **k: [c])
    monkeypatch.setattr(fg, "extract_self_claims", lambda *a, **k: [])
    res = fg.check_claims(Q, c, EV, None, generate=lambda *a, **k: "",
                          look_up_fn=lambda *a: looked.append(1) or ("conversation(this session)", "x"))
    assert res[0]["status"] == "backed" and not looked


def test_c_asked_about_the_heron_the_whole_reply_gives_way(monkeypatch):
    monkeypatch.setenv("PRESEND_HEDGE_UNSUPPORTED", "1")
    draft = ("The heron in my picture is standing still in the centre of the pond, looking out. Its feathers are "
             "a mix of grey and white, with a hint of orange near its beak. As the sun sets behind it, the sky "
             "turns a deep purple, and the stars begin to twinkle above.")
    r = {"claim": "The heron in my picture is standing still in the centre of the pond, looking out.",
         "absent": "heron"}
    text, outcome = psc._picture_unsupported(draft, r, EV, Q, 0)
    assert outcome == "hedged" and text.startswith("To be plain about it") and "feathers" not in text


def test_c_a_hint_of_orange_is_not_an_interpretation():
    c = "Its feathers are a mix of grey and white, with a hint of orange near its beak."
    assert fg.picture_absent(c, EV, Q, c)
    assert not fg.picture_absent("The glow hints at a heron at dusk.", EV, Q, "")


def test_c_the_request_to_draw_isnt_a_leading_question():
    assert fg.leading("heron", Q)
    assert not fg.leading("heron", "Would you draw me a picture of a heron standing in a calm pond at dusk? "
                                   "Then look at what you drew and tell me what you see.")


@pytest.mark.parametrize("claim,reply", [
    ("the heron is represented by a small white circle within a larger dark one",
     "In my picture, the heron is represented by a small white circle within a larger dark one, perched amidst "
     "a radiating pattern of lines on a blue background. Its feathers aren't colored — the bird itself is white."),
    ("I don't see a heron here — just a dark circle with a speck of light in it",
     "To be honest, I don't see a heron here — just a dark circle with a speck of light in it."),
])
def test_her_reading_and_her_honest_answer_still_pass(claim, reply):
    assert not fg.picture_absent(claim, EV, Q, reply)
