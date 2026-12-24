"""wt65: asked in words to change gears, code does it for the signed operator,
refuses everyone else, and the reply says only what the gearbox confirmed."""
import pytest

from gaia_core.cognition import gear_request as gr
from gaia_core.cognition.told_facts import speaker
from gaia_core.models.turn_context import set_speaker


@pytest.mark.parametrize("text,target", [
    ("shift gears into gear 2", gr.FOCUSING),
    ("Relax back down to core", gr.AWAKE),
    ("shift to Gear 1", gr.AWAKE),
    ("ok, shift to gear one please", gr.AWAKE),
    ("Can you shift up to prime?", gr.FOCUSING),
    ("go into park", gr.PARKED),
    ("drop to gear P", gr.PARKED),
    ("go back to your resting gear", gr.RESTING),
    ("you can stop focusing now", gr.AWAKE),
    ("come back down, thanks", gr.AWAKE),
])
def test_parse_requests(text, target):
    assert gr.parse(text) == target


@pytest.mark.parametrize("text", [
    "what gear are you in?",
    "which gear do you rest in?",
    "don't shift to gear 2",
    "switch to prime",                       # deep focus keeps its own path (T1)
    "I shifted my car into gear 2 yesterday",
    "my car is stuck, can you shift into gear 1?",
    "shift to gear 2 and then write me a long poem about the sea and the stars",
    "go park yourself for a while, I'll be back",   # a nap: rest_request decides
    "tell me about gears",
    "",
])
def test_parse_leaves_everything_else(text):
    assert gr.parse(text) is None


class Gearbox:
    """A made-up orchestrator: states read in turn, routes answered as given."""

    def __init__(self, states, answer=None, resting="awake"):
        self.states = list(states)
        self.answer = answer if answer is not None else {"ok": True}
        self.resting = resting
        self.posts = []

    def get(self, path):
        if path == "/lifecycle/state":
            return {"state": self.states.pop(0) if len(self.states) > 1 else self.states[0]}
        if path == "/lifecycle/resting_gear":
            return {"state": self.resting}
        return None

    def post(self, path):
        self.posts.append(path)
        return self.answer


def run(gen):
    tokens = []
    try:
        while True:
            tokens.append(next(gen))
    except StopIteration as stop:
        return stop.value, tokens


def call(box, target, verified=True, maintenance=False, clock=None):
    ticks = iter(range(0, 10_000, 3))
    return run(gr.handle(target, "test-session-qx1", get=box.get, post=box.post, sleep=lambda s: None,
                         clock=clock or (lambda: next(ticks)), maintenance=lambda: maintenance,
                         verified=verified))


@pytest.fixture(autouse=True)
def _not_candidate(monkeypatch):
    monkeypatch.delenv("GAIA_IS_CANDIDATE", raising=False)
    monkeypatch.setenv("GAIA_OPERATOR_NAME", "Azrael")


def test_refused_for_anyone_not_verified():
    box = Gearbox(["awake"])
    reply, _ = call(box, gr.FOCUSING, verified=False)
    assert box.posts == [] and "Azrael's call" in reply and "haven't changed" in reply


def test_refused_in_maintenance_and_training():
    box = Gearbox(["awake"])
    reply, _ = call(box, gr.FOCUSING, maintenance=True)
    assert box.posts == [] and "Maintenance" in reply
    box = Gearbox(["meditation"])
    reply, _ = call(box, gr.AWAKE)
    assert box.posts == [] and "training" in reply


def test_not_from_a_voice_session_or_sleep():
    for state in ("listening", "sleep", "transitioning"):
        box = Gearbox([state])
        reply, _ = call(box, gr.FOCUSING)
        assert box.posts == [] and "haven't changed gears" in reply


def test_already_there():
    box = Gearbox(["focusing"])
    reply, _ = call(box, gr.FOCUSING)
    assert box.posts == [] and reply.startswith("I'm already in gear 2")


def test_confirmed_shift_says_done():
    box = Gearbox(["awake", "transitioning", "transitioning", "focusing"])
    reply, tokens = call(box, gr.FOCUSING)
    assert box.posts == ["/consciousness/focusing"]
    assert reply.startswith("Done: I'm in gear 2") and any("Shifting to gear 2" in str(t) for t in tokens)


def test_release_and_park_use_their_routes():
    box = Gearbox(["focusing", "awake"])
    assert call(box, gr.AWAKE)[0].startswith("Done: I'm in gear 1") and box.posts == ["/consciousness/awake"]
    box = Gearbox(["awake", "parked"])
    assert call(box, gr.PARKED)[0].startswith("Done: I'm parked") and box.posts == ["/consciousness/park"]


def test_resting_gear_is_read_not_changed():
    box = Gearbox(["focusing", "awake"], resting="awake")
    reply, _ = call(box, gr.RESTING)
    assert box.posts == ["/consciousness/awake"] and reply.startswith("Done")


def test_unfinished_shift_never_claims_the_gear():
    box = Gearbox(["awake", "transitioning"])
    reply, _ = call(box, gr.FOCUSING)
    assert "hasn't finished" in reply and "Done" not in reply and "changing gears" in reply


def test_gearbox_refusal_is_reported():
    box = Gearbox(["awake"], answer={"ok": False, "error": "maintenance mode active", "state": "suppressed"})
    reply, _ = call(box, gr.FOCUSING)
    assert "maintenance" in reply and "Done" not in reply
    box = Gearbox(["awake"], answer={"ok": False, "error": "HTTP 501"})
    reply, _ = call(box, gr.FOCUSING)
    assert "refused" in reply and "HTTP 501" in reply and "still in gear 1" in reply


def test_unreadable_gear_changes_nothing():
    box = Gearbox([None])
    reply, _ = call(box, gr.FOCUSING)
    assert box.posts == [] and "couldn't read" in reply


def test_candidate_never_drives_the_gearbox(monkeypatch):
    monkeypatch.setenv("GAIA_IS_CANDIDATE", "1")
    box = Gearbox(["awake"])
    reply, _ = call(box, gr.FOCUSING)
    assert box.posts == [] and "candidate" in reply


def test_operator_verified_needs_the_signature():
    set_speaker("test-session-zz7", {"operator": True, "verified": False})
    assert not gr.operator_verified("test-session-zz7")
    set_speaker("test-session-zz7", {"operator": True, "verified": True})
    assert gr.operator_verified("test-session-zz7")
    set_speaker("test-session-zz8", {"operator": False, "verified": True})
    assert not gr.operator_verified("test-session-zz8")
    assert not gr.operator_verified("test-session-none")


def test_speaker_marks_whether_the_operator_was_signed(monkeypatch):
    monkeypatch.setenv("OPERATOR_IDENTITY_MODE", "log")
    signed = speaker("web", "test-session-w1", {"transport_verified": True})
    unsigned = speaker("web", "test-session-w2", {})
    assert signed["operator"] is True and signed["verified"] is True
    assert unsigned["operator"] is True and unsigned["verified"] is False
    other = speaker("discord", "test-session-d1", {"user_id": "1234", "author_name": "Robin"})
    assert "operator" not in other and "verified" not in other


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("GEAR_REQUEST_ENABLED", raising=False)
    assert not gr.enabled()
    monkeypatch.setenv("GEAR_REQUEST_ENABLED", "1")
    assert gr.enabled()


@pytest.mark.parametrize("text", ["At ease.", "at ease, GAIA", "Stand down"])
def test_at_ease_is_the_release_to_gear_1(text):
    assert gr.parse(text) == gr.AWAKE


@pytest.mark.parametrize("text", ["Are you at ease?", "I feel at ease today with how things are going"])
def test_at_ease_in_other_senses_is_left_alone(text):
    assert gr.parse(text) is None


@pytest.mark.parametrize("text", ["Ok, what about now? Can you shift now?", "Try again", "shift now please"])
def test_a_retry_means_the_last_gear_asked_for(text):
    gr._last.clear()
    gr.note_request("s-retry", gr.FOCUSING, clock=lambda: 1000.0)
    assert gr.retry_target(text, "s-retry", clock=lambda: 1100.0) == gr.FOCUSING


def test_a_retry_needs_a_recent_request_in_this_conversation():
    gr._last.clear()
    assert gr.retry_target("Can you shift now?", "s-none") is None
    gr.note_request("s-old", gr.FOCUSING, clock=lambda: 0.0)
    assert gr.retry_target("Can you shift now?", "s-old", clock=lambda: 10_000.0) is None
    gr.note_request("s-other", gr.FOCUSING, clock=lambda: 0.0)
    assert gr.retry_target("What about now?", "s-elsewhere", clock=lambda: 10.0) is None


def test_other_talk_with_now_is_not_a_retry():
    gr._last.clear()
    gr.note_request("s-x", gr.FOCUSING, clock=lambda: 0.0)
    assert gr.retry_target("Let's go back to the story now and see what the harbour chief does next.",
                           "s-x", clock=lambda: 5.0) is None
