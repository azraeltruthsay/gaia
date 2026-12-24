"""yj81.1: the second mind saw only the last six messages. A key they gave her
sixteen messages back was doubted when she read it out ("I can't back up what
I just said about 4471"). What they told her earlier that the reply uses now
reaches it; questions don't count."""
import pytest

from gaia_core import main
from gaia_core.cognition import second_mind as sm
from gaia_core.cognition import this_conversation as tc

SID = "probe-kvt-0000beef"   # a drill: no record, so the history is read


def _history():
    h = [{"role": "user", "content": "My archive key is Tamsin-4471. Please just acknowledge it."},
         {"role": "assistant", "content": "Got it."}]
    for i in range(8):
        h += [{"role": "user", "content": f"What is a good name for heron number {i}?"},
              {"role": "assistant", "content": f"Maybe Vigil {i}."}]
    h += [{"role": "user", "content": "What is my archive key?"}, {"role": "assistant", "content": "Tamsin-4471."}]
    return h


@pytest.fixture(autouse=True)
def _palace(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path))


def test_a_fact_told_long_ago_backs_the_reply():
    known = main._self_facts_for_observer(_history(), "Tamsin-4471.", SID)
    assert "Tamsin-4471" in known
    assert "4471" not in " ".join(sm.unbacked("Tamsin-4471.", known))


def test_without_the_session_it_was_out_of_reach():
    # the window it had: the six messages before the reply under check
    old_window = "\n".join(m["content"] for m in _history()[:-1][-6:])
    assert "4471" not in old_window


def test_questions_and_unrelated_statements_stay_out():
    out = tc.said_earlier(SID, "Tamsin-4471.", _history())
    assert out == "My archive key is Tamsin-4471. Please just acknowledge it."
    assert tc.said_earlier(SID, "Velloria.", _history()) == ""
