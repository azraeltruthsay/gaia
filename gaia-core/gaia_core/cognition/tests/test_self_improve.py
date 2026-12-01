"""self_improve: gaps -> topics -> study -> training -> approval (2026-11-20)."""
import json

import pytest
import yaml

from gaia_core.cognition import learning_gaps, self_improve as si


@pytest.fixture
def shared(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path / "shared"))
    repo = tmp_path / "repo"
    (repo / si.CURRICULUM).mkdir(parents=True)
    (repo / si.CURRICULUM / "syllabus.yaml").write_text(
        "subject: PE\nslug: professional_engineering\nunits:\n  Fundamentals:\n    - {topic: Statics, url: \"https://en.wikipedia.org/wiki/Statics\"}\n")
    monkeypatch.setattr(si, "REPO", repo)
    monkeypatch.setattr(si, "STUDY_DIR", str(tmp_path / "study"))
    (tmp_path / "study").mkdir()
    (tmp_path / "study" / "pairs.jsonl").write_text("")
    return repo


def test_plan_and_page(monkeypatch):
    topics = si.plan_topics([{"question": "What is the Rational Method peak flow?", "kind": "not_found"}],
                            lambda m: "THOUGHT: hydrology.\nTOPICS: Rational method; Peak discharge")
    assert topics == ["Rational method", "Peak discharge"]

    def call(method, params, timeout=0):
        if method == "web_search":
            return {"result": {"results": [{"url": "https://example.com/x"}, {"url": "https://en.wikipedia.org/wiki/Peak"}]}}
        return {"result": {"ok": True, "content": "x" * 2000}}
    assert si.find_page("Peak discharge", call) == "https://en.wikipedia.org/wiki/Peak"


def test_syllabus_addition_is_valid_yaml(shared):
    n = si.add_to_syllabus([{"topic": "Rational method", "url": "https://en.wikipedia.org/wiki/R",
                             "why": 'She said "Q = CiA" wrong'}], shared / si.CURRICULUM / "syllabus.yaml")
    syl = yaml.safe_load((shared / si.CURRICULUM / "syllabus.yaml").read_text())
    unit = [k for k in syl["units"] if k.startswith("Self-directed")][0]
    assert n == 1 and syl["units"][unit][0]["topic"] == "Rational method"


def test_stages(shared, monkeypatch):
    for q in ("What is the rational method?", "What is a unit hydrograph?", "How is peak flow estimated?"):
        learning_gaps.note(q, "not_found", "s")
    monkeypatch.setattr(si, "find_page", lambda t, call=None: f"https://en.wikipedia.org/wiki/{t.replace(' ', '_')}")
    started = []
    monkeypatch.setattr(si, "_start_study", lambda st: started.append(1))
    st = si.tick(lambda m: "TOPICS: Rational method; Unit hydrograph")
    assert st["stage"] == "studying" and started and st["planned"] == ["Rational method", "Unit hydrograph"]
    # study produced enough pairs -> training requested
    monkeypatch.setattr(si, "_pairs_count", lambda: st["pairs_before"] + 25)
    calls = []
    monkeypatch.setattr(si, "_http", lambda method, url, body=None, timeout=30:
                        calls.append((method, url, body)) or {"ok": True})
    st = si.tick()
    assert st["stage"] == "training" and calls[-1][0] == "POST"
    # the run finished with a pass -> awaiting, approval requested once
    from gaia_common.utils import adapter_registry as ar
    monkeypatch.setattr(ar, "pending", lambda slot="engineering": {"name": "pe_v7"})
    monkeypatch.setattr(si, "_http", lambda method, url, body=None, timeout=30: {
        "running": False, "last_run": {"started": st["training_started"] + 1, "outcome": "proposed",
                                       "candidate": "pe_v7", "decision": {"action": "proposed", "verdict": ["pass  x"]}}})
    asked = []
    monkeypatch.setattr(si, "approver_session", lambda: "discord_dm_1")
    monkeypatch.setattr(si, "request_approval", lambda slot, name, verdict, session: asked.append(name) or "a1")
    st = si.tick()
    assert st["stage"] == "awaiting" and asked == ["pe_v7"]
    assert si.tick()["stage"] == "awaiting" and asked == ["pe_v7"]      # not asked again within the day


def test_a_listed_page_is_not_added_again(tmp_path):
    from gaia_core.cognition.self_improve import add_to_syllabus
    import yaml
    syl = tmp_path / "syllabus.yaml"
    syl.write_text('units:\n  Basics:\n    - {topic: Health Physics, url: "https://en.wikipedia.org/wiki/Health_physics"}\n')
    e = [{"topic": "Health Physics", "url": "https://en.wikipedia.org/wiki/Health_physics", "why": "q"},
         {"topic": "Statics", "url": "https://en.wikipedia.org/wiki/Statics", "why": "q"}]
    assert add_to_syllabus(e, syl) == 1
    assert add_to_syllabus(e, syl) == 0
    units = yaml.safe_load(syl.read_text())["units"]
    assert sum(len(v) for v in units.values()) == 2


import pytest  # noqa: E402


@pytest.mark.parametrize("q", [
    "Which user's open issues do you want to see?", "Are you able to access this folder ?",
    "How does your palatial memory work?", "Which LoRA adapters are currently loaded?",
    "Can you see if you can access Kanka? If so can you find the character entries?",
    "Azrael: What's the name of the tool for marking a domain as trusted in the web tool set?",
    "What's the priority order for these requests? Andy wants Blogett.pdf from the welding folder"])
def test_not_study_material(q):
    from gaia_core.cognition.self_improve import study_material
    assert not study_material(q)


@pytest.mark.parametrize("q", [
    "A source reads 400 mR/hr at 2 m. What is the rate at 4 m behind 3 half-value layers?",
    "GAIA, what code year of the IBC has Washington adopted?",
    "How is flow in an open channel computed?", "What limits memory bandwidth in a DDR5 bus?",
    "What issues come up when curing concrete in cold weather?"])
def test_study_material(q):
    from gaia_core.cognition.self_improve import study_material
    assert study_material(q)
