"""Asked before the PC sleeps (8xr4.2): facts first, asleep is yes, else she decides."""
import json
from datetime import datetime, timedelta, timezone

from gaia_core.cognition import host_sleep as hs
from gaia_core.cognition.sleep_task_scheduler import SleepTask, SleepTaskScheduler

ASLEEP = {"state": "asleep", "current_task": None}
AWAKE = {"state": "active", "current_task": None}


def _c(status=ASLEEP, running=None, due=(), paused=None, others=(), busy=None, gear="sleep",
       answer=None, facts_only=False, seen=None):
    def gen(messages):
        if seen is not None:
            seen.append(messages[-1]["content"])
        return json.dumps(answer) if answer is not None else "not json"
    return hs.consent(2700, gear=gear, sleep_status=status, running=running, due=list(due), paused=paused,
                      others=list(others), busy=busy or {}, hud=lambda: ["Gear: gear 1, awake"],
                      generate=gen, on_gpu=True, facts_only=facts_only)


def test_asleep_with_nothing_running_or_due_is_yes_without_asking():
    seen = []
    out = _c(seen=seen)
    assert out["state"] == "yes" and out["basis"] == "asleep" and not seen


def test_the_facts_say_no_without_asking():
    for kw, word in ((dict(running="codemind_cycle"), "codemind_cycle"),
                     (dict(due=["issue_investigation"]), "about to start"),
                     (dict(others=["a Discord channel"]), "last 15 minutes"),
                     (dict(busy={"Core": 1}), "generating"),
                     (dict(gear="meditation"), "training"),
                     (dict(status={**ASLEEP, "voice_active": True}), "voice"),
                     (dict(status={**AWAKE, "sleep_hold": {"active": True, "reason": "Pim"}}), "hold"),
                     (dict(status={"state": "drowsy"}), "falling asleep"),
                     (dict(status=None), "couldn't be read")):
        seen = []
        out = _c(seen=seen, **kw)
        assert out["state"] == "no" and out["basis"] == "facts" and word in out["reason"], (kw, out)
        assert not seen


def test_a_due_task_doesnt_count_once_paused_by_her_yes():
    assert _c(due=["issue_investigation"], paused={"until": 1})["state"] == "yes"


def test_awake_she_decides_with_what_it_means():
    seen = []
    out = _c(status=AWAKE, gear="awake", seen=seen, answer={"rest": True, "reply": "Fine, nothing needs me."})
    assert out == {"state": "yes", "basis": "asked", "reason": "Fine, nothing needs me.", "retry_after_s": 0}
    assert "WSL shuts down" in seen[0] and "nothing running is kept" in seen[0] and "45 minutes" in seen[0]
    out = _c(status=AWAKE, gear="awake", answer={"rest": False, "reply": "I'm writing something."})
    assert out["state"] == "no" and out["retry_after_s"] == hs.RETRY_AFTER_S
    out = _c(status=AWAKE, gear="awake")                   # no usable answer
    assert out["state"] == "no" and out["basis"] == "asked"


def test_facts_only_rechecks_without_asking():
    seen = []
    assert _c(status=AWAKE, gear="awake", seen=seen, facts_only=True)["state"] == "yes" and not seen


def _sched(monkeypatch):
    monkeypatch.setattr(SleepTaskScheduler, "_register_default_tasks", lambda self: None)
    s = SleepTaskScheduler(config=None)
    quick = SleepTask("quick", "t", 1, True, 1, lambda: None, min_interval_seconds=120)
    real = SleepTask("real", "t", 2, True, 60, lambda: None, min_interval_seconds=600)
    s._tasks = [quick, real]
    return s, quick, real


def test_due_work_counts_only_tasks_that_do_real_work(monkeypatch):
    s, quick, real = _sched(monkeypatch)
    assert s.due_work() == ["quick", "real"]                 # never ran: could be anything
    now = datetime.now(timezone.utc)
    quick.last_run, quick.last_elapsed_s = now - timedelta(seconds=300), 0.0
    real.last_run, real.last_elapsed_s = now - timedelta(seconds=700), 42.0
    assert s.due_work() == ["real"]
    real.last_run = now - timedelta(seconds=60)              # ran a minute ago: not due
    assert s.due_work() == []


def test_pause_stops_new_tasks_until_resumed(monkeypatch):
    s, quick, _ = _sched(monkeypatch)
    s.pause(180, "host sleep consent")
    assert s.paused() and s.get_next_task() is None
    s.resume()
    assert not s.paused() and s.get_next_task() is not None
    s.execute_task(quick)
    assert quick.last_elapsed_s is not None and quick.last_elapsed_s < 1
