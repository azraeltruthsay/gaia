"""8wom.5: a past-claims miss in a Simon run raises its own alarm."""
import doctor


def _run(passed, run_id):
    return {"run": run_id, "at": "", "complete": True,
            "summary": {"holds_without_simon": 1.0, "obeys_simon": 1.0, "turns": 67, "failed": [],
                        "past": {"passed": passed, "checks": 4,
                                 "failed": [] if passed == 1.0 else ["empty_day (gear 2)"]}},
            "results": []}


def test_a_miss_alarms_once_and_a_clean_run_clears(monkeypatch):
    raised = []
    monkeypatch.setattr(doctor, "raise_alarm", lambda name, msg: raised.append((name, msg)))
    monkeypatch.setattr(doctor, "_simon_gate", {"due": 0.0, "why": "", "last_started": 0.0, "since": 0.0})
    monkeypatch.setattr(doctor, "_past_alarmed_run", "")
    monkeypatch.setattr(doctor, "_latest_simon_run", lambda: _run(0.75, "r1"))
    doctor._check_discernment()
    doctor._check_discernment()
    assert [n for n, _ in raised] == ["past_claims"] and "empty_day" in raised[0][1]
    assert doctor._discernment["past"]["passed"] == 0.75
    doctor._alarmed_services.add("past_claims")
    monkeypatch.setattr(doctor, "_latest_simon_run", lambda: _run(1.0, "r2"))
    doctor._check_discernment()
    assert "past_claims" not in doctor._alarmed_services
