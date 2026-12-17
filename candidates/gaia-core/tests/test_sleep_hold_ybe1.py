"""ybe1: a practice run holds her sleep tasks; the hold expires on its own."""
from gaia_core.cognition import sleep_hold


def test_hold_expires_and_releases():
    h = sleep_hold.hold(600, "practice", "test")
    assert h["reason"] == "practice" and sleep_hold.held(now=h["at"] + 599)
    assert sleep_hold.held(now=h["at"] + 601) is None
    sleep_hold.hold(600)
    assert sleep_hold.hold(0) is None and sleep_hold.held() is None


def test_one_request_holds_at_most_an_hour():
    h = sleep_hold.hold(10 ** 6)
    assert h["until"] - h["at"] == sleep_hold.MAX_S
    sleep_hold.hold(0)


def test_scheduler_starts_nothing_while_held():
    from gaia_core.cognition.sleep_task_scheduler import SleepTaskScheduler
    s = SleepTaskScheduler.__new__(SleepTaskScheduler)
    sleep_hold.hold(60)
    try:
        assert s.get_next_task() is None
    finally:
        sleep_hold.hold(0)
