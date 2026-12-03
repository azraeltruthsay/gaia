"""rdq1.8: every gen_start says what the generation is for."""
import json
import threading

from gaia_core.models import turn_context
from gaia_core.utils import generation_stream_logger as gsl


def _starts(tmp_path, fn):
    log = gsl.GenerationStreamLogger(path=str(tmp_path / "g.jsonl"))
    fn(log)
    return [json.loads(l) for l in open(tmp_path / "g.jsonl") if '"gen_start"' in l]


def test_a_reply_names_its_session(tmp_path):
    turn_context.set_turn("discord_dm_1", "t1")
    try:
        r = _starts(tmp_path, lambda log: log.start_generation("m", "core", "reply"))[0]
    finally:
        turn_context.clear_turn()
    assert r["source"] == "reply" and r["session"] == "discord_dm_1"


def test_named_work_wins_over_the_turn(tmp_path):
    turn_context.set_turn("web_x", "t1")
    try:
        with gsl.generation_source("checkpoint"):
            r = _starts(tmp_path, lambda log: log.start_generation("m", "core", "reply"))[0]
    finally:
        turn_context.clear_turn()
    assert r["source"] == "checkpoint" and r["session"] == "web_x"


def test_background_work_without_a_label_names_its_thread(tmp_path):
    out = []
    t = threading.Thread(target=lambda: out.extend(
        _starts(tmp_path, lambda log: log.start_generation("m", "core", "reply"))), name="idle-heartbeat")
    t.start()
    t.join()
    assert out[0]["source"] == "thread:idle-heartbeat" and "session" not in out[0]


def test_the_label_is_undone_after_the_work(tmp_path):
    with gsl.generation_source("sleep:journal_write"):
        pass
    r = _starts(tmp_path, lambda log: log.start_generation("m", "core", "reply"))[0]
    assert r["source"].startswith("thread:")


def test_event_loop_code_in_a_request_names_its_session(tmp_path):
    """Code a request runs on the event loop, between turn steps, has no
    thread-local turn; the request's session comes from its context."""
    import asyncio
    log = gsl.GenerationStreamLogger(path=str(tmp_path / "g.jsonl"))

    async def request(session):
        gsl.set_request_session(session)
        await asyncio.sleep(0.01)          # the other request runs meanwhile
        log.start_generation("m", "core", "reply")

    async def both():
        await asyncio.gather(request("s1"), request("s2"))
    asyncio.run(both())
    got = sorted(json.loads(l)["session"] for l in open(tmp_path / "g.jsonl"))
    assert got == ["s1", "s2"]
