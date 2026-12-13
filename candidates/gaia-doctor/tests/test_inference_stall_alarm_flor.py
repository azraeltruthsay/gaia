"""flor: the doctor alarms while an engine reports a stalled stream, and
clears the alarm once it moves."""
import io
import json
from unittest.mock import patch

import doctor


def _health(stream):
    return io.BytesIO(json.dumps({"status": "ok", **({"stream": stream} if stream else {})}).encode())


def _run(prime=None, core=None, alarmed=False):
    (doctor._alarmed_services.add if alarmed else doctor._alarmed_services.discard)("inference_stall")
    raised = []

    def fake(url, timeout=5):
        return _health(prime if "gaia-prime" in url else core)

    with patch.object(doctor, "urlopen", side_effect=fake), \
         patch.object(doctor, "raise_alarm", side_effect=lambda k, m: raised.append((k, m))):
        doctor._check_inference_stall()
    return raised


def test_stalled_prime_alarms():
    raised = _run(prime={"for_s": 330, "no_token_for_s": 330, "chunks": 0, "stalled": True})
    assert raised and raised[0][0] == "inference_stall"
    assert "prime: no first token for 330s" in raised[0][1]


def test_moving_streams_and_idle_engines_are_quiet():
    assert _run(prime={"for_s": 40, "no_token_for_s": 0.2, "chunks": 300, "stalled": False}) == []
    assert _run() == []


def test_alarm_clears_when_it_moves():
    assert _run(alarmed=True) == []
    assert "inference_stall" not in doctor._alarmed_services


def test_unreachable_engine_is_not_a_stall():
    doctor._alarmed_services.discard("inference_stall")
    with patch.object(doctor, "urlopen", side_effect=OSError("down")), \
         patch.object(doctor, "raise_alarm") as ra:
        doctor._check_inference_stall()
    ra.assert_not_called()
