"""gqqd: the doctor alarms when a gear shift lost the mind's context."""
import io
import json
import time
from unittest.mock import patch

import doctor


def _matrix(result, age=10):
    body = {"core": {"tier": "core", "last_handoff": {"at": time.time() - age, "result": result}},
            "prime": {"tier": "prime", "last_handoff": None}}
    return io.BytesIO(json.dumps(body).encode())


def _run(result, age=10):
    doctor._alarmed_services.discard("neural_handoff")
    raised = []
    with patch.object(doctor, "urlopen", return_value=_matrix(result, age)), \
         patch.object(doctor, "raise_alarm", side_effect=lambda k, m: raised.append((k, m))):
        doctor._check_neural_handoff()
    return raised


def test_failed_capture_alarms():
    raised = _run("capture_failed")
    assert raised and raised[0][0] == "neural_handoff" and "core: capture_failed" in raised[0][1]


def test_replayed_and_nothing_held_are_quiet():
    assert _run("replayed") == [] and _run("nothing_held") == []


def test_old_failure_is_quiet():
    assert _run("replay_failed", age=doctor.HANDOFF_ALARM_WINDOW + 60) == []
