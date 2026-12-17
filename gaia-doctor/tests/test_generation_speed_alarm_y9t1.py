"""y9t1: the doctor alarms when an engine's recent GPU generations run below
their floor, and clears it when they're back."""
import io
import json
from unittest.mock import patch

import doctor

NOW = 1_000_000.0


def _gen(tok_s, tokens=3000, device="cuda", age=60):
    return {"ts": NOW - age, "tokens": tokens, "tok_s": tok_s, "device": device, "prompt_tokens": 2500,
            "adapter": "prime_thinking_v3", "static_kv": 16384}


def _run(recent, alarmed=False):
    (doctor._alarmed_services.add if alarmed else doctor._alarmed_services.discard)("generation_speed")
    raised = []
    with patch.object(doctor, "urlopen", side_effect=lambda url, timeout=5: io.BytesIO(json.dumps({"recent": recent}).encode())), \
         patch.object(doctor, "raise_alarm", side_effect=lambda k, m: raised.append((k, m))):
        doctor._check_generation_speed(now=NOW)
    return raised


def test_slow_gpu_generations_alarm_with_the_numbers():
    raised = _run([_gen(13.8), _gen(14.1), _gen(13.5)])
    assert raised and raised[0][0] == "generation_speed"
    assert "prime on cuda: 13.8 tok/s" in raised[0][1] and "static KV 16384" in raised[0][1]


def test_fast_short_old_or_cpu_generations_are_quiet():
    assert _run([_gen(31.0), _gen(41.0), _gen(36.0)]) == []
    assert _run([_gen(5.0, tokens=50)] * 5) == []                     # short replies
    assert _run([_gen(5.0, age=7 * 3600)] * 5) == []                  # too old
    assert _run([_gen(5.0, device="cpu")] * 5) == []                  # CPU has no floor here
    assert _run([_gen(13.0), _gen(13.0)]) == []                       # too few to judge


def test_alarm_clears_when_back_up():
    assert _run([_gen(40.0)] * 3, alarmed=True) == []
    assert "generation_speed" not in doctor._alarmed_services


def test_unreachable_engine_is_quiet():
    doctor._alarmed_services.discard("generation_speed")
    with patch.object(doctor, "urlopen", side_effect=OSError("down")), patch.object(doctor, "raise_alarm") as ra:
        doctor._check_generation_speed(now=NOW)
    ra.assert_not_called()
