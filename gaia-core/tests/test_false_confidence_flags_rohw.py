"""rohw (2027-01-02): a game-dev how-to got the low-confidence label for
ordinary acronyms, and the observer read example code names as missing files."""
from gaia_core.cognition.deliberation import _detect_confabulation
from gaia_core.utils.stream_observer import StreamObserver

REPLY = ("Give the agent a specific interface: `CombatManager.process_turn(attacker, defender)`. "
         "Agents are good at NPC logic, GLSL/Godot shader code and UI listeners; NPC behaviour trees "
         "and HUD layout too. Use an input/output contract, and keep it and/or small.")


def test_ordinary_acronyms_are_not_a_burst():
    assert _detect_confabulation(REPLY) == []


def test_invented_acronyms_still_flag():
    assert _detect_confabulation("The VPU feeds the DPU via the QXR bus.")


def test_a_repeated_acronym_counts_once():
    assert _detect_confabulation("QXR then QXR then QXR and the VPU.") == []


def _paths(text):
    obs = object.__new__(StreamObserver)
    return [r["reference"] for r in obs._validate_code_paths(text)]


def test_example_names_and_slash_pairs_are_not_paths():
    assert _paths(REPLY) == []


def test_real_looking_paths_are_still_checked():
    text = ("See gaia_core/cognition/missed_sweep.py, knowledge/my_dir, ./scripts/run.sh, "
            "/models/core.gguf and config.json.")
    got = _paths(text)
    for p in ("gaia_core/cognition/missed_sweep.py", "knowledge/my_dir", "models/core.gguf", "config.json"):
        assert p in got, (p, got)
    assert any(p.endswith("scripts/run.sh") for p in got)
