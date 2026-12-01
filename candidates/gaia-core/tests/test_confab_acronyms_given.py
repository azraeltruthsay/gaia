"""Acronyms she was given aren't counted as invented (2026-11-30)."""
from gaia_core.cognition.deliberation import _detect_confabulation

PLAN = "Pull signatures from OWASP. Parallelize on the AMD Ryzen. Prime is Qwen3-VL."
PROMPT = "Machine: NVIDIA GeForce RTX 5080; AMD Ryzen 9 9950X3D\nMinds: Prime Qwen3-VL-8B"


def test_acronyms_from_her_prompt_are_grounded():
    assert _detect_confabulation(PLAN, PROMPT) == []


def test_unknown_acronyms_still_flag():
    assert _detect_confabulation("The VPU feeds the DPU via the QXR bus.", PROMPT)


def test_without_a_prompt_behaves_as_before():
    assert _detect_confabulation("The VPU feeds the DPU via the QXR bus.")
