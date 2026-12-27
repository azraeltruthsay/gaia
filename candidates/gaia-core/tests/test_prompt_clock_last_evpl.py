"""evpl: Prime's system prompt held the clock ~400 tokens in ("Current
time: 14:52") and the World State ("Clock:", "Changes (last hour)") ~780 in.
The minute changed between turns, and gaia_cpp reuses KV in 512-token steps
from the first token that differs: two turns two minutes apart reused 0 of
~1700 tokens. The clock now comes last."""
import time


def _packet(clock):
    from gaia_common.protocols.cognition_packet import CognitionPacket, Content, DataField, Intent
    ws = f"Clock: 2026-12-26 {clock} UTC\nBody: running easy\nChanges (last hour): none"
    return CognitionPacket(
        content=Content(original_prompt="Which plant flowers longest?", data_fields=[DataField(
            key="world_state_snapshot", type="text", source="test", value=ws)]),
        intent=Intent(user_intent="question"))


def _system(monkeypatch, clock):
    from gaia_core.utils import prompt_builder
    real = time.strftime
    monkeypatch.setattr(time, "strftime", lambda f, t=None: f"2026-12-26 {clock} UTC"
                        if "%H:%M" in f else (real(f, t) if t else real(f)))
    return prompt_builder.build_from_packet(_packet(clock))[0]["content"]


def test_two_turns_a_minute_apart_differ_only_at_the_end(monkeypatch):
    a, b = _system(monkeypatch, "14:52"), _system(monkeypatch, "14:54")
    first = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    tail = a[a.rfind("\n\n") + 2:] if "World State" not in a else a[a.rfind("World State"):]
    assert first >= len(a) - len(tail) - 1, (first, len(a), a[first - 80:first + 40])
    assert "14:52" in tail


def test_she_still_has_the_time(monkeypatch):
    assert "14:52" in _system(monkeypatch, "14:52")


def test_volatile_sections_go_last_in_order():
    from gaia_core.utils.prompt_builder import volatile_last
    text = ("Persona: prime\n\nCURRENT USER GOAL: plants\n\nRULES: be honest\n\n"
            "World State (compact):\nClock: 15:28\n\n---\nDELIBERATION:\nthink briefly\n\n---\nYou have these tools")
    assert volatile_last(text) == ("Persona: prime\n\nRULES: be honest\n\n---\nDELIBERATION:\nthink briefly\n\n"
                                   "---\nYou have these tools\n\nCURRENT USER GOAL: plants\n\n"
                                   "World State (compact):\nClock: 15:28")
    assert volatile_last("Persona: prime\n\nRULES: x") == "Persona: prime\n\nRULES: x"


def test_deliberation_puts_them_after_its_instructions_and_tools():
    """The live order (2026-12-26): goal at 3360 chars, World State at 3808,
    then 2800 chars of instructions and tools that never change."""
    from gaia_core.cognition.deliberation import deliberate
    seen = {}

    class Pool:
        def acquire_model(self, role):
            return object()

        def release_model(self, role):
            pass

        def forward_to_model(self, role, **kw):
            seen["system"] = kw["messages"][0]["content"]
            return {"choices": [{"message": {"content": "Beach grass.", "reasoning_content": "ok"}}]}

    sys_text = "Persona: prime\n\nCURRENT USER GOAL: plants\n\nWorld State (compact):\nClock: 15:28"
    deliberate("Which needs least water?", [{"role": "system", "content": sys_text},
                                             {"role": "user", "content": "Which needs least water?"}],
               Pool(), model_role="prime", persist=False, offer_tools=True, casual=True)
    system = seen["system"]
    assert system.index("DELIBERATION") < system.index("CURRENT USER GOAL") < system.index("World State")
    assert system.rstrip().endswith("Clock: 15:28")


def test_her_affect_lines_go_last_too():
    """Live 2026-12-26: 'Inner weather: ..., drawn toward thanks would any of
    them attract bees.' under Traits, ~50 tokens in, changed every turn."""
    from gaia_core.utils.prompt_builder import volatile_last
    text = ("Traits: curiosity: 0.7\nInner weather: drawn toward the bees.\n\nRULES: be honest\n\n"
            "CURRENT USER GOAL: bees")
    assert volatile_last(text) == ("Traits: curiosity: 0.7\n\nRULES: be honest\n\n"
                                   "Inner weather: drawn toward the bees.\n\nCURRENT USER GOAL: bees")
    stats = "Current Affect (feels): curious=0.55\nCurrent Affect (drives): novelty=0.71\n\nRULES: x"
    assert volatile_last(stats) == ("RULES: x\n\nCurrent Affect (feels): curious=0.55\n"
                                    "Current Affect (drives): novelty=0.71")


def test_volatile_last_is_idempotent():
    from gaia_core.utils.prompt_builder import volatile_last
    text = ("Traits: x\nInner weather: drawn toward bees.\n\nCURRENT USER GOAL: g\n\nRULES: r\n\n"
            "World State (compact):\nClock: 1")
    once = volatile_last(text)
    assert volatile_last(once) == once


def test_the_compact_paths_clock_line_goes_last_3sqy():
    from gaia_core.utils.prompt_builder import volatile_last
    text = ("[System identity and rules loaded from KV cache prefix]\n"
            "Current time: 2026-12-27 00:51 UTC\nRole: Default\n\n— Architecture (factual): steady")
    out = volatile_last(text)
    assert out.startswith("[System identity and rules loaded from KV cache prefix]\nRole: Default\n\n— Arch")
    assert out.endswith("Current time: 2026-12-27 00:51 UTC")
    assert volatile_last(out) == out


def test_her_body_lines_go_last_but_the_machine_stays_yj81():
    from gaia_core.utils.prompt_builder import volatile_last
    text = ("[System identity and rules loaded from KV cache prefix]\nRole: Default\n\n"
            "Body: running easy\nLifecycle: active (phase: none)\n"
            "Changes (last hour): my minds changed places at 10:46 PM PST.\n"
            "Machine: a GPU with 16 GB\n\n— Architecture (factual): steady")
    out = volatile_last(text)
    assert out.index("Machine: a GPU") < out.index("— Architecture") < out.index("Body: running easy")
    assert out.endswith("Changes (last hour): my minds changed places at 10:46 PM PST.")
    assert volatile_last(out) == out


def test_the_session_canary_goes_last_and_stays_in_the_system_prompt_yj81():
    from gaia_core.utils.prompt_builder import volatile_last
    text = ("GAIA PERSONA ANCHOR: be yourself.\n\n— This is casual conversation —\nBe warm.\n"
            "[CANARY:f721de5f6a15]\n\nPersona: prime\nRole: Default")
    out = volatile_last(text)
    assert out.endswith("[CANARY:f721de5f6a15]")
    assert out.index("Role: Default") < out.index("[CANARY:")
    assert volatile_last(out) == out


def test_the_tiny_paths_clock_goes_last_and_its_rules_stay_yj81():
    from gaia_core.utils.prompt_builder import volatile_last
    text = ("[System identity and rules loaded from KV cache prefix]\nRole: Default\n\n"
            "You are GAIA, created by Azrael. Sovereign AI.\nClock: 8:09 AM PST, Sunday December 27, 2026\n"
            "Rules: Answer topics directly.\n\n— Architecture (factual): steady")
    out = volatile_last(text)
    assert "Sovereign AI.\nRules: Answer topics directly." in out
    assert out.endswith("Clock: 8:09 AM PST, Sunday December 27, 2026")
    assert volatile_last(out) == out


def test_the_here_and_now_block_goes_last_whole_yj81():
    from gaia_core.utils.prompt_builder import volatile_last
    here = ("[Here & Now]\nYou run on this workstation.\nSunday 2026-12-27, 8:50 AM PST (morning)\n"
            "Awake for 10m. Last sleep: <1m.\nState: ACTIVE for 10m.")
    text = "GAIA PERSONA ANCHOR: be yourself.\n\n" + here + "\n\nEpistemic rules: say what you know.\n\nRole: Default"
    out = volatile_last(text)
    assert out.endswith(here)
    assert out.index("Epistemic rules") < out.index("[Here & Now]")
    assert out.index("Role: Default") < out.index("[Here & Now]")
    assert volatile_last(out) == out
