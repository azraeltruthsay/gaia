"""8ebr.1: Core's compact prompt carries her body as felt lines."""
from gaia_common.protocols.cognition_packet import CognitionPacket, Content, DataField, Intent
from gaia_core.utils.prompt_builder import _assemble_from_packet, body_sense_lines

WORLD = "\n".join([
    "Clock: 2026-12-04 15:04:50 UTC",
    "Body: running easy",
    "Lifecycle: active",
    "Wellness: a little off — immune system flagged a concern (introspect_logs for detail).",
    "Minds: Core is Gemma4-12B (on the GPU, generating); Prime is Qwen3-VL-8B (on the CPU, watching).",
    "Machine: NVIDIA GeForce RTX 5080 with 15.9 GB",
    "Uptime: 86400s | load 1.5 | mem 30%",
])


def test_only_felt_lines():
    out = body_sense_lines(WORLD)
    assert "Body: running easy" in out and "Minds: Core is Gemma4-12B" in out and "Lifecycle: active" in out
    assert "Uptime" not in out and "Clock" not in out


def _prompt(intent):
    q = "How are you doing physically right now?"
    pkt = CognitionPacket(content=Content(original_prompt=q), intent=Intent(user_intent=intent))
    pkt.content.data_fields.append(DataField(key="world_state_snapshot", value=WORLD, type="text"))
    return "\n".join(m["content"] for m in _assemble_from_packet(pkt, kv_prefix_active=True)
                     if isinstance(m.get("content"), str))


def test_the_kv_prefix_path_carries_her_body():
    text = _prompt("identity")
    assert "loaded from KV cache prefix" in text
    assert "Body: running easy" in text and "Minds: Core is Gemma4-12B" in text
    assert "Uptime: 86400s" not in text


def test_a_casual_turn_keeps_only_what_the_trim_left():
    text = _prompt("chat")
    assert "Body: running easy" in text and "Lifecycle: active" in text
    assert "Wellness: a little off" in text   # a concern reaches a casual turn (8ebr.3)
    assert "Uptime: 86400s" not in text


def test_a_tier_name_is_not_shown_as_persona():
    from gaia_common.protocols.cognition_packet import Header, Persona, PersonaRole
    pkt = CognitionPacket(content=Content(original_prompt="hi"), intent=Intent(user_intent="identity"))
    try:
        pkt.header = Header(datetime="", session_id="s", packet_id="p", sub_id="001", parent_packet_id=None,
                            lineage=[], persona=Persona(identity_id="gaia", persona_id="prime",
                                                        role=PersonaRole.DEFAULT))
    except TypeError:
        return
    text = "\n".join(m["content"] for m in _assemble_from_packet(pkt, kv_prefix_active=True)
                     if isinstance(m.get("content"), str))
    assert "Persona: prime" not in text


def test_changes_line_reaches_the_compact_prompt():
    out = body_sense_lines(WORLD + "\nChanges (last hour): I was restarted at 7:02 AM.")
    assert "I was restarted at 7:02 AM" in out
