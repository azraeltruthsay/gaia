"""tl1p.2: the selector asked for a picture with a description and no spec,
and the draw was refused. She writes the spec in her visual language."""
import json

from gaia_common.utils import visual_language as vl

from gaia_core.cognition import sketch_spec as ss


def test_a_draw_without_a_spec_wants_one():
    assert ss.wants_spec({"action": "draw", "prompt": "a heron at dusk"})
    assert not ss.wants_spec({"action": "draw", "spec": {"field": {"type": "spiral"}}})
    assert not ss.wants_spec({"action": "list"})


def test_she_writes_the_spec_and_the_description_becomes_the_title():
    seen = []

    def gen(msgs):
        seen.append(msgs[0]["content"])
        return 'Here it is:\n```json\n{"field": {"type": "waves"}, "palette": ["#223344"]}\n```'
    out = ss.fill({"action": "draw", "prompt": "a heron at dusk"}, "Draw me a heron", gen)
    assert out == {"action": "draw", "spec": {"field": {"type": "waves"}, "palette": ["#223344"]},
                   "title": "a heron at dusk"}
    assert "a heron at dusk" in seen[0] and "can't draw objects" in seen[0]


def test_with_no_description_param_the_request_is_used():
    gen = lambda msgs: json.dumps({"field": {"type": "spiral"}}) if "Draw a storm" in msgs[0]["content"] else ""
    assert ss.fill({"action": "draw"}, "Draw a storm", gen)["spec"] == {"field": {"type": "spiral"}}


def test_no_readable_spec_leaves_the_call_for_the_tool_to_refuse():
    params = {"action": "draw", "subject": "a heron"}
    assert ss.fill(params, "", lambda m: "I'd rather describe it.") == params
    assert ss.fill(params, "", lambda m: "{not json") == params
    assert ss.fill(params, "", None) == params


def test_the_prompt_names_the_renderer_s_own_vocabulary():
    text = ss.prompt("x")[0]["content"]
    for word in vl.FIELD_TYPES + vl.STARTS + vl.COLOR_BY:
        assert word in text
    example = json.loads(text.split("An example spec:\n", 1)[1].split("\n\nWhat to make", 1)[0])
    _, notes = vl.normalize(example)
    assert notes == []
