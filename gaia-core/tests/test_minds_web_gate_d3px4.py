"""d3px.4: the web gate reads both minds' reading where the embedding isn't sure."""

import pytest

from gaia_core.cognition import intent_shadow as s


def minds(a, b, qa=0.97, qb=0.95):
    return {"minds": 2, "readings": [{"mind": "core_gpu", "source": (a, qa)}, {"mind": "prime_cpu", "source": (b, qb)}]}


def test_both_minds_sure_it_is_about_her_skips_the_web():
    assert s.minds_say_no_web(minds("own", "own"), "How many minds or model tiers do you run on?")


@pytest.mark.parametrize("m", [minds("own", "memory"), minds("own", "web"), minds("own", "own", 0.97, 0.7),
                               {"minds": 1, "readings": [{"source": ("own", 0.99)}]}, None])
def test_disagreement_doubt_or_one_mind_leaves_it_to_the_rest(m):
    assert not s.minds_say_no_web(m, "How many minds do you run on?")


@pytest.mark.parametrize("text", ["Try this www.LinkedIn.com/in/someone", "Didn't he get it from the lady in the lake?",
                                  "No, I'm pretty sure it's Sydney.", "Who is the UK prime minister?"])
def test_links_pushback_and_world_questions_keep_the_web(text):
    assert not s.minds_say_no_web(minds("own", "own"), text)


def test_both_minds_reading_a_lookup_rescues_it_from_the_chitchat_skip():
    assert s.minds_say_look_up(minds("web", "memory", 0.9, 0.85))
    assert not s.minds_say_look_up(minds("web", "own"))
    assert not s.minds_say_look_up(minds("web", "web", 0.9, 0.6))
    assert not s.minds_say_look_up(None)


def test_stage0_skips_when_both_minds_read_no_lookup():
    assert s.minds_say_no_lookup(minds("own", "own")) is True
    assert s.minds_say_no_lookup(minds("own", "memory")) is False
    assert s.minds_say_no_lookup(minds("web", "web")) is False
    assert s.minds_say_no_lookup(minds("own", "own", 0.95, 0.7)) is False
    assert s.minds_say_no_lookup({"minds": 1, "readings": [{"source": ("own", 0.99)}]}) is None
    assert s.minds_say_no_lookup(None) is None


def _pkt(acts, conf, minds_n=2):
    from types import SimpleNamespace
    return SimpleNamespace(intent=SimpleNamespace(reading={"minds": minds_n, "each": {"act": acts}, "conf": {"act": conf}}))


def test_social_mode_follows_the_reading():
    from gaia_core.utils.prompt_builder import talk_by_reading
    assert talk_by_reading(_pkt(["talk", "talk"], 0.95)) is True
    assert talk_by_reading(_pkt(["talk", "answer"], 0.95)) is False      # "What's the boiling point of tungsten?"
    assert talk_by_reading(_pkt(["talk", "talk"], 0.5)) is False
    assert talk_by_reading(_pkt(["talk"], 0.99, minds_n=1)) is None
    from types import SimpleNamespace
    assert talk_by_reading(SimpleNamespace(intent=SimpleNamespace(reading=None))) is None


def _both(act, src, q=0.95):
    return {"minds": 2, "readings": [{"act": (act, q), "source": (src, q)}, {"act": (act, q), "source": (src, q)}]}


def test_selector_skipped_only_for_confident_conversation():
    assert s.minds_say_just_talk(_both("talk", "own")) is True
    assert s.minds_say_just_talk(_both("talk", "live")) is False      # "go take a nap"
    assert s.minds_say_just_talk(_both("answer", "own")) is False
    assert s.minds_say_just_talk(_both("talk", "own", 0.85)) is False
    assert s.minds_say_just_talk(None) is None


def test_router_skip_uses_its_own_floor():
    m = minds("own", "own", 0.85, 0.85)
    assert s.minds_say_no_lookup(m) is False                                  # Stage 0: 0.9
    assert s.minds_say_no_lookup(m, floor=s.MINDS_ROUTER_FLOOR) is True        # router: 0.8


def test_casual_turn_reads_the_reading_then_the_label():
    from types import SimpleNamespace as N
    from gaia_core.utils.prompt_builder import casual_turn
    r = lambda acts, c: {"minds": 2, "each": {"act": acts}, "conf": {"act": c}}
    assert casual_turn(N(intent=N(user_intent="chat", reading=r(["answer", "answer"], 0.95)))) is False  # tungsten
    assert casual_turn(N(intent=N(user_intent="question", reading=r(["talk", "talk"], 0.9)))) is True
    assert casual_turn(N(intent=N(user_intent="greeting", reading=None))) is True
    assert casual_turn(N(intent=N(user_intent="shell", reading=None))) is False


def test_an_empty_search_answers_from_the_routers_lookups():
    from types import SimpleNamespace as N
    from gaia_core.utils.prompt_builder import _empty_lookup_text
    wg = {"tungsten": {"source": "knowledge_router", "results": [
        {"title": "Tungsten - Wikipedia", "url": "https://en.wikipedia.org/wiki/Tungsten",
         "snippet": "boils at 5,555 °C (10,031 °F; 5,828 K)"}]}}
    pkt = N(content=N(data_fields=[N(key="web_grounding", value=wg)]))
    assert "5,555" in _empty_lookup_text(pkt) and "nothing this time" in _empty_lookup_text(pkt)
    probe = {"x": {"source": "semantic_probe", "results": [{"title": "t", "snippet": "s"}]}}
    assert _empty_lookup_text(N(content=N(data_fields=[N(key="web_grounding", value=probe)]))) == ""


def _rd(acts, srcs, q=0.9):
    return {"minds": 2, "readings": [{"act": (a, q), "source": (s, q)} for a, s in zip(acts, srcs)]}


def test_minds_veto_probe_grounding():
    assert s.minds_veto_ground(_rd(["answer", "answer"], ["own", "own"])) is True
    assert s.minds_veto_ground(_rd(["recite", "answer"], ["memory", "memory"])) is True    # a poem
    assert s.minds_veto_ground(_rd(["answer", "answer"], ["memory", "memory"])) is False   # "What are you built on?": the label decides
    assert s.minds_veto_ground(_rd(["answer", "answer"], ["own", "live"])) is False
    assert s.minds_veto_ground(_rd(["answer", "answer"], ["own", "own"], 0.7)) is False
    assert s.minds_veto_ground(None) is False


def _dp(d1, d2, q=0.9):
    return {"minds": 2, "readings": [{"depth": (d1, q)}, {"depth": (d2, q)}]}


def test_she_asks_to_think_when_both_minds_read_depth_think():
    assert s.minds_want_to_think(_dp("think", "think")) is True
    assert s.minds_want_to_think(_dp("think", "quick")) is False
    assert s.minds_want_to_think(_dp("think", "think", 0.7)) is False
    assert s.minds_want_to_think(None) is None


def test_index_comments_stay_out_of_her_prompt(tmp_path, monkeypatch):
    """Maintainer notes in gaia-index.md (<!-- -->) aren't hers (2026-12-06)."""
    import re
    raw = "## COGNITIVE INDEX\n<!-- kept by hand -->\n<!-- no model names -->\n\n### Who you are\n- a: b\n"
    got = re.sub(r"<!--.*?-->\s*", "", raw, flags=re.S).strip()
    assert "<!--" not in got and got.startswith("## COGNITIVE INDEX\n### Who you are")
    src = open("/app/gaia_core/utils/prompt_builder.py").read()
    assert 're.sub(r"<!--.*?-->\\s*", "", _cil_path.read_text(), flags=re.S)' in src


def _combined(act, depth):
    return {"act": act, "sources": ["own"], "depth": depth, "minds": 2}


def test_reply_shape_from_her_reading():
    from gaia_core.cognition.intent_shadow import minds_reply_shape as shape
    assert shape(None) is None and shape({"act": "talk"}) is None
    assert shape(_combined("talk", "quick")) == {"quick": True, "recite": False, "cap": 512}
    assert shape(_combined("recite", "quick"))["recite"] and shape(_combined("recite", "quick"))["cap"] == 1024
    assert shape(_combined("make", "think"))["cap"] == 8192
    assert shape(_combined("answer", "think")) == {"quick": False, "recite": False, "cap": 4096}
    assert shape(_combined("answer", "quick"))["cap"] == 2048


def test_slim_prompt_follows_depth_when_she_has_a_reading():
    from types import SimpleNamespace
    from gaia_core.cognition.agent_core import AgentCore
    ac = object.__new__(AgentCore)
    ac.logger = __import__("logging").getLogger("t")
    ac.config = SimpleNamespace()
    plan = SimpleNamespace(intent="chat")   # the label would slim it
    assert ac._should_use_slim_prompt(plan, "How would you redesign your memory?",
                                      minds=_combined("answer", "think")) is False
    plan = SimpleNamespace(intent="planning")   # the label would not
    assert ac._should_use_slim_prompt(plan, "Thanks!", minds=_combined("talk", "quick")) is True
    assert ac._should_use_slim_prompt(plan, "look up the weather", minds=_combined("do", "quick")) is False


def test_skill_adapter_hook_is_gone():
    """It loaded a March adapter for a retired base, and '' matched every intent."""
    import importlib.util
    assert importlib.util.find_spec("gaia_core.cognition.skill_adapter") is None


def test_label_skips_its_core_call_when_she_has_a_reading():
    """d3px.5: the label's last stage (a Core call) runs only without a reading."""
    src = open("/app/gaia_core/cognition/turn/intent_detection.py").read()
    assert 'if reading is None and pool.ensure_model_loaded("core"):' in src
    from gaia_core.cognition.nlu import intent_detection as I
    calls = []

    class Core:
        def create_chat_completion(self, **kw):
            calls.append(kw)
            return {"choices": [{"message": {"content": "other"}}]}
    I._model_intent_detection_inner("zq vb rrt", None, lite_llm=None)
    assert calls == []


def test_chat_rescue_reads_the_minds_first():
    """d3px.5: the embedding's about_the_world only when there is no reading."""
    src = open("/app/gaia_core/cognition/turn/retrieval.py").read()
    a = src.index('d3px.5: her reading decides whether a "chat" turn needs a')
    block = src[a:a + 2000]
    assert block.index("minds_say_look_up") < block.index("about_the_world")
    assert 'if _minds is not None and _minds.get("readings"):' in block


def test_goal_fast_path_follows_her_reading():
    from types import SimpleNamespace
    from gaia_core.cognition.goal_detector import GoalDetector
    gd = object.__new__(GoalDetector)
    gd._persist_goal = lambda *a, **k: None
    calls = []
    gd._session_carry = lambda *a, **k: calls.append("carry") or None

    def pkt(user_intent, act, depth="quick"):
        reading = {"act": act, "depth": depth, "minds": 2,
                   "each": {"act": [act, act]}, "conf": {"act": 0.99}}
        return SimpleNamespace(intent=SimpleNamespace(user_intent=user_intent, reading=reading),
                               content=SimpleNamespace(original_prompt="x"))
    st = gd.detect(pkt("planning", "talk"), None, "s", None)
    assert st.current_goal and st.current_goal.goal_id == "casual_conversation"
    gd.detect(pkt("greeting", "answer", "think"), None, "s", None, inference=None)
    assert calls  # not the fast path: carried / inferred


def test_no_lookup_recall_when_both_minds_read_talk():
    src = open("/app/gaia_core/cognition/turn/retrieval.py").read()
    a = src.index("KnowledgeRouter: no recall — both minds read conversation")
    block = src[a - 900:a + 400]
    assert "minds_say_just_talk" in block and "recall_answer(user_input)" in block
