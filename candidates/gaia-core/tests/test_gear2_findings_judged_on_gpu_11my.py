"""11my: in gear 2 the audit's findings were judged by word overlap (Core
isn't on the GPU), which confirmed a true answer. Prime judges them there."""
import gaia_core.cognition.agent_core as ac
import gaia_core.cognition.cross_tier_audit as cta
import gaia_core.cognition.finding_grounding as fg


class _Pool:
    def __init__(self):
        self.calls = []

    def forward_to_model(self, role, messages, **kw):
        self.calls.append((role, kw))
        return {"choices": [{"message": {"content": " SUPPORTED "}}]}


def test_core_on_the_gpu_is_still_the_judge(monkeypatch):
    core = object()
    monkeypatch.setattr(fg, "_core_generate", lambda pool: core)
    assert fg.gpu_judge(_Pool()) is core


def test_in_gear_two_prime_judges_greedy_and_without_thinking(monkeypatch):
    monkeypatch.setattr(fg, "_core_generate", lambda pool: None)
    monkeypatch.setattr(ac, "_gpu_role", lambda: "prime")
    pool = _Pool()
    assert fg.gpu_judge(pool)([{"role": "user", "content": "x"}]) == "SUPPORTED"
    role, kw = pool.calls[0]
    assert role == "prime" and kw["temperature"] == 0.0
    assert kw["chat_template_kwargs"] == {"enable_thinking": False}


def test_with_neither_mind_on_the_gpu_there_is_no_judge(monkeypatch):
    monkeypatch.setattr(fg, "_core_generate", lambda pool: None)
    monkeypatch.setattr(ac, "_gpu_role", lambda: None)
    assert fg.gpu_judge(_Pool()) is None


def test_the_audit_grounds_its_findings_with_the_gpu_judge(monkeypatch):
    seen = []
    judge = object()
    monkeypatch.setattr(fg, "gpu_judge", lambda pool: judge)
    monkeypatch.setattr(fg, "confirm", lambda claim, reply, ev, q, gen: seen.append(gen) or fg.REJECTED)
    f = cta.AuditFinding(category="confabulation", concern="year", claim="first published in 1951")
    cta._ground_findings([f], "When was it published?", "It was first published in 1951.",
                         "SEARCH RESULTS: Do Not Go Gentle, 1951", _Pool(), look_up=lambda q, p: ("", ""))
    assert seen == [judge] and f.status == fg.REJECTED
