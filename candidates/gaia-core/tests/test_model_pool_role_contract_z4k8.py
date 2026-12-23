"""get_model_for_role returns a MODEL from the pool, or None; never a role name (z4k8).

A self-repair cycle once changed the last-resort fallback to return the role
NAME (``next(iter(self.models.keys()))``) instead of the model. The module's
existing tests passed because none reached the fallback, and the regression
test written with the change asserted the name, so it "proved" the wrong
contract. Every caller (goal_detector, self_review, audio_commentary,
temporal_interviewer, heartbeat, model_manager.call_model, ...) checks the
result for None and then calls it as a model (``create_chat_completion``), so
a str breaks them all. These tests walk every branch, the fallbacks included.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gaia_core.models._model_pool_impl import ModelPool


class FakeModel:
    """Stands in for a loaded model: what callers actually use."""

    def __init__(self, name):
        self.name = name

    def create_chat_completion(self, messages=None, **kw):
        return {"choices": [{"message": {"content": f"reply from {self.name}"}}]}

    def __repr__(self):
        return f"FakeModel({self.name!r})"


def _pool(names, distracted=False, model_configs=None):
    """A ModelPool without its heavy __init__ (personas, resource monitor)."""
    pool = object.__new__(ModelPool)
    pool.models = {n: FakeModel(n) for n in names}
    pool.model_status = {n: "idle" for n in names}
    pool.config = SimpleNamespace(MODEL_CONFIGS=model_configs or {})
    pool.resource_monitor = SimpleNamespace(is_distracted=lambda: distracted)
    return pool


def _is_pool_model(pool, result):
    return any(result is m for m in pool.models.values())


ROLES = ["prime", "core", "lite", "observer", "intent", "nano", "reflex", "gpu_prime", "cpu_prime", "mystery"]
POOLS = [
    ["prime"],
    ["core"],
    ["gpu_prime"],
    ["cpu_prime"],
    ["lite"],
    ["oddball"],          # only reachable through the last-resort fallback
    ["oddball", "other"],
    ["core", "prime"],
]


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("names", POOLS, ids=lambda n: "+".join(n))
@pytest.mark.parametrize("role", ROLES)
def test_every_branch_returns_a_pool_model(role, names, lazy, monkeypatch):
    monkeypatch.delenv("GAIA_SHARE_LITE_WITH", raising=False)
    pool = _pool(names)
    # A lazy load that "succeeds" without adding anything: the path that once fell through.
    with patch.object(ModelPool, "ensure_model_loaded", return_value=True):
        result = pool.get_model_for_role(role, lazy_load=lazy)
    assert not isinstance(result, str), f"{role} -> {result!r}: a role name, not a model"
    assert _is_pool_model(pool, result), f"{role} -> {result!r} is not a model in the pool"


@pytest.mark.parametrize("lazy", [False, True])
def test_last_resort_fallback_returns_the_model_not_its_name(lazy):
    pool = _pool(["oddball"])
    with patch.object(ModelPool, "ensure_model_loaded", return_value=False):
        result = pool.get_model_for_role("prime", lazy_load=lazy)
    assert result is pool.models["oddball"]


def test_named_fallback_returns_the_model_not_its_name():
    # 'lite' is not a direct hit for "prime" and lazy loading adds nothing.
    pool = _pool(["lite"])
    with patch.object(ModelPool, "ensure_model_loaded", return_value=True):
        result = pool.get_model_for_role("prime", lazy_load=True)
    assert result is pool.models["lite"]


def test_empty_pool_returns_none():
    pool = _pool([])
    with patch.object(ModelPool, "ensure_model_loaded", return_value=False):
        assert pool.get_model_for_role("prime") is None
        assert pool.get_model_for_role("lite", lazy_load=False) is None


def test_alias_and_shared_lite_return_models(monkeypatch):
    pool = _pool(["big"], model_configs={"thinker2": {"alias": "big"}})
    assert pool.get_model_for_role("thinker2", lazy_load=False) is pool.models["big"]
    monkeypatch.setenv("GAIA_SHARE_LITE_WITH", "big")
    assert pool.get_model_for_role("observer", lazy_load=False) is pool.models["big"]


def test_distracted_prime_still_returns_a_model():
    pool = _pool(["core"], distracted=True)
    assert pool.get_model_for_role("prime", lazy_load=False) is pool.models["core"]


def test_caller_model_manager_call_model_through_the_fallback():
    """model_manager.call_model uses the result as a model: through the
    last-resort fallback it must still get a reply, not 'role not found' or
    an AttributeError on a str."""
    from gaia_core.models import model_manager

    pool = _pool(["oddball"])
    mgr = object.__new__(model_manager.ModelManager) if hasattr(model_manager, "ModelManager") else None
    if mgr is None:
        pytest.skip("model_manager has no ModelManager class")
    mgr._get_pool = lambda: pool
    with patch.object(ModelPool, "ensure_model_loaded", return_value=False):
        out = mgr.call_model("prime", messages=[{"role": "user", "content": "hi"}])
    assert out["ok"], out
    assert "reply from oddball" in str(out["result"])


def test_caller_goal_detector_through_the_fallback():
    """goal_detector._infer calls create_chat_completion on the result; a
    role name would raise and the goal would be silently lost."""
    from gaia_core.cognition import goal_detector

    pool = _pool(["oddball"])
    calls = []
    real = FakeModel.create_chat_completion

    def spy(self, messages=None, **kw):
        calls.append(self)
        return real(self, messages, **kw)

    detector_cls = getattr(goal_detector, "GoalDetector", None)
    if detector_cls is None:
        pytest.skip("goal_detector has no GoalDetector class")
    det = object.__new__(detector_cls)
    with patch.object(ModelPool, "ensure_model_loaded", return_value=False), \
            patch.object(FakeModel, "create_chat_completion", spy):
        try:
            det._infer("plan a garden party", "unknown", "", pool, "lite")
        except Exception:
            pass  # parsing the fake reply may fail; what matters is the call below
    assert calls and calls[0] is pool.models["oddball"]
