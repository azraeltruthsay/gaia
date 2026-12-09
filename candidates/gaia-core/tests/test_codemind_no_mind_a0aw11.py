"""a0aw.11: when no mind is loaded to propose, the detection is kept, not dropped."""
import json

from gaia_common.utils import codemind_detector as cd
from gaia_core.cognition.sleep_task_scheduler import SleepTaskScheduler


class _Down:
    def create_chat_completion_with_adapter(self, **kw):
        raise RuntimeError("model not loaded (503); background work doesn't wake her")

    def create_chat_completion(self, **kw):
        raise RuntimeError("model not loaded (503); background work doesn't wake her")


class _Up:
    def create_chat_completion_with_adapter(self, **kw):
        return self.create_chat_completion(**kw)

    def create_chat_completion(self, **kw):
        return {"choices": [{"message": {"content": "```\nfixed()\n```"}}]}


class _Pool:
    def __init__(self, prime, core):
        self.models = {"prime": prime} if prime else {}
        self._core = core

    def get_model_for_role(self, role, lazy_load=True):
        assert lazy_load is False  # never loads (wakes) a mind for background work
        return self._core


def _sched(pool):
    s = object.__new__(SleepTaskScheduler)
    s.model_pool = pool
    s._codemind_unavailable = False
    s._codemind_deferred = []
    s._codemind_current = {"description": "d"}
    return s


def test_no_mind_defers_the_current_detection():
    s = _sched(_Pool(_Down(), _Down()))
    assert s._codemind_propose("p") is None
    assert s._codemind_unavailable is True
    assert s._codemind_deferred == [{"description": "d"}]


def test_prime_answers():
    s = _sched(_Pool(_Up(), None))
    assert s._codemind_propose("p") == "fixed()"
    assert s._codemind_unavailable is False and s._codemind_deferred == []


def test_core_never_proposes_code():
    s = _sched(_Pool(_Down(), _Up()))
    assert s._codemind_propose("p") is None
    assert s._codemind_deferred == [{"description": "d"}]


def test_outside_a_cycle_it_just_returns_none():
    s = object.__new__(SleepTaskScheduler)
    s.model_pool = _Pool(None, None)
    assert s._codemind_propose("p") is None


def test_requeue_counts_and_gives_up(tmp_path):
    q = tmp_path / "q.jsonl"
    assert cd.requeue_detections([{"description": "a"}], queue_path=str(q)) == 1
    row = json.loads(q.read_text().splitlines()[0])
    assert row["requeued"] == 1
    assert cd.requeue_detections([{"description": "b", "requeued": cd.MAX_REQUEUES}], queue_path=str(q)) == 0
    assert len(q.read_text().splitlines()) == 1
