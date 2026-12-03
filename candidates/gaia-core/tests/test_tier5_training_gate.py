"""rdq1.7: tier-5 training ran every 5 min with automatic training retired,
loading an embedder from huggingface.co onto the GPU and asking a model the
pool doesn't have ("operator") 231 times, then stopping at the gate."""

import inspect

import numpy as np

from gaia_core.cognition import tier5_translator as t5


def test_the_training_gate_comes_before_any_work():
    from gaia_core.cognition.sleep_task_scheduler import SleepTaskScheduler
    src = inspect.getsource(SleepTaskScheduler._run_tier5_training)
    gate = src.index("auto_training_enabled(")
    assert gate < src.index("translate_artifact_to_pair(")
    assert gate < src.index("filter_already_known(")
    assert gate < src.index("write_delta_and_portable_soul(")


class _Embed:
    def encode(self, texts, normalize_embeddings=True):
        out = []
        for t in texts:
            v = np.array([1.0, 0.0]) if "known" in t else np.array([0.0, 1.0])
            out.append(v)
        return np.array(out)


class _Pool:
    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    def get_embed_model(self, timeout=0, lazy_load=True):
        return _Embed()

    def complete(self, name, prompt, max_tokens=128, temperature=0.2):
        self.asked.append(name)
        return self.answers.get(prompt, "")


def test_filter_asks_core_with_the_pools_embedder(monkeypatch):
    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no hub load")))
    pool = _Pool({"q1": "known answer", "q2": "something else"})
    pairs = [{"instruction": "q1", "output": "known fact"},
             {"instruction": "q2", "output": "known fact"}]
    kept = t5.filter_already_known(pairs, pool, 0.85)
    assert set(pool.asked) == {"core"}
    assert [p["instruction"] for p in kept] == ["q2"]


def test_no_answer_keeps_the_pair():
    pool = _Pool({})
    pairs = [{"instruction": "q", "output": "known fact"}]
    assert t5.filter_already_known(pairs, pool, 0.85) == pairs
