"""Her library in CFR (nr5h.1.1): sections keep the document's exact text,
forget() removes a document, and a sync ingests her founding documents and
blueprints under readable ids, again only when one changed."""
import json
from pathlib import Path

import pytest

from gaia_common.utils import cfr_library
from gaia_common.utils import cfr_manager as cm


@pytest.fixture
def manager(tmp_path, monkeypatch):
    m = cm.CFRManager(state_dir=str(tmp_path / "cfr"))
    m.state_dir = tmp_path / "cfr"           # never the configured /shared path
    m.state_dir.mkdir(parents=True, exist_ok=True)
    asked = []
    monkeypatch.setattr(m, "_generate_summary", lambda text: (asked.append(text), f"About {len(text)} chars.")[1])
    m.asked = asked
    return m


def test_sections_are_exact_slices():
    table = "| a | b |\n|---|---|\n" + "".join(f"| {i} | {'x' * 60} |\n" for i in range(120))
    text = "# Page\n\nIntro.\n\n" + table + "\n## Next\n\n- one\n- two\n\n" + ("words " * 15 + "\n") * 60
    parts = cm._Segmenter.segment(text, target=3500, minimum=1500, maximum=5000)
    assert "".join(p["text"] for p in parts) == text and len(parts) > 1
    assert all(text[p["start_char"]:p["end_char"]] == p["text"] for p in parts)
    # cut at lines: at most the maximum, or that plus a small remainder joined to the last
    assert all(len(p["text"]) <= 5000 for p in parts[:-1]) and len(parts[-1]["text"]) <= 5000 + 1500
    assert cm._Segmenter.segment("short\n")[0]["text"] == "short\n"


def test_forget(manager, tmp_path):
    doc = tmp_path / "d.md"
    doc.write_text("# D\n\n" + "text " * 100)
    assert manager.ingest(str(doc), doc_id="scratch_1")["ok"]
    assert "scratch_1" in manager.status()["documents"]
    assert manager.forget("scratch_1") == {"ok": True, "doc_id": "scratch_1", "removed": True}
    assert "scratch_1" not in manager.status()["documents"] and not (manager.state_dir / "scratch_1.json").exists()
    assert manager.forget("scratch_1")["removed"] is False


def test_sync_adds_skips_updates_and_forgets(manager, tmp_path):
    k = tmp_path / "knowledge"
    (k / "system_reference" / "core_documents").mkdir(parents=True)
    (k / "blueprints" / "generated").mkdir(parents=True)
    (k / "system_reference" / "core_documents" / "gaia_constitution.md").write_text("# Constitution\n\nArticle I.\n")
    (k / "blueprints" / "GAIA_SLEEP_CYCLE.md").write_text("# Sleep\n\nTasks.\n")
    (k / "blueprints" / "intent.json").write_text(json.dumps({"gaia-core": "the brain"}))
    (k / "blueprints" / "generated" / "gaia-core.md").write_text("# gaia-core\n\n| route |\n|---|\n| /health |\n")
    other = tmp_path / "other.md"
    other.write_text("# Not hers\n")
    manager.ingest(str(other), doc_id="penpal_e1")            # not part of the library: left alone

    first = cfr_library.sync(manager, k)
    assert sorted(first["added"]) == ["blueprint.GAIA_SLEEP_CYCLE", "blueprint.generated.gaia-core",
                                      "blueprint.intent", "founding.gaia_constitution"]
    assert manager.focus("blueprint.generated.gaia-core", 0)["focused_section"]["full_text"] == \
        "# gaia-core\n\n| route |\n|---|\n| /health |\n"

    asked = len(manager.asked)
    again = cfr_library.sync(manager, k)
    assert again["added"] == again["updated"] == [] and len(again["unchanged"]) == 4 and len(manager.asked) == asked

    (k / "blueprints" / "GAIA_SLEEP_CYCLE.md").write_text("# Sleep\n\nTasks, and the journal.\n")
    (k / "blueprints" / "intent.json").unlink()
    third = cfr_library.sync(manager, k)
    assert third["updated"] == ["blueprint.GAIA_SLEEP_CYCLE"] and third["forgotten"] == ["blueprint.intent"]
    assert "journal" in manager.focus("blueprint.GAIA_SLEEP_CYCLE", 0)["focused_section"]["full_text"]
    assert set(manager.status()["documents"]) == {"penpal_e1", "founding.gaia_constitution",
                                                  "blueprint.GAIA_SLEEP_CYCLE", "blueprint.generated.gaia-core"}


def test_dry_run_changes_nothing(manager, tmp_path):
    k = tmp_path / "knowledge"
    (k / "blueprints").mkdir(parents=True)
    (k / "blueprints" / "A.md").write_text("# A\n")
    assert cfr_library.sync(manager, k, dry_run=True)["added"] == ["blueprint.A"]
    assert manager.status()["documents"] == {} and manager.asked == []


def test_planning_forgets_its_scratch_document():
    src = Path(__file__).resolve().parents[2] / "gaia-core" / "gaia_core" / "cognition" / "planning_orchestrator.py"
    if not src.exists():
        pytest.skip("gaia-core isn't mounted")
    text = src.read_text()
    i = text.index('cfr.ingest(tmp_path, doc_id=f"planning_context_')
    assert "cfr.forget(doc_id)" in text[i:i + 600]


def test_summaries_go_to_a_mind_with_a_free_slot(monkeypatch):
    m = cm.CFRManager.__new__(cm.CFRManager)
    m._vllm = cm._VLLMCaller("http://prime", "m", ["http://core"])
    busy = {"http://prime": True, "http://core": False}
    monkeypatch.setattr(cfr_library, "_busy", lambda e: busy[e])
    cfr_library.prefer_free_mind(m)
    assert m._vllm.endpoints == ["http://core", "http://prime"]
    busy["http://prime"] = False                       # free again: back to the configured order
    cfr_library.prefer_free_mind(m)
    assert m._vllm.endpoints == ["http://prime", "http://core"]
    busy.update({"http://prime": True, "http://core": True})
    cfr_library.prefer_free_mind(m)
    assert m._vllm.endpoints == ["http://prime", "http://core"]


def test_busy_reads_health(monkeypatch):
    import io
    pages = {"http://a/health": {"active_inference": 3, "kv": {"slots": 3}},
             "http://b/health": {"active_inference": 0, "kv": {"slots": 1}}}
    monkeypatch.setattr(cfr_library.urllib.request, "urlopen",
                        lambda url, timeout: io.BytesIO(json.dumps(pages[url]).encode()))
    assert cfr_library._busy("http://a") is True and cfr_library._busy("http://b") is False
    assert cfr_library._busy("http://nowhere") is False
