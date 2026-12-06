"""The doctor alarms when a pointer in her cognitive index leads nowhere (2026-12-06)."""
from unittest.mock import patch

import doctor


def _run(tmp_path, body):
    idx = tmp_path / "gaia-index.md"
    idx.write_text(body)
    repo = tmp_path / "repo"
    (repo / "knowledge" / "blueprints").mkdir(parents=True)
    (repo / "knowledge" / "blueprints" / "here.md").write_text("x")
    doctor._alarmed_services.discard("cognitive_index")
    raised = []
    with patch.object(doctor, "CIL_INDEX_PATH", idx), patch.object(doctor, "GAIA_PROJECT_ROOT", repo), \
         patch.object(doctor, "raise_alarm", side_effect=lambda k, m: raised.append((k, m))):
        doctor._check_cil_index(force=True)
    return raised


def test_a_gone_pointer_alarms(tmp_path):
    raised = _run(tmp_path, "[A-001] x\n  -> /knowledge/blueprints/here.md\n  -> /knowledge/blueprints/gaia-nano.yaml\n")
    assert raised and raised[0][0] == "cognitive_index" and "gaia-nano.yaml" in raised[0][1]
    assert "here.md" not in raised[0][1]


def test_present_and_unseeable_pointers_are_quiet(tmp_path):
    raised = _run(tmp_path, "[A-001] x\n  -> /knowledge/blueprints/here.md\n  -> /knowledge/primer/p.md\n")
    assert raised == [] and doctor._cil_index["skipped"] == 1
