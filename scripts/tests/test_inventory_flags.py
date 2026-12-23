"""The flag ledger: which env reads are behaviour toggles, and what it reports (vgct)."""
import ast
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("generate_inventory", Path(__file__).parents[1] / "generate_inventory.py")
gi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gi)


def scan(src: str, name="m.py"):
    s = gi.FileScan(Path(name), src)
    tree = ast.parse(src)
    s.visit(tree)
    s.helper_reads(tree)
    return {e["name"]: e for e in s.env}


def test_reads_record_line_and_expression():
    env = scan('import os\n\nX = os.environ.get("JUDGE_ORGAN", "0").lower() in ("1", "true")\n')
    e = env["JUDGE_ORGAN"]
    assert e["line"] == 3 and e["default"] == "'0'" and "in ('1', 'true')" in e["text"]


def test_helper_reads_and_their_own_default():
    env = scan('import os\n\ndef _flag(name, default="1"):\n    return os.environ.get(name, default) != "0"\n\n'
               'A = _flag("GAIA_ENGINE_AWARENESS")\nB = _flag("OTHER_FLAG", "0")\n')
    assert env["GAIA_ENGINE_AWARENESS"]["default"] == "'1'"
    assert env["OTHER_FLAG"]["default"] == "'0'"


def test_os_alias_and_settings_fields():
    env = scan('import os as _os\nfrom pydantic_settings import BaseSettings\n'
               'v = _os.environ.get("CORE_VOICE_GPU_PATH")\n'
               'class C(BaseSettings):\n    debug: bool = False\n    class Config:\n        env_prefix = "ORCH_"\n')
    assert "CORE_VOICE_GPU_PATH" in env and env["ORCH_DEBUG"]["default"] == "False"


def test_writes_are_marked():
    env = scan('import os\nos.environ["GAIA_ALLOW_PRIME_LOAD"] = "1"\n')
    assert env["GAIA_ALLOW_PRIME_LOAD"]["store"] is True


def k(name, text, values, described=False):
    return gi._flag_kind(name, [{"text": text}], values, described)


def test_toggle_mode_and_config():
    assert k("PRE_SEND_CHECK", "os.environ.get('PRE_SEND_CHECK', '1').lower() not in ('0',)", ["1"]) == "toggle"
    assert k("PATTERN_MINING_ENABLED", "x != '0'", ["1"]) == "toggle"       # MINING is not MIN
    assert k("CHANNEL_REVIEW_ENABLED", "", ["1"]) == "toggle"               # says it switches
    assert k("GROUNDING_VERDICT", "os.environ.get('GROUNDING_VERDICT', 'vote').lower()", ["vote"]) == "mode"
    assert k("CORE_ENDPOINT", "", ["http://gaia-core:6415"]) is None
    assert k("GAIA_CPP_KV_SNAPSHOTS", "int(os.environ.get(...))", ["2"]) is None
    assert k("THOUGHT_SEED_MAX_PENDING", "int(x)", ["2000"], described=True) == "value"


def test_norm_treats_truthy_spellings_alike():
    assert gi._norm("True") == gi._norm("1") == "on" and gi._norm("false") == gi._norm("0") == "off"


def test_unline_ignores_lines_that_only_moved():
    assert gi.unline("a/b.py:10 and c.py:3") == gi.unline("a/b.py:12 and c.py:9")
    assert gi.unline("a/b.py:10") != gi.unline("a/c.py:10")


def test_render_reports_differences(tmp_path, monkeypatch):
    monkeypatch.setattr(gi, "ROOT", tmp_path)
    (tmp_path / "knowledge" / "blueprints").mkdir(parents=True)
    (tmp_path / gi.FLAGS_INTENT).write_text(json.dumps({
        "groups": [{"name": "judging", "flags": ["PRE_SEND_CHECK"], "why": "together"}],
        "flags": {"PRE_SEND_CHECK": {"does": "checks", "kind": "organ"}, "GONE_FLAG": {"does": "x", "kind": "tuning"}}}))
    code = tmp_path / "svc"
    code.mkdir()
    scan_ = gi.FileScan(code / "a.py", "")
    scan_.env = [{"name": "PRE_SEND_CHECK", "default": "'1'", "where": "svc/a.py", "line": 4, "text": "x != '0'"},
                 {"name": "NEW_ENABLED", "default": "'0'", "where": "svc/a.py", "line": 9, "text": "x == '1'"},
                 {"name": "API_TOKEN", "default": None, "where": "svc/a.py", "line": 2, "text": ""}]
    inv = {"services": {"svc": {"libraries": [], "code": [], "_scans": [scan_]}}, "libraries": {}}
    prod = {"services": {"svc": {"environment": {"PRE_SEND_CHECK": "0", "NEW_ENABLED": "0", "API_TOKEN": "s3cret",
                                                 "DEAD_FLAG": "1"}}}}
    cand = {"services": {"svc-candidate": {"environment": {"PRE_SEND_CHECK": "1"}}}}
    f = gi.build_flags(inv, prod, cand)
    T = f["toggles"]
    assert set(T) == {"PRE_SEND_CHECK", "NEW_ENABLED"}                   # secrets never listed
    assert T["PRE_SEND_CHECK"]["live_differs"] == ["0"] and T["PRE_SEND_CHECK"]["drift"] == ["svc"]
    assert T["NEW_ENABLED"]["live_differs"] == [] and T["NEW_ENABLED"]["kind"] is None
    assert f["compose_only"] == ["DEAD_FLAG"] and f["described_not_read"] == ["GONE_FLAG"]
    page = gi.render_flags(f)
    assert "s3cret" not in page and "API_TOKEN" not in page
    assert "## Undescribed (1)" in page and "**judging**" in page and "(drift)" in page
