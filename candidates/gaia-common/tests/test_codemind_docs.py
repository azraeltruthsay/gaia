"""CodeMind fetches the documents about the code she fixes (nr5h.1.1)."""
from gaia_common.utils import codemind_docs as d
from gaia_common.utils.codemind_engine import CodeMindEngine

FILE = "/gaia/GAIA_Project/candidates/gaia-core/gaia_core/cognition/widget_loop.py"


def lib(tmp_path, files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return d.library(tmp_path)


def test_how_documents_name_the_file():
    names = d.file_names(FILE)
    assert names[0] == "gaia_core/cognition/widget_loop.py"
    assert {"widget_loop.py", "gaia_core.cognition.widget_loop", "cognition.widget_loop"} <= set(names)
    assert "main.py" not in d.file_names("candidates/gaia-core/gaia_core/main.py")
    assert d.file_names("candidates/gaia-doctor/doctor.py") == ["gaia-doctor/doctor.py", "doctor.py"]
    assert d.service_of(FILE) == "gaia-core" and d.service_of("x/gaia_mcp/tools.py") == "gaia-mcp"


def test_the_library_skips_indexes_and_json(tmp_path):
    got = lib(tmp_path, {"blueprints/A.md": "a", "blueprints/data.json": "{}",
                         "blueprints/generated/REFERENCES.md": "widget_loop.py", "blueprints/generated/gaia-core.md": "c",
                         "system_reference/core_documents/charter.md": "f", "blueprints/archive/old.md": "o"})
    assert sorted(got) == ["blueprints/A.md", "blueprints/generated/gaia-core.md",
                           "system_reference/core_documents/charter.md"]


def test_the_order_of_relevance(tmp_path):
    docs = lib(tmp_path, {
        "blueprints/WIDGETS.md": "# Widgets\nThe loop in widget_loop.py turns once a minute.\n",
        "blueprints/UNRELATED.md": "# Other\nNothing about it.\n",
        "blueprints/NAMED.md": "# Named\nThe error points here.\n",
        "blueprints/generated/gaia-core.md": "# gaia-core\nRoute /x in gaia_core/cognition/widget_loop.py\n",
        "blueprints/generated/gaia-web.md": "# gaia-web\nCalled by gaia_core/cognition/widget_loop.py\n",
        "blueprints/SHARED.md": "# Shared\nturn_once and spin_rate are kept in step.\n"})
    got = [p for p, _, _ in d.select(FILE, "turn_once fails with spin_rate 0, see NAMED.md", docs, 3000)]
    assert got == ["blueprints/NAMED.md", "blueprints/generated/gaia-core.md", "blueprints/WIDGETS.md",
                   "blueprints/generated/gaia-web.md", "blueprints/SHARED.md"]
    assert d.select(FILE.replace("widget_loop", "nothing_here"), "error", docs, 3000) == []


def test_within_the_budget_and_one_section_per_document_first(tmp_path):
    big = "".join(f"## Part {i}\n" + "widget_loop.py is mentioned here. " * 40 + "\n" for i in range(6))
    docs = lib(tmp_path, {"blueprints/BIG.md": "# Big\n" + big,
                          "blueprints/SMALL.md": "# Small\nwidget_loop.py once.\n"})
    chosen = d.select(FILE, "error", docs, 1000)
    assert sum(len(b) for _, _, b in chosen) <= 1000 * d.CHARS_PER_TOKEN
    paths = [p for p, _, _ in chosen]
    assert paths[:2] == ["blueprints/BIG.md", "blueprints/SMALL.md"] and len(paths) > 2


def test_fetch_and_the_prompt(tmp_path):
    lib(tmp_path, {"blueprints/WIDGETS.md": "# Widgets\nwidget_loop.py turns once a minute.\n"})
    block = d.fetch(FILE, "error", tmp_path, 3000)
    assert block.startswith("GAIA DOCUMENTS ABOUT THIS CODE") and "the code is what runs" in block
    assert "--- blueprints/WIDGETS.md (the whole document) ---\n# Widgets" in block
    assert d.fetch(FILE, "error", tmp_path, 0) == "" and d.fetch(FILE, "error", tmp_path / "none", 3000) == ""
    for kw in ({}, {"patch_mode": True}, {"tools": True}):
        prompt = CodeMindEngine.build_fix_prompt(FILE, "it fails", "x = 1\n", documents=block, **kw)
        assert prompt.index("ERROR: it fails") < prompt.index("GAIA DOCUMENTS") < prompt.index("CURRENT CODE")
        assert "GAIA DOCUMENTS" not in CodeMindEngine.build_fix_prompt(FILE, "it fails", "x = 1\n", **kw)


def test_a_historical_document_stays_in_the_library_but_is_never_fetched(tmp_path):
    lib(tmp_path, {"blueprints/OLD.md": "<!-- historical: the pre-SOA layout -->\n# Old\nwidget_loop.py lived in app/.\n",
                   "blueprints/NEW.md": "# New\nwidget_loop.py turns once a minute.\n"})
    assert d.historical("  <!-- Historical: why -->\n# x") and not d.historical("# x\n<!-- historical -->")
    assert sorted(d.library(tmp_path)) == ["blueprints/NEW.md"]
    assert "app/" not in d.fetch(FILE, "error", tmp_path, 3000)
