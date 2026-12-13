"""Tests: CodeMind SEARCH/REPLACE patch format (s4r2) — exact and unique
matches only; ambiguity is an error, never a guess."""

from gaia_common.utils.codemind_patch import (
    PatchBlock,
    apply_patch,
    parse_patch_blocks,
)

SOURCE = """def greet(name):
    msg = "hello"
    return msg + name


def farewell(name):
    msg = "bye"
    return msg + name
"""


def _mk(search, replace):
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


class TestParse:
    def test_single_block(self):
        blocks, err = parse_patch_blocks(_mk('    msg = "hello"', '    msg = "hello, "'))
        assert err is None and len(blocks) == 1
        assert blocks[0].search == '    msg = "hello"'

    def test_multiple_blocks(self):
        text = _mk("a = 1", "a = 2") + "\n\n" + _mk("b = 3", "b = 4")
        blocks, err = parse_patch_blocks(text)
        assert err is None and len(blocks) == 2

    def test_empty_response(self):
        blocks, err = parse_patch_blocks("   ")
        assert err and not blocks

    def test_no_blocks(self):
        blocks, err = parse_patch_blocks("here is my fix: change x to y")
        assert err and "no SEARCH/REPLACE blocks" in err

    def test_stray_marker_rejected(self):
        text = _mk("a = 1", "a = 2") + "\n=======\nleftover"
        blocks, err = parse_patch_blocks(text)
        assert err and "stray" in err

    def test_identical_search_replace_rejected(self):
        blocks, err = parse_patch_blocks(_mk("a = 1", "a = 1"))
        assert err and "identical" in err


class TestApply:
    def test_simple_replace(self):
        blocks, _ = parse_patch_blocks(_mk('    msg = "hello"', '    msg = "hello, "'))
        out, err = apply_patch(SOURCE, blocks)
        assert err is None
        assert '"hello, "' in out
        assert out.count("def ") == 2  # untouched code survives

    def test_ambiguous_search_rejected(self):
        # "    return msg + name" appears in both functions
        blocks = [PatchBlock(search="    return msg + name", replace="    return name")]
        out, err = apply_patch(SOURCE, blocks)
        assert out is None and "2 locations" in err

    def test_no_match_rejected(self):
        blocks = [PatchBlock(search="not in the file", replace="x")]
        out, err = apply_patch(SOURCE, blocks)
        assert out is None and "not found" in err

    def test_multi_block_sequential(self):
        text = _mk('    msg = "hello"', '    msg = "hi"') + "\n" + _mk('    msg = "bye"', '    msg = "later"')
        blocks, perr = parse_patch_blocks(text)
        assert perr is None
        out, err = apply_patch(SOURCE, blocks)
        assert err is None and '"hi"' in out and '"later"' in out

    def test_uniqueness_by_context(self):
        # The ambiguous line becomes unique with a disambiguating neighbor
        blocks, _ = parse_patch_blocks(
            _mk('    msg = "bye"\n    return msg + name',
                '    msg = "bye"\n    return msg + ", " + name'))
        out, err = apply_patch(SOURCE, blocks)
        assert err is None
        assert 'msg + ", " + name' in out
        assert out.index("hello") < out.index('", " + name')  # greet untouched

    def test_no_change_rejected(self):
        out, err = apply_patch(SOURCE, [])
        assert out is None and err


# ── fuzzy placement (opt-in): near-copies a small model makes ──────────

_NESTED = (
    "class Box:\n"
    "    def scan(self, root):\n"
    "        for path in root.rglob('*'):\n"
    "            if path.is_dir():\n"
    "                continue\n"
    "            yield path\n"
)


def test_fuzzy_off_by_default_keeps_strictness():
    b = [PatchBlock(search="for path in root.rglob('*'):\n    if path.is_dir():",
                    replace="for path in sorted(root.rglob('*')):\n    if path.is_dir():")]
    content, err = apply_patch(_NESTED, b)
    assert content is None and "not found" in err


def test_fuzzy_fixes_wrong_indentation_and_reindents_replacement():
    b = [PatchBlock(
        search="for path in root.rglob('*'):\n    if path.is_dir():",
        replace="for path in sorted(root.rglob('*')):\n    if path.is_dir() or path.is_symlink():",
    )]
    notes = []
    content, err = apply_patch(_NESTED, b, fuzzy=True, notes=notes)
    assert err is None
    assert "        for path in sorted(root.rglob('*')):\n" in content
    assert "            if path.is_dir() or path.is_symlink():\n" in content
    assert notes == ["block 1: placed by indentation"]


def test_fuzzy_dedents_when_model_over_indented():
    src = "X = {1, 2}\n\ndef f():\n    return X\n"
    b = [PatchBlock(search="    X = {1, 2}", replace="    X = {1, 2, 3}")]
    content, err = apply_patch(src, b, fuzzy=True)
    assert err is None and content.startswith("X = {1, 2, 3}\n")


def test_fuzzy_near_match_with_a_slightly_wrong_line():
    src = ("def check(issue, root):\n"
           "    if where(issue, root):\n"
           "        return 'ok'\n"
           "    log('missing location for this particular issue')\n"
           "    return 'moved'\n")
    b = [PatchBlock(
        search="    if where(issue, root):\n        return 'ok'\n    log('missing location for this issue')",
        replace="    if where(issue, root) or not issue.get('evidence'):\n        return 'ok'\n    log('missing location for this issue')",
    )]
    notes = []
    content, err = apply_patch(src, b, fuzzy=True, notes=notes)
    assert err is None and "not issue.get('evidence')" in content
    assert notes[0].startswith("block 1: placed by near match")


def test_fuzzy_refuses_when_ambiguous():
    src = "def a():\n    x = 1\n    return x\n\ndef b():\n    x = 1\n    return x\n"
    b = [PatchBlock(search="x = 1\nreturn x", replace="x = 2\nreturn x")]
    content, err = apply_patch(src, b, fuzzy=True)
    assert content is None and "2 locations" in err


def test_fuzzy_refuses_a_poor_match():
    b = [PatchBlock(search="totally different code here", replace="whatever")]
    content, err = apply_patch(_NESTED, b, fuzzy=True)
    assert content is None and "no close match" in err


def test_fuzzy_keeps_missing_final_newline():
    src = "def f():\n    return 1"
    b = [PatchBlock(search="return 1", replace="return 2")]
    content, err = apply_patch(src, b, fuzzy=False)
    assert content == "def f():\n    return 2"
    b = [PatchBlock(search="  return 1  ", replace="  return 3")]
    content, err = apply_patch(src, b, fuzzy=True)
    assert content == "def f():\n    return 3"


NESTED = """def handle(user):
    if user:
        if user.admin:
            value = clean(user.text)
            log(value)
"""


def test_under_indented_search_is_not_matched_inside_a_line():
    # The 4-space SEARCH is a substring of the 12-space line; replacing
    # there kept 8 extra spaces on the first line only (05ab27a, run 14).
    blocks = [PatchBlock(search="    value = clean(user.text)",
                         replace="    value = clean(user.text)\n    value = value.strip()")]
    patched, err = apply_patch(NESTED, blocks)
    assert patched is None
    assert "only part of a line" in err


def test_fuzzy_reindents_every_line_of_an_under_indented_search():
    blocks = [PatchBlock(search="    value = clean(user.text)",
                         replace="    value = clean(user.text)\n    value = value.strip()")]
    notes = []
    patched, err = apply_patch(NESTED, blocks, fuzzy=True, notes=notes)
    assert err is None
    assert "            value = clean(user.text)\n            value = value.strip()\n" in patched
    assert notes == ["block 1: placed by indentation"]
    compile(patched, "nested.py", "exec")


def test_exact_whole_line_match_still_applies():
    blocks = [PatchBlock(search="            log(value)", replace="            log(value, level=1)")]
    patched, err = apply_patch(NESTED, blocks)
    assert err is None
    assert "            log(value, level=1)\n" in patched
