"""z4k8: CodeMind's change to a fallback no earlier test reached was judged
only by her own test. The tracer reports which changed lines the tests that
existed before the change run."""
import os
import subprocess
import sys
import textwrap

from gaia_common.utils import codemind_trace as ct

ORIGINAL = textwrap.dedent('''\
    def pick(models, name):
        if name in models:
            return models[name]
        return next(iter(models.values()))
''')
PROPOSED = textwrap.dedent('''\
    def pick(models, name):
        if name in models:
            return models[name]
        # her change: the last resort returns a name
        return next(iter(models.keys()))
''')


def test_changed_lines_leave_out_comments_and_blanks():
    assert ct.changed_lines(ORIGINAL, PROPOSED) == [5]


def test_spans():
    assert ct.spans([12, 13, 14, 30]) == "12-14, 30"


def test_a_statement_over_several_lines_counts_from_its_first_line():
    src = "x = dict(\n    a=1,\n    b=2,\n)\n"
    assert ct.unjudged(src, [2, 3], {1}) == []


def _run(tmp_path, exclude=""):
    pkg = tmp_path / "gaia_core"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "pool.py").write_text(PROPOSED)
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_before.py").write_text(
        "from gaia_core.pool import pick\n\ndef test_named():\n    assert pick({'a': 1}, 'a') == 1\n")
    (tests / "test_hers.py").write_text(
        "from gaia_core.pool import pick\n\ndef test_fallback():\n    assert pick({'a': 1}, 'b') == 'a'\n")
    env = {**os.environ, "GAIA_TRACE_FILE": "gaia_core/pool.py", "GAIA_TRACE_EXCLUDE": exclude,
           "PYTHONPATH": f"{tmp_path}:{os.environ.get('PYTHONPATH', '')}"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "-p", "gaia_common.utils.codemind_trace", "tests"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    return r.stdout + r.stderr


def test_her_own_test_doesnt_count_for_the_lines_it_runs(tmp_path):
    out = _run(tmp_path, exclude="tests/test_hers.py")
    ran = ct.lines_run(out)
    assert ran is not None, out
    assert ct.unjudged(PROPOSED, ct.changed_lines(ORIGINAL, PROPOSED), ran) == [5]


def test_with_nothing_excluded_the_fallback_is_run(tmp_path):
    ran = ct.lines_run(_run(tmp_path))
    assert ct.unjudged(PROPOSED, [5], ran) == []


def test_no_report_is_none():
    assert ct.lines_run("3 passed in 0.1s") is None


def test_a_test_that_clears_the_tracer_doesnt_blind_the_rest(tmp_path):
    out_dir = tmp_path
    _run(out_dir)  # lays out the package and the two tests
    (out_dir / "tests" / "test_aa_clears.py").write_text(
        "import sys\n\ndef test_clear():\n    sys.settrace(None)\n")
    env = {**os.environ, "GAIA_TRACE_FILE": "gaia_core/pool.py", "GAIA_TRACE_EXCLUDE": "",
           "PYTHONPATH": f"{out_dir}:{os.environ.get('PYTHONPATH', '')}"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "-p", "gaia_common.utils.codemind_trace", "tests"],
                       cwd=out_dir, env=env, capture_output=True, text=True, timeout=120)
    assert 5 in ct.lines_run(r.stdout + r.stderr)
