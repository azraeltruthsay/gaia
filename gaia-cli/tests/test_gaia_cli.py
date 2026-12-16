"""gaia (k4vi step 1): one registry makes the parser, help, man pages and
completion; each command copes when what it reads is down."""
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gaia_cli import docs  # noqa: E402
from gaia_cli.main import Context, main  # noqa: E402
from gaia_cli.probe import Probe, Result  # noqa: E402
from gaia_cli.registry import COMMANDS, TOPICS, ordered  # noqa: E402

CONTAINERS = [
    {"Names": "gaia-core", "State": "running", "Status": "Up 2 hours (healthy)", "Image": "x"},
    {"Names": "gaia-prime", "State": "running", "Status": "Up 2 hours (healthy)", "Image": "x"},
    {"Names": "gaia-doctor", "State": "running", "Status": "Up 2 hours (healthy)", "Image": "x"},
    {"Names": "kibana", "State": "running", "Status": "Up 2 hours (unhealthy)", "Image": "x"},
]
LIFE = {"state": "focusing", "tiers": {"core": {"device": "cpu", "model_path": "/models/core.gguf"},
                                       "prime": {"device": "gpu", "model_path": "/models/prime-nf4"}}}
MATRIX = {"core": {"actual": "subconscious", "target": "subconscious", "error": "", "transitioning": False},
          "prime": {"actual": "conscious", "target": "conscious", "error": "", "transitioning": False}}


def fake(containers=CONTAINERS, down=(), docker_ok=True, gpu="NVIDIA RTX, 4000, 16000, 12"):
    def http(url, timeout):
        for name in down:
            if f":{ {'orchestrator': 6410, 'doctor': 6419}[name]}" in url:
                return Result(False, error="unreachable (Connection refused)")
        if url.endswith("/lifecycle/state"):
            return Result(True, LIFE)
        if url.endswith("/consciousness/matrix"):
            return Result(True, MATRIX)
        if url.endswith("/alarms"):
            return Result(True, {"alarms": [{"service": "inventory", "time": "2026-12-15T16:34:20+00:00",
                                             "reason": "stale"}]})
        if url.endswith("/gpu"):
            return Result(True, {"owner": "none", "queue": []})
        return Result(False, error="HTTP 404")

    def run(argv, timeout):
        if argv[0] == "docker":
            if not docker_ok:
                return 1, "", "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
            return 0, "\n".join(json.dumps(c) for c in containers), ""
        if argv[0] == "nvidia-smi":
            return (0, gpu + "\n", "") if gpu else (127, "", "nvidia-smi isn't installed")
        return 127, "", "no"
    return Probe(http=http, run=run)


def ctx(**kw):
    c = Context(probe=fake(**kw))
    c.ran = []
    c.exec = lambda argv: c.ran.append(argv) or 0
    return c


# ── the registry is the single source ───────────────────────────────

def test_every_command_is_fully_described():
    for c in ordered():
        assert c.summary and not c.summary.endswith(".") and c.description and c.examples, c.name
        for e, what in c.examples:
            assert ("gaia" in e.split() or e.startswith("source")) and what, e


def test_help_lists_every_command_and_topic():
    text = docs.overview()
    for c in ordered():
        assert c.name in text
    for t in TOPICS:
        assert t in text


def test_every_command_has_help_and_a_man_page():
    pages = docs.man_pages()
    assert "gaia.1" in pages
    for c in ordered():
        assert f"{c.man_name}.1" in pages
        assert docs.usage(c) in docs.command_help(c).replace("\033[1m", "").replace("\033[0m", "")
    for t in TOPICS:
        assert f"gaia-{t}.7" in pages


@pytest.mark.skipif(not shutil.which("groff"), reason="groff isn't installed")
def test_man_pages_render_without_warnings(tmp_path):
    for name, text in docs.man_pages().items():
        f = tmp_path / name
        f.write_text(text)
        r = subprocess.run(["groff", "-man", "-Tutf8", "-ww", "-z", str(f)], capture_output=True, text=True)
        assert r.stderr == "", (name, r.stderr)


def test_completion_scripts_name_every_command():
    for shell in docs.SHELLS:
        script = docs.COMPLETION[shell]()
        for c in ordered():
            assert c.name in script, (shell, c.name)


@pytest.mark.skipif(not shutil.which("bash"), reason="no bash")
def test_bash_completes_commands_options_and_choices(tmp_path):
    script = tmp_path / "gaia.bash"
    script.write_text(docs.bash_completion())
    launcher = tmp_path / "gaia"
    launcher.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE}/gaia \"$@\"\n")
    launcher.chmod(0o755)

    def complete(*words):
        line = " ".join(words)
        cmd = (f'export PATH="{tmp_path}:$PATH"; source {script}; COMP_WORDS=({line}); '
               f'COMP_CWORD={len(words) - 1}; _gaia; printf "%s\\n" "${{COMPREPLY[@]}}"')
        return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.split()
    assert "logs" in complete("gaia", "lo")
    assert "--lines" in complete("gaia", "logs", "--l")
    assert complete("gaia", "completion", "z") == ["zsh"]
    assert "gears" in complete("gaia", "help", "ge")


# ── commands cope when things are down ──────────────────────────────

def test_status_shows_everything(capsys):
    assert main(["--no-color", "status"], ctx()) == 0
    out = capsys.readouterr().out
    assert "3 running" in out and "kibana" not in out
    assert "gear 2 (focusing)" in out and "Prime on the GPU" in out
    assert "3.9 of 15.6 GB" in out and "inventory" in out


def test_status_still_shows_the_rest_when_the_orchestrator_is_down(capsys):
    assert main(["--no-color", "status"], ctx(down=("orchestrator",))) == 0
    out = capsys.readouterr().out
    assert "orchestrator unreachable" in out and "3 running" in out and "inventory" in out


def test_status_as_json():
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["--json", "status"], ctx(gpu="")) == 0
    data = json.loads(buf.getvalue())
    assert data["lifecycle"]["state"] == "focusing" and "error" in data["gpu"]


def test_gear_says_where_each_mind_is(capsys):
    assert main(["--no-color", "gear"], ctx()) == 0
    out = capsys.readouterr().out
    assert "gear 2 (focusing)" in out and "prime-nf4" in out and "on the GPU" in out


def test_rescue_with_docker_down_says_where_to_look(capsys):
    assert main(["--no-color", "rescue"], ctx(docker_ok=False)) == 1
    out = capsys.readouterr().out
    assert "Docker doesn't answer" in out and "systemctl status docker" in out


def test_rescue_names_a_restarting_service_and_its_log(capsys):
    rows = CONTAINERS + [{"Names": "gaia-mcp", "State": "restarting", "Status": "Restarting (1) 5 seconds ago",
                          "Image": "x"},
                         {"Names": "gaia-prime-candidate", "State": "exited", "Status": "Exited (0)", "Image": "x"}]
    assert main(["--no-color", "rescue"], ctx(containers=rows)) == 1
    out = capsys.readouterr().out
    assert "gaia-mcp keeps restarting" in out and "gaia logs gaia-mcp" in out
    assert "prime-candidate" not in out     # a stopped GPU tenant is healthy


def test_rescue_all_well(capsys):
    assert main(["--no-color", "rescue"], ctx()) == 0
    assert "every GAIA container runs" in capsys.readouterr().out


def test_logs_takes_a_short_name_and_hands_the_terminal_to_docker():
    c = ctx()
    assert main(["logs", "core", "-n", "5", "--since", "10m"], c) == 0
    assert c.ran == [["docker", "logs", "--tail", "5", "--since", "10m", "gaia-core"]]


def test_logs_unknown_service(capsys):
    assert main(["logs", "nosuch"], ctx()) == 1
    assert "no container called nosuch" in capsys.readouterr().out


def test_help_wins_over_a_missing_argument(capsys):
    assert main(["--no-color", "logs", "--help"], ctx()) == 0
    assert "Usage: gaia logs" in capsys.readouterr().out


def test_a_typo_gets_a_suggestion(capsys):
    assert main(["stauts"], ctx()) == 2
    assert "did you mean status" in capsys.readouterr().err


def test_help_on_a_topic_and_a_command(capsys):
    assert main(["--no-color", "help", "gears"], ctx()) == 0
    assert "focusing" in capsys.readouterr().out
    assert main(["--no-color", "help", "rescue"], ctx()) == 0
    assert "gaia rescue" in capsys.readouterr().out    # the command wins over the topic of the same name


def test_man_writes_the_pages(tmp_path, capsys):
    assert main(["man", "--dir", str(tmp_path)], ctx()) == 0
    assert (tmp_path / "man1" / "gaia-logs.1").exists() and (tmp_path / "man7" / "gaia-gears.7").exists()


def test_nothing_registered_twice():
    assert len({c.man_name for c in COMMANDS.values()}) == len(COMMANDS)
