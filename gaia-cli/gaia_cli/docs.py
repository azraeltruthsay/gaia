"""Help, man pages, shell completion and the wiki reference, all made from the
registry. Adding a command adds it everywhere."""
from __future__ import annotations

import os
import textwrap
from datetime import date
from typing import Dict, List

from . import __version__
from .out import heading, paint
from .registry import COMMANDS, TOPICS, Arg, Command, command, ordered

SHELLS = ("bash", "zsh", "fish")
ABOUT = ("gaia talks to GAIA and looks after her. A bare `gaia` opens a conversation with her; the "
         "commands show her state, her logs, her gears, and what to do when she's down. Every command "
         "has --help, a man page (man gaia-COMMAND) and tab completion.")


# ── text help ──────────────────────────────────────────────────────────

def usage(c: Command) -> str:
    parts = ["gaia", *c.path]
    for a in c.args:
        if a.positional:
            continue
        flag = a.short or a.name
        parts.append(f"[{flag}]" if a.flag else f"[{flag} {a.metavar or a.name.lstrip('-').upper()}]")
    for a in c.args:
        if a.positional:
            name = a.name.upper() + ("..." if a.many else "")
            parts.append(f"[{name}]" if a.optional else name)
    return " ".join(parts)


def _arg_rows(c: Command) -> List[tuple]:
    rows = []
    for a in c.args:
        if a.positional:
            left = a.name.upper()
        else:
            left = ", ".join(x for x in (a.short, a.name) if x)
            if not a.flag:
                left += " " + (a.metavar or a.name.lstrip("-").upper())
        text = a.help
        if a.choices:
            text += f" ({', '.join(a.choices)})"
        if a.default not in (None, "", False) and not a.flag:
            text += f" (default {a.default})"
        rows.append((left, text, a.positional))
    return rows


def _wrap(text: str, indent: int = 2) -> str:
    out = []
    for para in text.split("\n\n"):
        if para.startswith("  "):          # preformatted
            out.append(para)
        else:
            out.append(textwrap.fill(" ".join(para.split()), 78, initial_indent=" " * indent,
                                     subsequent_indent=" " * indent))
    return "\n\n".join(out)


def command_help(c: Command) -> str:
    lines = [heading(f"gaia {c.name}") + f" — {c.summary}", "", "Usage: " + usage(c), "", _wrap(c.description)]
    rows = _arg_rows(c)
    pos, opt = [r for r in rows if r[2]], [r for r in rows if not r[2]]
    width = max([len(r[0]) for r in rows] + [10])
    for title, items in (("Arguments", pos), ("Options", opt + [("-h, --help", "show this help", False)])):
        if items:
            lines += ["", title + ":"] + [f"  {left:<{width}}  {text}" for left, text, _ in items]
    if c.examples:
        w = max(len(e) for e, _ in c.examples)
        lines += ["", "Examples:"] + [f"  {e:<{w}}  {paint(what, 'dim')}" for e, what in c.examples]
    notes = []
    if c.rescue:
        notes.append("Works with only Docker and the disks (rescue).")
    if c.changes_state:
        notes.append("Changes live state: says what it will do and asks first.")
    if notes:
        lines += [""] + ["  " + n for n in notes]
    if c.see_also:
        lines += ["", "See also: " + ", ".join(f"{s}(1)" if s.startswith("gaia-") and s[5:] not in TOPICS else f"{s}(7)"
                                               for s in c.see_also)]
    return "\n".join(lines)


def overview() -> str:
    width = max(len(c.name) for c in ordered())
    lines = [heading("gaia") + f" {__version__} — talk to GAIA and look after her", "", _wrap(ABOUT), "",
             "Usage: gaia [--json] [--no-color] [COMMAND [ARGS]]", "", "Commands:"]
    for c in ordered():
        if c.path[0].startswith("_"):
            continue
        lines.append(f"  {c.name:<{width}}  {c.summary}")
    if TOPICS:
        tw = max(len(t) for t in TOPICS)
        lines += ["", "Topics (gaia help TOPIC, or man gaia-TOPIC):"]
        lines += [f"  {t.name:<{tw}}  {t.summary}" for t in sorted(TOPICS.values(), key=lambda t: t.name)]
    lines += ["", "gaia help COMMAND shows one command in full."]
    return "\n".join(lines)


def topic_help(name: str) -> str:
    t = TOPICS[name]
    return heading(f"{t.name}") + f" — {t.summary}\n\n" + _wrap(t.text)


# ── man pages ──────────────────────────────────────────────────────────

def _roff(text: str) -> str:
    """Escape plain text for troff."""
    text = text.replace("\\", "\\e").replace("-", "\\-").replace("`", "\\(ga")
    return "\n".join(("\\&" + ln) if ln.startswith((".", "'")) else ln for ln in text.splitlines())


def _roff_paras(text: str) -> str:
    out = []
    for para in text.split("\n\n"):
        if para.startswith("  "):
            out.append(".PP\n.nf\n" + _roff(textwrap.dedent(para)) + "\n.fi")
        else:
            out.append(".PP\n" + _roff(" ".join(para.split())))
    return "\n".join(out)


def _th(name: str, section: int) -> str:
    stamp = os.environ.get("SOURCE_DATE_EPOCH")
    day = date.fromtimestamp(int(stamp)).isoformat() if stamp else date.today().isoformat()
    return f'.TH {name.upper()} {section} "{day}" "gaia {__version__}" "GAIA Manual"'


def man_command(c: Command) -> str:
    out = [_th(c.man_name, 1), ".SH NAME", f"{_roff(c.man_name)} \\- {_roff(c.summary)}",
           ".SH SYNOPSIS", ".B " + _roff(usage(c)), ".SH DESCRIPTION", _roff_paras(c.description)]
    rows = _arg_rows(c)
    if rows:
        out.append(".SH OPTIONS")
        for left, text, _ in rows:
            out += [".TP", ".B " + _roff(left), _roff(text)]
    if c.examples:
        out.append(".SH EXAMPLES")
        for e, what in c.examples:
            out += [".TP", ".B " + _roff(e), _roff(what)]
    if c.rescue or c.changes_state:
        out.append(".SH NOTES")
        if c.rescue:
            out.append(".PP\nWorks with only Docker and the disks: no GAIA service needs to be running.")
        if c.changes_state:
            out.append(".PP\nChanges live state: it says what it will do and asks first.")
    see = ["gaia(1)"] + [f"{s}({7 if s[5:] in TOPICS else 1})" for s in c.see_also]
    out += [".SH SEE ALSO", _roff(", ".join(see))]
    return "\n".join(out) + "\n"


def man_topic(name: str) -> str:
    t = TOPICS[name]
    return "\n".join([_th(f"gaia-{t.name}", 7), ".SH NAME", f"gaia\\-{_roff(t.name)} \\- {_roff(t.summary)}",
                      ".SH DESCRIPTION", _roff_paras(t.text), ".SH SEE ALSO", "gaia(1)"]) + "\n"


def man_overview() -> str:
    out = [_th("gaia", 1), ".SH NAME", "gaia \\- talk to GAIA and look after her", ".SH SYNOPSIS",
           ".B gaia\n[\\-\\-json] [\\-\\-no\\-color]\n.I command\n[\\fIargs\\fR]", ".SH DESCRIPTION", _roff_paras(ABOUT),
           ".SH COMMANDS"]
    for c in ordered():
        if c.path[0].startswith("_"):
            continue
        out += [".TP", f".B gaia {_roff(c.name)}", _roff(c.summary) + f" See \\fB{_roff(c.man_name)}\\fR(1)."]
    out += [".SH GLOBAL OPTIONS", ".TP", ".B \\-\\-json", "Print machine-readable JSON where a command supports it.",
            ".TP", ".B \\-\\-no\\-color", "No colour (also when NO_COLOR is set or output isn't a terminal).",
            ".SH ENVIRONMENT", ".TP", ".B GAIA_<SERVICE>_URL",
            "Where to reach a service, e.g. GAIA_ORCHESTRATOR_URL (default http://127.0.0.1:6410).",
            ".TP", ".B GAIA_USER_TZ", "The timezone times are shown in (default America/Los_Angeles).",
            ".TP", ".B GAIA_CLI_KEY", "Where the gaia key is, if not ~/.gaia/secrets/gaia_cli_key.",
            ".SH FILES", ".TP", ".I ~/.gaia/secrets/gaia_cli_key",
            "The key that signs your messages to her; readable only by you. See \\fBgaia\\-identity\\fR(7).",
            ".TP", ".I ~/.local/state/gaia/history", "What you have typed in conversations, for the arrow keys."]
    if TOPICS:
        out.append(".SH TOPICS")
        for t in sorted(TOPICS.values(), key=lambda t: t.name):
            out += [".TP", f".B gaia\\-{_roff(t.name)}(7)", _roff(t.summary)]
    see = [f"{c.man_name}(1)" for c in ordered() if not c.path[0].startswith("_")]
    out += [".SH SEE ALSO", _roff(", ".join(see))]
    return "\n".join(out) + "\n"


def man_pages() -> Dict[str, str]:
    """filename -> page."""
    pages = {"gaia.1": man_overview()}
    for c in ordered():
        if not c.path[0].startswith("_"):
            pages[f"{c.man_name}.1"] = man_command(c)
    for name in TOPICS:
        pages[f"gaia-{name}.7"] = man_topic(name)
    return pages


# ── completion ─────────────────────────────────────────────────────────
# Static words are written into the script; what changes (running services)
# is asked of `gaia __complete services` as you type.

def _completion_table() -> Dict[str, dict]:
    """command name -> {"options": [...], "positional": completer or [choices]}."""
    out = {}
    for c in ordered():
        if c.path[0].startswith("_"):
            continue
        opts = ["--help"] + [x for a in c.args if not a.positional for x in (a.short, a.name) if x]
        pos = next((a for a in c.args if a.positional), None)
        out[c.name] = {"options": opts,
                       "positional": (list(pos.choices) if pos and pos.choices else (pos.complete if pos else ""))}
    return out


def bash_completion() -> str:
    table = _completion_table()
    top = sorted({n.split()[0] for n in table})
    cases = []
    for name, t in sorted(table.items()):
        pos = t["positional"]
        posw = (f'$(gaia __complete {pos} 2>/dev/null)' if isinstance(pos, str) and pos
                else " ".join(pos) if pos else "")
        cases.append(f'    "{name}")\n      opts="{" ".join(t["options"])}"; words="{posw}" ;;')
    return f"""# bash completion for gaia (generated: gaia completion bash)
_gaia() {{
  local cur cmd opts words i
  cur="${{COMP_WORDS[COMP_CWORD]}}"
  cmd=""
  for ((i = 1; i < COMP_CWORD; i++)); do
    case "${{COMP_WORDS[i]}}" in -*) ;; *) cmd="${{cmd:+$cmd }}${{COMP_WORDS[i]}}" ;; esac
  done
  if [[ -z "$cmd" ]]; then
    COMPREPLY=( $(compgen -W "{' '.join(top)} --json --no-color --help" -- "$cur") )
    return
  fi
  case "${{cmd%% *}}" in
    help) COMPREPLY=( $(compgen -W "$(gaia __complete commands 2>/dev/null) $(gaia __complete topics 2>/dev/null)" -- "$cur") ); return ;;
  esac
  opts=""; words=""
  case "$cmd" in
{chr(10).join(cases)}
  esac
  if [[ "$cur" == -* ]]; then
    COMPREPLY=( $(compgen -W "$opts" -- "$cur") )
  else
    COMPREPLY=( $(compgen -W "$words" -- "$cur") )
  fi
}}
complete -F _gaia gaia
"""


def zsh_completion() -> str:
    table = _completion_table()
    entries = []
    for name, t in sorted(table.items()):
        if " " in name:
            continue
        summary = COMMANDS[(name,)].summary.replace("'", "'\\''").replace(":", "\\:")
        entries.append(f"    '{name}:{summary}'")
    cases = []
    for name, t in sorted(table.items()):
        if " " in name:
            continue
        pos = t["positional"]
        if isinstance(pos, str) and pos:
            words = f'$(gaia __complete {pos} 2>/dev/null)'
        else:
            words = " ".join(pos) if pos else ""
        cases.append(f'    {name}) compadd -- {" ".join(t["options"])} {words} ;;')
    return f"""#compdef gaia
# zsh completion for gaia (generated: gaia completion zsh)
_gaia() {{
  local -a cmds
  cmds=(
{chr(10).join(entries)}
  )
  if (( CURRENT == 2 )); then
    _describe 'gaia command' cmds
    compadd -- --json --no-color --help
    return
  fi
  case "${{words[2]}}" in
    help) compadd -- $(gaia __complete commands 2>/dev/null) $(gaia __complete topics 2>/dev/null) ;;
{chr(10).join(cases)}
  esac
}}
_gaia "$@"
"""


def fish_completion() -> str:
    table = _completion_table()
    lines = ["# fish completion for gaia (generated: gaia completion fish)",
             "complete -c gaia -f",
             "complete -c gaia -n __fish_use_subcommand -l json -d 'JSON output'",
             "complete -c gaia -n __fish_use_subcommand -l no-color -d 'no colour'"]
    for name, t in sorted(table.items()):
        if " " in name:
            continue
        summary = COMMANDS[(name,)].summary.replace("'", "\\'")
        lines.append(f"complete -c gaia -n __fish_use_subcommand -a {name} -d '{summary}'")
        for a in COMMANDS[(name,)].args:
            if a.positional:
                src = (f"(gaia __complete {a.complete} 2>/dev/null)" if a.complete
                       else " ".join(a.choices))
                if src:
                    lines.append(f"complete -c gaia -n '__fish_seen_subcommand_from {name}' -a '{src}'")
                continue
            parts = [f"complete -c gaia -n '__fish_seen_subcommand_from {name}'", f"-l {a.name.lstrip('-')}"]
            if a.short:
                parts.append(f"-s {a.short.lstrip('-')}")
            if not a.flag:
                parts.append("-r")
            parts.append(f"-d '{a.help.replace(chr(39), chr(92) + chr(39))}'")
            lines.append(" ".join(parts))
    lines.append("complete -c gaia -n '__fish_seen_subcommand_from help' "
                 "-a '(gaia __complete commands 2>/dev/null) (gaia __complete topics 2>/dev/null)'")
    return "\n".join(lines) + "\n"


COMPLETION = {"bash": bash_completion, "zsh": zsh_completion, "fish": fish_completion}


# ── wiki reference ─────────────────────────────────────────────────────

def markdown() -> str:
    out = [f"# gaia {__version__} command reference", "", "Generated from the command registry "
           "(`gaia docs markdown`); edit the commands, not this page.", "", ABOUT, ""]
    for c in ordered():
        if c.path[0].startswith("_"):
            continue
        out += [f"## gaia {c.name}", "", c.summary + ".", "", "```", usage(c), "```", "", c.description, ""]
        rows = _arg_rows(c)
        if rows:
            out += ["| Argument | Meaning |", "|---|---|"] + [f"| `{left}` | {text} |" for left, text, _ in rows] + [""]
        if c.examples:
            out += ["| Example | Does |", "|---|---|"] + [f"| `{e}` | {w} |" for e, w in c.examples] + [""]
    for t in sorted(TOPICS.values(), key=lambda t: t.name):
        out += [f"## Topic: {t.name}", "", t.summary + ".", "", t.text, ""]
    return "\n".join(out)


# ── the commands about the docs ────────────────────────────────────────

@command("help", summary="Help on gaia, a command, or a topic",
         description="""
With nothing after it, the list of commands and topics. With a command
(gaia help logs) that command in full; with a topic (gaia help rescue) the
topic. Every page here is also a man page.
""",
         args=[Arg("words", "a command or a topic", complete="commands", optional=True)],
         examples=[("gaia help", "everything there is"), ("gaia help logs", "one command"),
                   ("gaia help gears", "a topic")],
         see_also=["gaia-man"], rescue=True)
def help_cmd(args, ctx) -> int:
    words = args.words or []
    if not words:
        print(overview())
        return 0
    from .registry import find
    c = find(words)
    if c and len(c.path) == len(words):
        print(command_help(c))
        return 0
    if len(words) == 1 and words[0] in TOPICS:
        print(topic_help(words[0]))
        return 0
    print(f"nothing called '{' '.join(words)}'. gaia help lists what there is.")
    return 1


@command("completion", summary="Tab completion for your shell",
         description="""
Print the completion script for bash, zsh or fish. Load it once in your
shell's startup file, or write it where your shell looks for completions.

  bash:  gaia completion bash > ~/.local/share/bash-completion/completions/gaia
  zsh:   gaia completion zsh > ~/.zfunc/_gaia   (with fpath+=~/.zfunc)
  fish:  gaia completion fish > ~/.config/fish/completions/gaia.fish
""",
         args=[Arg("shell", "the shell", choices=SHELLS)],
         examples=[("gaia completion bash", "the bash script"),
                   ("source <(gaia completion bash)", "load it into this shell")],
         see_also=["gaia-man"], rescue=True)
def completion_cmd(args, ctx) -> int:
    print(COMPLETION[args.shell](), end="")
    return 0


@command("man", summary="Write or install the man pages",
         description="""
Write gaia's man pages (gaia(1), one per command, and the topics in
section 7) into a directory, by default ~/.local/share/man, under man1 and
man7. Then `man gaia` and `man gaia-logs` work.
""",
         args=[Arg("--dir", "the man directory to write into", metavar="DIR",
                   default="~/.local/share/man")],
         examples=[("gaia man", "install for your user"), ("gaia man --dir ./man", "write them here")],
         see_also=["gaia-help"], rescue=True)
def man_cmd(args, ctx) -> int:
    base = os.path.expanduser(args.dir)
    pages = man_pages()
    for name, text in pages.items():
        section = name.rsplit(".", 1)[1]
        os.makedirs(os.path.join(base, f"man{section}"), exist_ok=True)
        with open(os.path.join(base, f"man{section}", name), "w", encoding="utf-8") as fh:
            fh.write(text)
    print(f"wrote {len(pages)} man pages to {base}")
    return 0


@command("docs", summary="The command reference as markdown, for the wiki",
         description="Print the whole reference (every command and topic) as markdown.",
         args=[Arg("format", "the format", choices=("markdown",))],
         examples=[("gaia docs markdown > reference.md", "write the wiki page")], rescue=True)
def docs_cmd(args, ctx) -> int:
    print(markdown())
    return 0


def complete_words(kind: str, ctx) -> List[str]:
    """For the completion scripts: what may come next."""
    if kind == "commands":
        return [c.name for c in ordered() if not c.path[0].startswith("_")]
    if kind == "topics":
        return sorted(TOPICS)
    if kind == "shells":
        return list(SHELLS)
    if kind == "services":
        from .commands import service_names
        names = service_names(ctx)
        mine = [n for n in names if n.startswith("gaia-")]
        return [n[5:] for n in mine] + mine + [n for n in names if not n.startswith("gaia-")]
    return []

