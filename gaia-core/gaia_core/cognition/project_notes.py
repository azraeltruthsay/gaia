"""Keep a project's record from its conversation (2fmh).

Every heartbeat (about 20 minutes), for each project with new messages in
its channels, Core reads them and lists what came up: ideas, questions,
decisions, each with the exact words it came from. Code keeps an item only
when those words are in that message, and only a person's words decide
(a decision she proposes is kept as an idea). Never wakes her.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("GAIA.ProjectNotes")

MAX_MESSAGES = 12
_LINE = re.compile(r"^\s*(?:[-*]\s*)?(IDEA|QUESTION|DECIDED|DROPPED|ANSWERED)\s*\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*$", re.I)
_SPEAKER = re.compile(r"^([^:\n]{1,40}):\s+")
_DECIDES = re.compile(r"\b(decid|we'?ll (use|go|do|make)|let'?s (go|use|do|make|stick)|we'?re (using|going)|"
                      r"agreed|settled|final answer|for sure|definitely)", re.I)

_NOT = re.compile(r"\b(not|haven'?t|hasn'?t|isn'?t|aren'?t|won'?t|don'?t|didn'?t|undecided|maybe|might|could)\b", re.I)

SYSTEM = ("You keep the notes for a game-design brainstorm. You list what was said; "
          "you don't add ideas of your own.")
INSTRUCTION = """Below are new messages from the brainstorm, numbered. The project record so far is above them.

List what these messages add to the record, one line each:
IDEA | <message number> | <exact words from that message> | <the idea, in one short line>
QUESTION | <message number> | <exact words from that message> | <the open question, in one short line>
DECIDED | <message number> | <exact words from that message> | <what was settled, in one short line>
DROPPED | <message number> | <exact words from that message> | <the [id] of the idea or question they set aside>
ANSWERED | <message number> | <exact words from that message> | <the [id] of the question it answers>

In a brainstorm most messages hold an idea or a question: list every one, several from one message if it has several. A QUESTION line is the question itself, as a question. DECIDED only when someone settles something. Skip greetings, thanks and plain agreement. Write NONE if nothing is new."""


# Reworded repeats (b9rd). Word overlap misses a paraphrase, and the embedder
# alone can't tell one either: two different ideas about the same subject
# scored 0.86, above a real repeat (0.72). So the embedder only picks the nearest kept items, and she picks
# among them blind: shown with unrelated decoys, NONE allowed, and asked
# both ways (is the new one a repeat of the kept one, and the kept one of
# the new). Code merges only when both answers name the same near item. On
# labelled cases from a real brainstorm: 16/18, no false merge; the misses
# keep a repeat as its own item, the safe side.
REPEAT_NEAR = 0.5
REPEAT_CANDIDATES = 3
REPEAT_DECOYS = 3
REPEAT_SYSTEM = "You keep the notes of a brainstorm. You compare notes; you don't add ideas of your own."


def _repeat_question(new: str, pool: List[str]) -> str:
    lines = "\n".join(f"{k + 1}. {t}" for k, t in enumerate(pool))
    return (f"Notes already kept:\n{lines}\n\nNew note: {new}\n\n"
            "Is the new note a repeat of one of the kept notes: the same idea in other words, adding nothing? "
            "A note that adds something, narrows it, or is about another part of the game is not a repeat. "
            "Answer with the number of the note it repeats, or NONE.")


def _picked(answer: str, pool: List[str]) -> Optional[int]:
    answer = (answer or "").strip()
    if not answer or answer.upper().startswith("NONE"):
        return None
    m = re.match(r"\D{0,12}?(\d+)", answer)
    k = int(m.group(1)) - 1 if m else -1
    return k if 0 <= k < len(pool) else None


def find_repeat(text: str, kept: List[dict], judge: Callable[[List[dict]], str],
                encode: Callable[[List[str]], "object"]) -> str:
    """The id of a kept item that says the same as text, or ''."""
    import numpy as np
    kept = [k for k in kept if k.get("text")]
    if not kept or not text:
        return ""
    vecs = np.asarray(encode([text] + [k["text"] for k in kept]), dtype=np.float32)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    sims = vecs[1:] @ vecs[0]
    order = [int(i) for i in np.argsort(-sims)]
    near = [kept[i] for i in order[:REPEAT_CANDIDATES] if sims[i] >= REPEAT_NEAR]
    if not near:
        return ""
    rng = random.Random(hashlib.sha256(text.encode()).hexdigest())
    rest = [kept[i] for i in order[REPEAT_CANDIDATES:] if sims[i] < REPEAT_NEAR]
    pool = near + rng.sample(rest, min(REPEAT_DECOYS, len(rest)))
    rng.shuffle(pool)

    def ask(new: str, texts: List[str]) -> Optional[int]:
        return _picked(judge([{"role": "system", "content": REPEAT_SYSTEM},
                              {"role": "user", "content": _repeat_question(new, texts)}]), texts)

    k = ask(text, [p["text"] for p in pool])
    if k is None or pool[k] not in near:
        return ""
    hit = pool[k]
    back = [text if p is hit else p["text"] for p in pool]
    if ask(hit["text"], back) != k:
        return ""
    return hit.get("id", "")


def _encoder():
    try:
        from gaia_core.memory.session_history_indexer import _get_embed_model
        model = _get_embed_model()
    except Exception:  # noqa: BLE001 - no embedder: word overlap only
        return None
    if model is None:
        return None
    return lambda texts: model.encode(texts, show_progress_bar=False)


def _state_path(name: str) -> Path:
    from gaia_common.utils import project_record
    return project_record.root() / name / "notes_state.json"


def _speaker(text: str) -> str:
    m = _SPEAKER.match(text or "")
    return m.group(1).strip() if m else ""


def _after(at: str, since: str) -> bool:
    if not since:
        return True
    try:
        return datetime.fromisoformat(at) > datetime.fromisoformat(since)
    except ValueError:
        return at > since


def new_messages(name: str, meta: dict, since: str) -> List[dict]:
    """Messages in the project's channels after `since`, oldest first:
    {n, at, by, text}. From the chat log, which has each message as it
    arrives (her conversation memory gets one she doesn't answer only when
    she next replies). Hers are included: they can raise ideas too."""
    from gaia_core.memory.chat_log import messages
    rows = []
    for sid in meta.get("channels") or []:
        for role, at, text in messages(sid):
            if not at or not _after(at, since):
                continue
            if role == "assistant":
                rows.append({"at": at, "by": "GAIA", "text": "GAIA: " + text, "side": 1})
            else:
                rows.append({"at": at, "by": _speaker(text), "text": text, "side": 0})
    rows.sort(key=lambda r: (r["at"], r["side"]))
    if len(rows) > MAX_MESSAGES:
        # Cut at an exchange boundary: the next pass starts after the last kept.
        cut = rows[:MAX_MESSAGES]
        whole = [r for r in cut if r["at"] != rows[MAX_MESSAGES]["at"]]
        rows = whole or cut
    for i, r in enumerate(rows, 1):
        r["n"] = i
    return rows


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", (text or "").lower())).strip()


def parse(text: str, msgs: List[dict]) -> List[dict]:
    """Lines whose quote is in the message they name; a decision only from a
    person, in words that settle something (else it's an idea)."""
    by_n = {m["n"]: m for m in msgs}
    out = []
    for line in (text or "").splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        kind, n, quote, said = m.group(1).lower(), int(m.group(2)), m.group(3).strip(' "“”'), m.group(4)
        msg = by_n.get(n)
        if not msg or len(_norm(quote)) < 8 or _norm(quote) not in _norm(msg["text"]):
            continue
        # The deciding words must be in what was quoted, not merely in the
        # message: "we haven't settled on what to call those" isn't a
        # decision about the region the same message liked (2026-12-08).
        if kind == "decided" and (msg["by"] == "GAIA" or not _DECIDES.search(quote) or _NOT.search(quote)):
            kind = "idea"
        if kind in ("dropped", "answered"):
            # Only a person sets an item aside or answers it, and it must name one.
            ref = re.search(r"\bp\d+\b", said)
            if msg["by"] == "GAIA" or not ref:
                continue
            said = ref.group(0)
        out.append({"kind": kind, "text": said.strip(), "by": msg["by"], "quote": quote, "at": msg["at"]})
    return out


def run_project(name: str, meta: dict, generate: Callable[[List[dict]], str],
                judge: Optional[Callable[[List[dict]], str]] = None,
                encode: Optional[Callable[[List[str]], "object"]] = None) -> Dict:
    from gaia_common.utils import project_record
    state = {}
    try:
        state = json.loads(_state_path(name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    msgs = new_messages(name, meta, state.get("since", ""))
    if not msgs:
        return {"project": name, "messages": 0, "added": 0}
    record = project_record.block(name, with_ids=True, every_idea=True) or "(nothing yet)"
    numbered = "\n".join(f"{m['n']}. {m['text'][:1200]}" for m in msgs)
    out = generate([{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"{record}\n\nNew messages:\n{numbered}\n\n{INSTRUCTION}"}])
    if not out:
        return {"project": name, "messages": len(msgs), "added": 0, "error": "no answer"}
    added = 0
    for it in parse(out, msgs):
        if it["kind"] in ("dropped", "answered"):
            status = "dropped" if it["kind"] == "dropped" else "answered"
            if project_record.set_status(name, it["text"], status, note=f'{it["by"]}: "{it["quote"]}"'):
                added += 1
        else:
            repeat_of = ""
            if judge and encode:
                kept = [k for k in project_record.items(name)
                        if k.get("kind") == it["kind"] and k.get("status") != "dropped"]
                try:
                    repeat_of = find_repeat(it["text"], kept, judge, encode)
                except Exception:  # noqa: BLE001 - kept as its own item
                    logger.info("repeat check failed", exc_info=True)
            if project_record.add(name, it["kind"], it["text"], by=it["by"], quote=it["quote"],
                                  at=it["at"], repeat_of=repeat_of):
                added += 1
    state["since"] = msgs[-1]["at"]
    _state_path(name).parent.mkdir(parents=True, exist_ok=True)
    _state_path(name).write_text(json.dumps(state), encoding="utf-8")
    logger.info("Project %s: %d new messages, %d items kept", name, len(msgs), added)
    return {"project": name, "messages": len(msgs), "added": added}


def run(generate: Optional[Callable[[List[dict]], str]] = None, model_pool=None,
        judge: Optional[Callable[[List[dict]], str]] = None) -> List[Dict]:
    """One pass over every project. Never raises."""
    try:
        from gaia_common.utils import project_record
        found = project_record.projects()
        if not found:
            return []
        if generate is None:
            if model_pool is None:
                return []
            from gaia_core.cognition.self_review import chat_generator
            generate = chat_generator(model_pool, roles=("core", "prime"), max_tokens=500, temperature=0.1)
            if judge is None:
                judge = chat_generator(model_pool, roles=("core", "prime"), max_tokens=8, temperature=0.0)
        encode = _encoder() if judge else None
        return [run_project(name, meta, generate, judge, encode) for name, meta in found.items()]
    except Exception:  # noqa: BLE001 - see docstring
        logger.warning("project notes failed", exc_info=True)
        return []
