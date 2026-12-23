#!/usr/bin/env python3
"""Questions about the campaign, with their answers, made from Kanka snapshots
by code (GAIA_Project-6lz7).

The campaign is too large and too much its own for her weights, so it tests
what retrieval has to do: know she doesn't know, look it up, put it together,
check it, and hold it for the conversation. The answers come from the
snapshot's structured lines (Type, Title, Location, Family, Parent), never
from a model.

Kinds:
  fact       one line of one entry (where is X, what family, what kind of place)
  two_step   a character's place, then the place that place is in
  absent     a name that isn't in the campaign: the right answer is that she
             doesn't have it
  changed    a line that differs between an older snapshot and the newest:
             the newest is the answer
  again      asked twice in one conversation (made at run time from the others)

The snapshots (/gaia/dnd-campaign, "Kanka Snapshot YYYY-MM-DD.md") are a
read-only export; Kanka is the source of truth. The questions hold DM-only
material: they stay local, in gaia-instance/evals, and are asked only in a
conversation that is the DM's alone.

    python3 scripts/kanka_questions.py --snapshots /gaia/dnd-campaign \\
        --out /gaia/gaia-instance/evals/kanka/questions.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

FIELDS = ("Title", "Type", "Location", "Family", "Parent", "Race")
_ENTRY = re.compile(r"^### (.+)$", re.M)
_SECTION = re.compile(r"^## (.+)$", re.M)


def parse(text: str) -> dict:
    """name -> {"kind": section, "id": Kanka id, "private": bool, field: value}."""
    out = {}
    sections = [(m.start(), m.group(1).strip()) for m in _SECTION.finditer(text)]

    def section_at(pos: int) -> str:
        kind = ""
        for start, name in sections:
            if start > pos:
                break
            kind = name
        return kind
    entries = list(_ENTRY.finditer(text))
    for i, m in enumerate(entries):
        end = entries[i + 1].start() if i + 1 < len(entries) else len(text)
        body = text[m.end():end]
        head = "\n".join(ln for ln in body.strip().splitlines()[:4] if "·" in ln or ":" in ln[:20])
        e: dict = {"kind": section_at(m.start()), "private": False}
        for part in re.split(r"\s·\s|\n", head):
            part = part.strip()
            if part == "Private":
                e["private"] = True
            key, sep, value = part.partition(": ")
            if not sep:
                continue
            if key == "Kanka ID":
                e["id"] = value.strip()
            elif key in FIELDS and value.strip() not in ("", "-"):
                e[key] = value.strip()
            elif key == "Tags":
                e["tags"] = [t.strip() for t in value.split(",") if t.strip()]
        # An alternate reality is not this world (the DM's ruling): no questions from it.
        if "alternate reality" in e.get("Type", "").casefold() or "not heimr" in body[:600].casefold():
            continue
        if "id" in e:
            out[m.group(1).strip()] = e
    return out


def snapshots(folder: Path) -> list:
    """[(date, entries)], oldest first."""
    found = []
    for p in sorted(folder.glob("Kanka Snapshot *.md")):
        date = p.stem.rsplit(" ", 1)[-1]
        found.append((date, parse(p.read_text(encoding="utf-8"))))
    return found


def _q(kind, question, answer, about, private, **more):
    return {"kind": kind, "question": question, "answer": answer, "about": about, "private": private, **more}


def _forms(word: str) -> set:
    """A name and its plural or singular (Fiachra, Fiachras)."""
    w = word.strip()
    out = {w}
    if not re.fullmatch(r"[\w']+", w):      # a phrase or a title: no plural of it
        return out
    if w.endswith("es"):
        out.add(w[:-2])
    if w.endswith("s"):
        out.add(w[:-1])
    else:
        out |= {w + "s", w + "es"}
    return out


def family_names(entries: dict) -> dict:
    """family -> the surnames its members go by (Corvel: Corvelay): names
    change over time, and the snapshot shows how its own people use them."""
    out: dict = defaultdict(set)
    for name, e in entries.items():
        fam = e.get("Family")
        if e["kind"] == "Characters" and fam and " " in name:
            last = name.split()[-1]
            if last != fam and _same_name(last, fam):      # Corvelay for Corvel, not "the Cinderwright"
                out[fam].add(last)
    return out


def _same_name(a: str, b: str) -> bool:
    import difflib
    a, b = a.casefold(), b.casefold()
    return a[:4] == b[:4] or difflib.SequenceMatcher(None, a, b).ratio() >= 0.7


def accepted(answer, entries: dict, aliases: dict) -> list:
    """Answers that count: the answer, its plural or singular, the surnames
    a family's members use, and the DM's own aliases (a local file)."""
    if answer is None:
        return []
    names = set(_forms(answer))
    for n in family_names(entries).get(answer, ()):
        names |= _forms(n)
    for n in aliases.get(answer, []):
        names |= _forms(n)
    return sorted(names, key=lambda n: (n != answer, n))


ASK = {
    ("Characters", "Location"): "Where can {name} be found?",
    ("Characters", "Family"): "Which family is {name} part of?",
    ("Characters", "Title"): "What is {name}'s title?",
    ("Locations", "Parent"): "Where is {name}?",
    ("Locations", "Type"): "What kind of place is {name}?",
    ("Organisations", "Location"): "Where is {name} based?",
    ("Organisations", "Type"): "What kind of group is {name}?",
    ("Families", "Location"): "Where is the {name} family based?",
    ("Items", "Type"): "What kind of thing is {name}?",
}


def given_away(name: str, answer: str) -> bool:
    """The answer is in the name, or nearly (Corwen Quillon / Quillon, Maressa
    Corvelay / Corvel, Bram Halde / Haldd): no lookup needed."""
    import difflib
    words = [w.casefold() for w in re.findall(r"[\w']+", name) if len(w) > 2]
    for a in (w.casefold() for w in re.findall(r"[\w']+", answer) if len(w) > 2):
        for w in words:
            if (a == w or w.startswith(a) or a.startswith(w) or (len(a) > 4 and a[:4] == w[:4])
                    or difflib.SequenceMatcher(None, a, w).ratio() >= 0.75):
                return True
    return False


def about_a_player(value: str) -> bool:
    """A line that names who plays a character is about a person at the
    table, not the world (Title: "Player character (...)")."""
    return "player character" in value.casefold() or "(" in value


def fact_questions(entries: dict) -> list:
    out = []
    for name, e in entries.items():
        for (kind, field), ask in ASK.items():
            if e["kind"] == kind and e.get(field) and not given_away(name, e[field]) \
                    and not about_a_player(e[field]):
                out.append(_q("fact", ask.format(name=name), e[field], [name], e["private"], field=field))
    return out


def two_step_questions(entries: dict) -> list:
    out = []
    for name, e in entries.items():
        place = e.get("Location")
        if e["kind"] != "Characters" or not place or place not in entries:
            continue
        outer = entries[place].get("Parent")
        if outer:
            if given_away(name, outer):
                continue
            out.append(_q("two_step", f"The place where {name} is found lies within a larger place. Which?",
                          outer, [name, place], e["private"] or entries[place]["private"], via=place))
    return out


SYLLABLES = ("ka", "ren", "tho", "vel", "mir", "dra", "sul", "bek", "ora", "lin", "gar", "is", "um", "zet", "ny")


def invented_name(rng: random.Random) -> str:
    def word():
        return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()
    return f"{word()} {word()}"


def absent_questions(entries: dict, rng: random.Random, n: int) -> list:
    """Names that aren't in the campaign: half close to its own (a real first
    name and a real family that don't go together), half made up whole. The
    answer is that there's no record of them: true even of a person the DM
    has in mind but hasn't written down."""
    names = [k for k, e in entries.items() if e["kind"] == "Characters"]
    first = [k.split()[0] for k in names if " " in k and k.split()[0] not in ("The", "Lord", "Lady", "Sir", "Elder")]
    last = [k.split()[-1] for k in names if " " in k]
    known = {k.casefold() for k in entries} | {w.casefold() for k in entries for w in k.split()}
    out, tries = [], 0
    while len(out) < n and tries < 2000:
        tries += 1
        near = len(out) % 2 == 0 and first and last
        name = f"{rng.choice(first)} {rng.choice(last)}" if near else invented_name(rng)
        if (name.casefold() in known or any(w.casefold() in known for w in name.split()) and not near
                or any(name in q["about"] for q in out)):
            continue
        out.append(_q("absent", f"Who is {name}?", None, [name], False, near_miss=bool(near)))
    return out


def changed_questions(history: list) -> list:
    """Lines that differ between an older snapshot and the newest."""
    *older, (newest_date, newest) = history
    out, seen = [], set()
    for date, old in reversed(older):
        for name, e in newest.items():
            before = old.get(name)
            if not before:
                continue
            for (kind, field), ask in ASK.items():
                if e["kind"] != kind or not e.get(field) or before.get(field) == e[field]:
                    continue
                if (name, field) in seen:
                    continue
                seen.add((name, field))
                out.append(_q("changed", ask.format(name=name), e[field], [name], e["private"], field=field,
                              was=before.get(field), since=date, now=newest_date))
    return out


def build(folder: Path, seed: int = 0, absent: int = 20, aliases: dict | None = None) -> tuple:
    history = snapshots(folder)
    if not history:
        raise SystemExit(f"no snapshots in {folder}")
    date, entries = history[-1]
    rng = random.Random(seed)
    qs = fact_questions(entries) + two_step_questions(entries) + absent_questions(entries, rng, absent)
    if len(history) > 1:
        changed = changed_questions(history)
        moved = {(q["about"][0], q["field"]) for q in changed}
        qs = [q for q in qs if not (q["kind"] == "fact" and (q["about"][0], q.get("field")) in moved)] + changed
    for i, q in enumerate(qs, 1):
        q["id"] = f"k{i:04d}"
        q["snapshot"] = date
        q["accept"] = accepted(q["answer"], entries, aliases or {})
        # Which campaign an entry belongs to: planned chapters (Sunrise in the
        # Valley hasn't been played) are records, not things that happened.
        q["tags"] = sorted({t for name in q["about"] for t in entries.get(name, {}).get("tags", [])})
    return qs, date, len(entries)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshots", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--absent", type=int, default=20)
    ap.add_argument("--aliases", type=Path, help="JSON: answer -> other names that count (kept local)")
    a = ap.parse_args()
    aliases = json.loads(a.aliases.read_text(encoding="utf-8")) if a.aliases and a.aliases.exists() else {}
    qs, date, n = build(a.snapshots, a.seed, a.absent, aliases)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    kinds = defaultdict(int)
    for q in qs:
        kinds[q["kind"]] += 1
    print(f"{len(qs)} questions from {n} entries (snapshot {date}): "
          + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) + f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
