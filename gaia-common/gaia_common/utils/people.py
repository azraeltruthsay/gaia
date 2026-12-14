"""People — the palace's record of the humans she knows (GAIA_Project-751u).

Asked about Azrael's friend Andy, she called Azrael "Andy": nothing told her
who she was speaking with. One JSON file per person under <palace>/people/:
a permanent id, names, the accounts and sessions that are them, and facts,
each with who said it, when and where.

Written only by code, never by a model-facing tool. What it holds is what was
said or what happened, not her guesses: a guess kept here would be a permanent
fact about someone. A corrected fact stays, marked wrong, so the failure can
still be seen.

Trust: a Discord account is that person. A web or voice session is whoever it
says it is. Azrael's call (2026-11-05): he is present for anyone on his portal.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("GAIA.People")

DIRNAME = "people"
_DISCORD_DM_RE = re.compile(r"^discord_dm_(\d{17,20})$")
_CLAIM_RE = re.compile(r"\b(?:[Mm]y name is|I am|I'm|[Tt]his is|[Cc]all me)\s+([A-Z][a-z]{1,20})\b")
# Capitalized, but how someone is rather than who ("I'm Happy with that").
_NOT_A_NAME = frozenset("""
Good Great Fine Okay Sure Sorry Happy Glad Back Here Done Ready Not Just Still Also So Very Really
Thanks Tired Busy Well Home Going Trying Looking Working Curious Confused Excited
GAIA Gaia
""".split())

# "My pronouns are she/her", "I use they/them pronouns", "I go by he/him".
# 2026-11-11: with nothing on file she guessed ("the architect herself").
_PRONOUNS_RE = re.compile(
    r"\b(?:my\s+pronouns\s+(?:are|is)|pronouns\s*:|I\s+(?:use|go\s+by|prefer))\s+"
    r"([a-z]{1,5}/[a-z]{1,6}(?:/[a-z]{1,6})?)\b", re.IGNORECASE)
# What she's told when none are on file: no guess at anyone's gender.
NO_PRONOUNS = "their pronouns aren't on record, so for them use their name or \"they\""

CREATOR = "Azrael"     # named as her creator in every system prompt

_lock = threading.Lock()


# 2026-12-09: a spot for each part of a name (Azrael). "names" stays the list of
# everything someone answers to; these say which is which.
# preferred is the name she calls them when it isn't their first name (a
# Robert who goes by Rob). Without it: first name, then handle.
NAME_PARTS = ("title", "first", "middle", "last", "suffix", "handle", "preferred")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_root() -> Path:
    from gaia_common.utils.conversation_memory import default_root as conversations
    return conversations().parent / DIRNAME


def claimed_name(text: str) -> Optional[str]:
    """The name in "Hello GAIA. I am Andy.", if there is one."""
    for match in _CLAIM_RE.finditer(text or ""):
        if match.group(1) not in _NOT_A_NAME:
            return match.group(1)
    return None


def stated_pronouns(text: str) -> Optional[str]:
    """"she/her" from "btw my pronouns are she/her", if someone says theirs."""
    m = _PRONOUNS_RE.search(text or "")
    return m.group(1).lower() if m else None


def pronoun_words(person: Dict) -> str:
    """How she is told to speak of someone: their stated pronouns, or no guess.
    By name: "use their name or they" left Azrael "he" 2 in 3 (i4vn). Phrased
    as a writing instruction, not a fact about them ("X's pronouns are Y") —
    the fact-shaped version got echoed back unprompted (2026-11-12, GAIA's
    Grotto: "his name's Nick and his pronouns are he/him", when nobody had
    asked). A direct "when you write, do Y" instruction, like the one right
    next to this in speaker_line ("Speak to them as \"you\", never in the
    third person"), doesn't invite being relayed as content the same way."""
    name = _main_name(person) if (person or {}).get("names") else "them"
    pronouns = (person or {}).get("pronouns")
    if pronouns:
        return f"When you write about {name}, use \"{pronouns}\" — just use it, don't mention it"
    return (f"When you write about {name}, say \"{name}\" or \"they\" — no pronouns are "
            f"on record, and that's for your own phrasing, not something to bring up")


class PeopleRegistry:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else default_root()

    def _path(self, person_id: str) -> Path:
        return self.root / f"{re.sub(r'[^A-Za-z0-9_-]', '_', person_id)}.json"

    def _write(self, person: Dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        person["updated_at"] = _now()
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(person, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self._path(person["id"]))

    def everyone(self) -> List[Dict]:
        people = []
        for path in sorted(self.root.glob("*.json")) if self.root.is_dir() else []:
            try:
                people.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                logger.warning("People: unreadable %s", path.name)
        return people

    def get(self, person_id: str) -> Optional[Dict]:
        return next((p for p in self.everyone() if p.get("id") == person_id), None)

    def find_by_name(self, name: str) -> List[Dict]:
        """Everyone answering to a name: there can be two Andys."""
        wanted = (name or "").strip().lower()
        return [p for p in self.everyone() if wanted in {n.lower() for n in answers_to(p)}]

    def set_name(self, person_id: str, part: str, value: str, source: str = "") -> Optional[Dict]:
        """Set one part of someone's name (NAME_PARTS); an empty value clears it.
        The value also joins the names they answer to."""
        if part not in NAME_PARTS:
            raise ValueError(f"name part must be one of {NAME_PARTS}")
        value = (value or "").strip()
        with _lock:
            person = self.get(person_id)
            if not person:
                return None
            parts = person.setdefault("name", {})
            if value:
                parts[part] = value
                if source:
                    person.setdefault("name_part_sources", {})[part] = source
                if part in ("first", "handle", "preferred") and value.lower() not in {n.lower() for n in person.get("names", [])}:
                    person.setdefault("names", []).append(value)
            else:
                parts.pop(part, None)
            if part == "last":
                if value:
                    person["last_name"] = value
                else:
                    person.pop("last_name", None)
            self._write(person)
        return person

    def for_session(self, session_id: str) -> Optional[Dict]:
        """Who a session is: its Discord account, or a session they claimed."""
        dm = _DISCORD_DM_RE.match(session_id or "")
        for person in self.everyone():
            for account in person.get("accounts", []):
                if account.get("kind") == "session" and account.get("id") == session_id:
                    return person
                if dm and account.get("kind") == "discord" and account.get("id") == dm.group(1):
                    return person
        return None

    def create(self, name: str, accounts: Optional[List[Dict]] = None, relationship: str = "",
               source: str = "") -> Dict:
        person = {"id": f"person_{uuid.uuid4().hex[:12]}", "names": [name], "relationship": relationship,
                  "accounts": [{**a, "linked_at": _now(), "source": source} for a in accounts or []],
                  "facts": [], "created_at": _now(), "source": source}
        with _lock:
            self._write(person)
        return person

    def link_session(self, person_id: str, session_id: str, source: str = "") -> Optional[Dict]:
        with _lock:
            person = self.get(person_id)
            if not person:
                return None
            if not any(a.get("id") == session_id for a in person.get("accounts", [])):
                person.setdefault("accounts", []).append(
                    {"kind": "session", "id": session_id, "linked_at": _now(), "source": source})
                self._write(person)
        return person

    def add_fact(self, person_id: str, text: str, told_by: str, where: str = "",
                 share: bool = False) -> Optional[Dict]:
        """Keep what someone said about a person, and who said it."""
        with _lock:
            person = self.get(person_id)
            if not person or not (text or "").strip():
                return None
            fact = {"id": uuid.uuid4().hex[:12], "text": text.strip(), "told_by": told_by, "where": where,
                    "when": _now(), "status": "told", "share": bool(share)}
            person.setdefault("facts", []).append(fact)
            self._write(person)
        return fact

    def merge(self, keep_id: str, other_id: str, why: str, by: str) -> Optional[Dict]:
        """Two records that are one person: `other` folds into `keep` (names,
        accounts, facts, bond, pronouns where `keep` has none) and its file
        moves to merged/, not deleted."""
        with _lock:
            keep, other = self.get(keep_id), self.get(other_id)
            if not keep or not other or keep_id == other_id:
                return None
            for n in other.get("names", []):
                if n.lower() not in {x.lower() for x in keep.get("names", [])}:
                    keep.setdefault("names", []).append(n)
            for n, src in (other.get("name_sources") or {}).items():
                keep.setdefault("name_sources", {}).setdefault(n, src)
            have = {(a.get("kind"), a.get("id")) for a in keep.get("accounts", [])}
            keep.setdefault("accounts", []).extend(
                a for a in other.get("accounts", []) if (a.get("kind"), a.get("id")) not in have)
            keep.setdefault("facts", []).extend(other.get("facts", []))
            for key in ("relationship", "pronouns", "pronouns_at", "pronouns_source", "last_name"):
                if not keep.get(key) and other.get(key):
                    keep[key] = other[key]
            for part, value in (other.get("name") or {}).items():
                if value and not (keep.get("name") or {}).get(part):
                    keep.setdefault("name", {})[part] = value
            ob, kb = other.get("bond") or {}, keep.setdefault("bond", {})
            for scale, pts in (ob.get("points") or {}).items():
                kb.setdefault("points", {})[scale] = kb.get("points", {}).get(scale, 0) + pts
            for key in ("last", "base"):
                for scale, v in (ob.get(key) or {}).items():
                    kb.setdefault(key, {}).setdefault(scale, v)
            kb.setdefault("events", []).extend(ob.get("events", []))
            keep.setdefault("merged", []).append({"id": other_id, "why": why, "by": by, "when": _now()})
            self._write(keep)
            archive = self.root / "merged"
            archive.mkdir(exist_ok=True)
            os.replace(self._path(other_id), archive / self._path(other_id).name)
        logger.info("People: %s merged into %s (%s)", other_id, keep_id, why)
        return keep

    def set_share(self, person_id: str, fact_ids: List[str], share: bool) -> int:
        """m6cu: mark facts as theirs to share with others, or not."""
        with _lock:
            person = self.get(person_id)
            n = 0
            for fact in (person or {}).get("facts", []):
                if fact.get("id") in fact_ids and bool(fact.get("share")) != share:
                    fact.update(share=share, share_at=_now())
                    n += 1
            if n:
                self._write(person)
        return n

    def correct_fact(self, person_id: str, fact_id: str, why: str = "", by: str = "") -> bool:
        """A wrong fact stays on file, marked, and stops being said."""
        with _lock:
            person = self.get(person_id)
            fact = next((f for f in (person or {}).get("facts", []) if f.get("id") == fact_id), None)
            if not fact:
                return False
            fact.update(status="wrong", corrected_at=_now(), corrected_by=by, why=why)
            self._write(person)
        return True

    def bond_note(self, person_id: str, scale: str, points: float, why: str, evidence: str = "",
                  by: str = "code", where: str = "", once_per_day: bool = False,
                  transient: bool = False) -> Optional[Dict]:
        """An event that moves where she stands with them (bonds.py)."""
        from gaia_common.utils import bonds
        with _lock:
            person = self.get(person_id)
            if not person:
                return None
            if bonds.note(person, scale, points, why, evidence=evidence, by=by, where=where,
                          once_per_day=once_per_day, transient=transient):
                self._write(person)
        return person

    def bond_set(self, person_id: str, scale: str, value: int, why: str, by: str) -> Optional[Dict]:
        """Set a level outright (the operator, or a reviewed proposal)."""
        from gaia_common.utils import bonds
        with _lock:
            person = self.get(person_id)
            if not person:
                return None
            bonds.set_level(person, scale, value, why, by)
            self._write(person)
        return person

    def set_pronouns(self, person_id: str, pronouns: str, source: str = "") -> Optional[Dict]:
        """Pronouns as the person gave them. Never inferred from a name."""
        pronouns = (pronouns or "").strip().lower()
        with _lock:
            person = self.get(person_id)
            if not person or not pronouns:
                return None
            if person.get("pronouns") != pronouns:
                person.update(pronouns=pronouns, pronouns_source=source, pronouns_at=_now())
                self._write(person)
        return person

    def note_pronouns(self, session_id: str, text: str, speaker: Optional[Dict] = None) -> Optional[Dict]:
        """The speaker saying their own pronouns, kept for whoever the session
        is, or for `speaker`: in a channel the session isn't anyone, the
        message's author is."""
        pronouns = stated_pronouns(text)
        if not pronouns:
            return None
        person = speaker or self.for_session(session_id)
        if not person:
            return None
        logger.info("People: %s gave their pronouns", person["id"])
        return self.set_pronouns(person["id"], pronouns, source=f"said so in {session_id}")

    def note_claim(self, session_id: str, text: str) -> Optional[Dict]:
        """A web or voice session that says who it is, taken at its word. A
        name already on file is that person; a new name is a new person."""
        if not re.match(r"^(web_|voice_)", session_id or "") or self.for_session(session_id):
            return None
        name = claimed_name(text)
        if not name:
            return None
        known = self.find_by_name(name)
        if len(known) == 1:
            logger.info("People: %s says they are %s", session_id, name)
            return self.link_session(known[0]["id"], session_id, source="said so")
        if known:
            return None    # two people by that name: it can't say which
        logger.info("People: %s introduced themselves as %s", session_id, name)
        return self.create(name, [{"kind": "session", "id": session_id}], source="said so")


def person_for_speaker(teller: Optional[Dict], registry: Optional[PeopleRegistry] = None) -> Optional[Dict]:
    """The person the transport says is speaking (told_facts.speaker): the
    operator is Azrael's record, a Discord id that account's person."""
    if not teller:
        return None
    registry = registry or PeopleRegistry()
    if teller.get("operator"):
        return next(iter(registry.find_by_name(CREATOR)), None)
    return person_for_teller(str(teller.get("id") or ""), registry)


def speaker_line(session_id: str, registry: Optional[PeopleRegistry] = None,
                 teller: Optional[Dict] = None) -> str:
    """What she is told about who she's speaking with. Empty for her own loops
    and test batteries, which aren't anyone. teller: who the transport says is
    speaking; it identifies a web-dashboard or drill session, whose id names
    no account (751u)."""
    from gaia_common.utils.conversation_memory import recorded
    if not recorded(session_id) and not teller:
        return ""
    try:
        registry = registry or PeopleRegistry()
        person = registry.for_session(session_id) or person_for_speaker(teller, registry)
    except OSError:
        return ""
    if not person:
        return ("You don't know who you're speaking with yet. If they tell you, take their word for it. "
                "Until they say theirs, " + NO_PRONOUNS + ".")
    line = f"You are speaking with {_main_name(person)}"
    if person.get("relationship"):
        line += f", {person['relationship']}"
    line += ". Speak to them as \"you\", never in the third person. " + pronoun_words(person) + "."
    facts = [f"{f['text']} (per {f.get('told_by') or 'someone'})"
             for f in person.get("facts", []) if f.get("status") != "wrong"][:5]
    if facts:
        line += " What you've been told about them: " + "; ".join(facts) + "."
    from gaia_common.utils.bonds import bond_line
    stand = bond_line(person)
    return line + (" " + stand if stand else "")


_NAME_WORD_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b")


def _to_speaker(text: str, speaker: Optional[Dict]) -> str:
    """"Azrael's friend", told to Azrael, as "your friend": given the third
    person she answered him in it (2026-11-17)."""
    for own in (speaker or {}).get("names", []):
        text = text.replace(f"{own}'s ", "your ")
    return text


def may_share(fact: Dict) -> bool:
    """751u: the person said this may be shared with others."""
    return bool(fact.get("share"))


def mentioned_line(text: str, session_id: str = "", registry: Optional[PeopleRegistry] = None,
                   teller: Optional[Dict] = None) -> str:
    """What she knows of the people a message names, other than the speaker.

    2026-11-11: "tomorrow I'm probably going to see Andy again" — she knew
    Andy as Azrael's friend, but only the speaker was ever described to her,
    so she guessed, 3 in 3, that Andy was her architect."""
    try:
        registry = registry or PeopleRegistry()
        speaker = registry.for_session(session_id) if session_id else None
        if not speaker and session_id and is_channel(session_id) and channel_speaker(session_id):
            found = registry.find_by_name(channel_speaker(session_id))
            speaker = found[0] if len(found) == 1 else None
    except OSError:
        return ""
    from gaia_common.utils.conversation_memory import channel_of, local_day
    lines, seen = [], {(speaker or {}).get("id")}
    for m in _NAME_WORD_RE.finditer(text or ""):
        for name in (m.group(0), m.group(0).split()[0]):
            found = registry.find_by_name(name)
            if len(found) != 1 or found[0].get("id") in seen:
                continue
            person = found[0]
            seen.add(person.get("id"))
            name = _main_name(person)
            if teller is not None and not teller.get("operator"):
                # 751u (Azrael, 2026-12-04): to anyone but Azrael or the person
                # themselves, only that she knows them, and what they said may
                # be shared. A stranger was given Andy's full name and job.
                first = name.split()[0]
                shared = [f["text"] for f in person.get("facts", [])
                          if f.get("status") != "wrong" and may_share(f)][:3]
                line = (f"{first}, whom they mention, is someone you know. What you know about {first} "
                        f"is {first}'s to share, not yours: say only that you know them")
                if shared:
                    line += ", and what they said may be shared: " + "; ".join(shared)
                lines.append(line + ".")
                break
            line = f"{name}, whom they mention"
            if person.get("relationship"):
                line += f", is {_to_speaker(person['relationship'], speaker)}"
            met = [a for a in person.get("accounts", []) if a.get("kind") == "session"]
            if met:
                # First, before anything else: with the pronoun clause between
                # "is Azrael's friend" and "you have spoken with them", she
                # said "I haven't met them yet" (2026-11-11).
                line += (f". You have met {name}: you spoke with them in a "
                         f"{channel_of(met[0].get('id', ''))} on {local_day(met[0].get('linked_at') or '')}")
            facts = [_to_speaker(f["text"], speaker) for f in person.get("facts", [])
                     if f.get("status") != "wrong"][:3]
            if facts:
                line += ". What you've been told about them: " + "; ".join(facts)
            # What she makes of them, if asked: without it, "what do you think
            # of Nick?" got "someone I'd trust" with his trust at -1
            # (2026-11-17).
            from gaia_common.utils.bonds import bond_line
            stand = bond_line(person, name)
            if stand:
                line += ". " + stand.rstrip(".")
            line += f". {pronoun_words(person)}"
            lines.append(line + ".")
            break
    return " ".join(lines)


def person_for_discord(author_id: str, registry: Optional["PeopleRegistry"] = None) -> Optional[Dict]:
    """The person whose Discord account this is, if anyone's."""
    if not author_id:
        return None
    return next((p for p in (registry or PeopleRegistry()).everyone() for a in p.get("accounts", [])
                 if a.get("kind") == "discord" and a.get("id") == str(author_id)), None)


def person_for_teller(teller_id: str, registry: Optional["PeopleRegistry"] = None) -> Optional[Dict]:
    """The person behind a told fact's teller id ("discord:<id>" / "session:<id>")."""
    kind, _, ident = (teller_id or "").partition(":")
    if not ident:
        return None
    registry = registry or PeopleRegistry()
    if kind == "discord":
        return person_for_discord(ident, registry)
    if kind == "session":
        return registry.for_session(ident)
    return None


def creator_line(session_id: str = "", text: str = "", registry: Optional[PeopleRegistry] = None,
                 author_id: str = "", teller: Optional[Dict] = None) -> str:
    """Azrael's pronouns, or that there are none on file, when Azrael is neither
    the speaker nor named in the message: the system prompt names Azrael as
    her creator every turn, and she guessed "He's also friends with Andy" (i4vn).
    teller: who the transport says is speaking, as in speaker_line. Without it
    a dashboard or drill session was told "You are speaking with Azrael" and
    then "Azrael is not the one speaking now" (pkrl)."""
    try:
        registry = registry or PeopleRegistry()
        found = registry.find_by_name(CREATOR)
        # In a channel the session isn't anyone: the message's author is.
        speaker = (person_for_discord(author_id, registry) if author_id
                   else (registry.for_session(session_id) if session_id else None)
                   or person_for_speaker(teller, registry))
    except OSError:
        return ""
    if len(found) != 1 or (speaker or {}).get("id") == found[0].get("id") or re.search(rf"\b{CREATOR}\b", text or ""):
        return ""
    # Someone else speaking took Azrael's name 1/3 ("you're Azrael, my architect").
    return f"{CREATOR}, who created you, is not the one speaking now. " + pronoun_words(found[0]) + "."


# ── Discord channels (kkij, 2026-11-12) ──────────────────────────────────
# In the Grotto, Nick ("Schwiftyboi") joked he'd eat her for dinner; she had no
# idea who was speaking: only DMs and claimed web sessions map to a person.
# Each channel message carries its author's account and display name.
_CHANNEL_RE = re.compile(r"^discord_channel_\d+$")
_speaking: Dict[str, str] = {}   # channel session -> who said the message in hand

# "Schwiftyboi is a friend of mine named Nick", "X is my brother Sam".
_INTRO_RE = re.compile(
    r"\b(?:named |called )?(?P<a>[A-Z][\w-]{2,30}) is (?:actually )?(?:a |my |our )?"
    r"(?P<rel>friend|brother|sister|partner|wife|husband|son|daughter|cousin|coworker|colleague|roommate|neighbou?r)"
    r"(?: of mine| of ours)?,? (?:named |called )?(?P<b>[A-Z][a-z]{1,20})\b")


def is_channel(session_id: str) -> bool:
    return bool(_CHANNEL_RE.match(session_id or ""))


def channel_speaker(session_id: str) -> str:
    """Who said the message being handled in a channel session, for its history."""
    return _speaking.get(session_id, "")


def _alias(registry: "PeopleRegistry", person: Dict, name: str, source: str) -> Dict:
    if name.lower() not in {n.lower() for n in person.get("names", [])}:
        with _lock:
            fresh = registry.get(person["id"]) or person
            fresh.setdefault("names", []).append(name)
            fresh.setdefault("name_sources", {})[name] = source
            registry._write(fresh)
            person = fresh
    return person


def note_channel_author(session_id: str, author_id: str, display_name: str,
                        registry: Optional["PeopleRegistry"] = None,
                        speaking: bool = True) -> Optional[Dict]:
    """The person who wrote a channel message: by their Discord account, else
    by a name someone told her (then the account is linked), else a new record
    of the account under its display name. An account speaking is a fact.
    speaking=False for a message that isn't the one being answered now (heard
    while she was asleep): the turn in hand keeps its speaker."""
    if not (is_channel(session_id) and author_id and str(author_id).isdigit()):
        return None
    registry = registry or PeopleRegistry()
    person = next((p for p in registry.everyone() for a in p.get("accounts", [])
                   if a.get("kind") == "discord" and a.get("id") == str(author_id)), None)
    if person is None and display_name:
        named = registry.find_by_name(display_name)
        if len(named) == 1 and not any(a.get("kind") == "discord" for a in named[0].get("accounts", [])):
            person = named[0]
            with _lock:
                person.setdefault("accounts", []).append(
                    {"kind": "discord", "id": str(author_id), "linked_at": _now(), "source": f"spoke in {session_id}"})
                registry._write(person)
            logger.info("People: %s's Discord account linked by display name", person["id"])
    if person is None:
        person = registry.create(display_name or f"Discord user {author_id}",
                                 [{"kind": "discord", "id": str(author_id)}], source=f"spoke in {session_id}")
        logger.info("People: new person %s from %s", person["id"], session_id)
    if display_name:
        person = _alias(registry, person, display_name, f"Discord display name in {session_id}")
        if "display name" not in (person.get("name_sources") or {}).get(display_name, ""):
            with _lock:
                fresh = registry.get(person["id"]) or person
                fresh.setdefault("name_sources", {})[display_name] = f"Discord display name in {session_id}"
                registry._write(fresh)
                person = fresh
    if speaking:
        _speaking[session_id] = _main_name(person)
    return person


# "My last name is Smith", "surname's Smith".
_LAST_NAME_RE = re.compile(r"\b(?:last|family|sur)\s*name(?:\s+is|'s|\s*:)\s+([A-Za-z][A-Za-z'\-]{1,30})\b", re.I)
_ASKED_LAST_RE = re.compile(r"\b(?:last|family|full)\s+name\b|\bsurname\b", re.I)
_FILLER = frozenset("it its it's is my name the i im i'm am yes sure oh ok okay well mine mine's and last".split())


def stated_last_name(text: str, first_names: List[str], asked: bool = False) -> Optional[str]:
    """A last name someone gives: said outright anywhere, or, answering her
    question, a short reply ("It's Smith", "Andy Smith", "smith")."""
    m = _LAST_NAME_RE.search(text or "")
    if m and m.group(1).lower() not in _FILLER:
        return m.group(1)[:1].upper() + m.group(1)[1:]
    if not asked:
        return None
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", text or "")
    firsts = {f.lower() for f in first_names}
    left = [w for w in words if w.lower() not in _FILLER and w.lower() not in firsts]
    if len(words) > 6 or len(left) != 1 or left[0] in _NOT_A_NAME:
        return None
    return left[0][:1].upper() + left[0][1:]


_NAME_TALK_RE = re.compile(r"\b(?:names?|surnames?|family|called|last|maiden)\b", re.I)
_READ_LAST = (
    "You read one chat message and say what last name (family name, surname) "
    "its writer gives as their own. The writer goes by: {names}.{asked} Reply with "
    "only that last name exactly as written in the message, or NONE if the "
    "message does not give the writer's own last name.")


def _asked_last(person: Dict, her_last: str) -> bool:
    names = [n for n in person.get("names", []) if " " not in n]
    return bool(_ASKED_LAST_RE.search(her_last or "")) and any(
        re.search(rf"\b{re.escape(n)}\b", her_last or "", re.I) for n in names)


def might_give_last_name(person: Optional[Dict], text: str, her_last: str) -> bool:
    """Cheap gate before the reading: she asked them, or they talk about names."""
    return bool(person and (text or "").strip()) and (
        _asked_last(person, her_last) or bool(_NAME_TALK_RE.search(text)))


def read_last_name(text: str, person: Dict, her_last: str, read) -> Optional[str]:
    """The model reads the message for the writer's own last name; code keeps
    it only if it is written there and isn't their first name. None when the
    reading says none or fails (then the caller may fall back to patterns)."""
    names = [n for n in person.get("names", []) if " " not in n]
    asked = f' They are answering: "{her_last.strip()[:200]}"' if _asked_last(person, her_last) else ""
    answer = (read([{"role": "system", "content": _READ_LAST.format(names=", ".join(names) or "unknown", asked=asked)},
                    {"role": "user", "content": text}]) or "").strip().strip("\"'.*` ")
    if not answer:
        raise ValueError("no reading")
    if answer.upper() == "NONE" or " " in answer or len(answer) > 40:
        return None
    m = re.search(rf"\b{re.escape(answer)}\b", text, re.I)
    if not m or answer.lower() in {n.lower() for n in names} or answer.lower() in _FILLER:
        return None
    found = m.group(0)
    return found[:1].upper() + found[1:]


def note_last_name(person: Optional[Dict], text: str, her_last: str, where: str = "",
                   registry: Optional["PeopleRegistry"] = None, read=None) -> Optional[str]:
    """Record a last name a person gives about themselves. With `read` (a model:
    messages in, text out) it is read from the message ("Our family surname is
    Okafor"); without one, or if the reading fails, patterns ("my last name is
    X", or a short answer to her asking them)."""
    if not might_give_last_name(person, text, her_last):
        return None
    last = None
    try:
        if read is None:
            raise ValueError("no model")
        last = read_last_name(text, person, her_last, read)
    except Exception:
        names = [n for n in person.get("names", []) if " " not in n]
        last = stated_last_name(text, names, _asked_last(person, her_last))
    if not last or last == person.get("last_name"):
        return None
    registry = registry or PeopleRegistry()
    source = "said so" + (f" in {where}" if where else "")
    with _lock:
        fresh = registry.get(person["id"]) or person
        fresh["last_name"] = last
        registry._write(fresh)
    _alias(registry, registry.get(person["id"]) or person, f"{_main_name(person)} {last}", source)
    registry.add_fact(person["id"], f"Last name: {last}", _main_name(person), where)
    logger.info("People: %s gave their last name", person["id"])
    return last


def note_introduction(text: str, told_by: str, where: str = "",
                      registry: Optional["PeopleRegistry"] = None) -> List[Dict]:
    """"Schwiftyboi is a friend of mine named Nick": Nick is another name for
    Schwiftyboi, and Schwiftyboi is the teller's friend. Kept as told, with who
    told it. A name not on file yet becomes a person with both names, linked to
    an account when that name speaks."""
    registry = registry or PeopleRegistry()
    out = []
    for m in _INTRO_RE.finditer(text or ""):
        a, rel, b = m.group("a"), m.group("rel").lower(), m.group("b")
        if a in _NOT_A_NAME or b in _NOT_A_NAME or a.lower() == b.lower():
            continue
        relationship = f"{told_by}'s {rel}" if told_by else rel
        known = registry.find_by_name(a) or registry.find_by_name(b)
        if len(known) > 1:
            continue
        source = f"told by {told_by or 'someone'}" + (f" in {where}" if where else "")
        if known:
            person = _alias(registry, _alias(registry, known[0], a, source), b, source)
            if not person.get("relationship"):
                with _lock:
                    person["relationship"] = relationship
                    registry._write(person)
        else:
            person = registry.create(a, [], relationship=relationship, source=source)
            person = _alias(registry, person, b, source)
        registry.add_fact(person["id"], f"{a} is {relationship}, named {b}", told_by or "someone", where)
        logger.info("People: %s introduced %s as %s", told_by or "someone", a, b)
        out.append(person)
    return out


def channel_speaker_line(session_id: str, author_id: str, registry: Optional["PeopleRegistry"] = None) -> str:
    """Who is speaking in a channel, for this message."""
    if not is_channel(session_id):
        return ""
    try:
        registry = registry or PeopleRegistry()
        person = next((p for p in registry.everyone() for a in p.get("accounts", [])
                       if a.get("kind") == "discord" and a.get("id") == str(author_id)), None)
    except OSError:
        return ""
    if not person:
        return "You are in a group Discord channel; you don't know who wrote this message."
    # The DM form ("You are speaking with Azrael"): told "This message is from
    # Testbot" she called a made-up introspect(whois) to find out (2026-11-12).
    line = f"You are speaking with {_display(person)}"
    if person.get("relationship"):
        line += f", {person['relationship']}"
    line += (", in a group Discord channel where others speak too; earlier lines start with who "
             "said them. Speak to them as \"you\". When others here say \"she\" or \"GAIA\" "
             "without naming anyone else, they mean you; you speak of yourself as \"I\".")
    facts = [f["text"] for f in person.get("facts", []) if f.get("status") != "wrong"][:6]
    if facts:
        line += " What you've been told about them: " + "; ".join(facts) + "."
    from gaia_common.utils.bonds import bond_line
    stand = bond_line(person)
    if stand:
        line += " " + stand
    return line + " " + pronoun_words(person) + "."


def _display(person: Dict) -> str:
    """"Sam Reed (Skyfox on Discord)": what she calls them, with their
    last name and suffix, and their handle when it differs."""
    main = _main_name(person)
    parts = person.get("name") or {}
    last = parts.get("last") or person.get("last_name") or ""
    full = f"{main} {last}" if last and " " not in main else main
    if parts.get("suffix") and " " not in main:
        full = f"{full} {parts['suffix']}"
    handle = _screen_name(person)
    return f"{full} ({handle} on Discord)" if handle and handle != main else full


def _main_name(person: Dict) -> str:
    """What she calls them: their preferred name, else their first name, else
    their handle; for someone with no name parts yet, the name they were
    introduced by (told), else the first name on record."""
    parts = person.get("name") or {}
    for part in ("preferred", "first", "handle"):
        if parts.get(part):
            return parts[part]
    sources = person.get("name_sources") or {}
    told = [n for n in person.get("names", []) if sources.get(n, "").startswith("told")
            and n != _screen_name(person)]
    return (told or person.get("names") or ["someone"])[-1] if told else (person.get("names") or ["someone"])[0]


def _screen_name(person: Dict) -> str:
    handle = (person.get("name") or {}).get("handle")
    if handle:
        return handle
    sources = person.get("name_sources") or {}
    shown = [n for n in person.get("names", []) if "display name" in sources.get(n, "")]
    if shown:
        return shown[-1]
    return person["names"][0] if person.get("source", "").startswith("spoke in") and person.get("names") else ""


def called(person: Optional[Dict]) -> str:
    """The name she calls someone by ("" for no one)."""
    return _main_name(person) if person and (person.get("names") or person.get("name")) else ""


def full_name(person: Dict, with_title: bool = False) -> str:
    """Title (if asked), first, middle, last, suffix: as much as is known."""
    parts = person.get("name") or {}
    first = parts.get("first") or _main_name(person)
    words = [parts.get("title") if with_title else "", first, parts.get("middle"),
             parts.get("last") or person.get("last_name"), parts.get("suffix")]
    return " ".join(w for w in words if w)


def answers_to(person: Dict) -> List[str]:
    """Every name someone answers to: the names on record, their name parts,
    and first + last."""
    parts = person.get("name") or {}
    out = list(person.get("names", []))
    out += [parts[k] for k in ("preferred", "first", "handle") if parts.get(k)]
    last = parts.get("last") or person.get("last_name")
    out += [f"{parts[k]} {last}" for k in ("preferred", "first") if parts.get(k) and last]
    return out


# ── 751u: "who else have you been talking with?" ──

_WHO_ELSE_RE = re.compile(
    r"\bwho\s+else\b[^?.!]*\b(?:talk|talking|talked|spoke|spoken|speaking|chat|chatting|chatted|met)\b"
    r"|\bwho\s+(?:have|are)\s+you\s+(?:been\s+)?(?:talking|speaking|chatting)\b"
    r"|\bwho\s+(?:do|did)\s+you\s+(?:talk|speak|chat)\s+(?:to|with)\b"
    r"|\b(?:anyone|anybody)\s+else\b[^?.!]*\b(?:talk|talking|talked|spoke|spoken|speaking|chat|chatting)\b",
    re.I)
_NOT_TOPIC_WORDS = frozenset("""
hello hey hi gaia thanks thank good morning afternoon evening night doing today yes okay
just like want need going does doesn don't i'm it's that's what's you're can't really well also
think thought know said tell told remember make made look thing things something anything
some much many very maybe sure right back still even here there time
http https question questions answer explain
""".split())


def is_who_else(text: str) -> bool:
    return bool(_WHO_ELSE_RE.search(text or ""))


def _topics(said: List[str], skip: set, n: int = 4) -> List[str]:
    from collections import Counter
    from gaia_common.utils.lookup_memory import content_terms
    counts = Counter(w for s in said for w in content_terms(s)
                     if len(w) > 3 and w not in _NOT_TOPIC_WORDS and w not in skip)
    return [w for w, _ in counts.most_common(n)]


def who_else_line(text: str, session_id: str = "", teller: Optional[Dict] = None,
                  registry: Optional["PeopleRegistry"] = None, memory=None, limit: int = 5) -> str:
    """Azrael decided (2026-12-04): to him, who else she has talked with and
    roughly what about, from the conversation record, not their words; to
    anyone else, only that she talks with others."""
    if teller is None or not is_who_else(text):
        return ""
    if not teller.get("operator"):
        return ("Who else you talk with is private to them. Say you talk with other people too, "
                "and that who they are and what you talk about is theirs to share, not yours. "
                "Name no one, not even to give an example.")
    try:
        from gaia_common.utils.conversation_memory import ConversationMemory, local_day, recorded
        memory = memory or ConversationMemory()
        registry = registry or PeopleRegistry()
        op_dm = f"discord_dm_{os.environ.get('GAIA_OPERATOR_DISCORD_ID', '').strip()}"
        groups: Dict[str, Dict] = {}
        everyone_named = {w for p in registry.everyone() for n in p.get("names", []) for w in n.casefold().split()}
        for path in sorted(memory.root.glob("*.jsonl")):
            sid = path.stem
            if sid == session_id or sid == op_dm or not recorded(sid):
                continue
            person = registry.for_session(sid)
            names = [n.casefold() for n in (person or {}).get("names", [])]
            if person and CREATOR.casefold() in names:
                continue
            if sid.startswith("web_") and not person:
                continue   # the dashboard is Azrael's, unless the registry says whose
            recs = list(memory._read(path))
            if not recs:
                continue
            if person:
                label = _main_name(person).split()[0]
            elif sid.startswith("discord_channel_"):
                label = "people in a Discord server channel"
            else:
                label = "someone on Discord you haven't been introduced to"
            g = groups.setdefault(label, {"last": "", "said": [], "skip": set()})
            g["last"] = max([g["last"]] + [str(r.get("ts") or "") for r in recs])
            g["said"] += [str(r.get("user") or "") for r in recs]
            g["skip"] |= {w for n in names for w in n.split()}
        if not groups:
            return ("Who else you've talked with: your conversation record has no one besides "
                    f"{CREATOR}.")
        parts = []
        for label, g in sorted(groups.items(), key=lambda kv: kv[1]["last"], reverse=True)[:limit]:
            topics = _topics(g["said"], g["skip"] | everyone_named)
            part = f"{label} (last on {local_day(g['last'])}"
            parts.append(part + (f"; about {', '.join(topics)})" if topics else ")"))
        return (f"Who else you've talked with, from your conversation record ({CREATOR} may know this; "
                "give who and roughly what about, not their words): " + "; ".join(parts) + ".")
    except Exception:
        logger.debug("who_else_line failed", exc_info=True)
        return ""


_ASKS_WHO_RE = re.compile(
    r"^\s*(?:hey\s+|so\s+)?(?:who(?:'s|’s|\s+is|\s+was)|tell\s+me\s+about|what\s+do\s+you\s+know\s+about|"
    r"do\s+you\s+(?:know|remember))\s+(.+?)\s*[?.!]*\s*$", re.I)


def asks_about_known_person(text: str, registry: Optional["PeopleRegistry"] = None) -> bool:
    """"Who's Andy?" when Andy is someone she knows by exactly that name: the
    people wing answers it (751u). A palace lookup brought the web's Andys
    (a film character, a mayor) ahead of him."""
    m = _ASKS_WHO_RE.match(text or "")
    if not m:
        return False
    asked = m.group(1).casefold().strip()
    if asked in {"me", "you", "i", "him", "her", "them", "it", "that", "this", "us"}:
        return False
    try:
        return any(asked == n.casefold() for p in (registry or PeopleRegistry()).everyone()
                   for n in p.get("names", []) if n)
    except Exception:
        return False


def people_answer(text: str, registry: Optional["PeopleRegistry"] = None) -> bool:
    """The people wing's lines answer this, not a lookup (751u)."""
    return is_who_else(text) or asks_about_known_person(text, registry)


def about_person_text(person: Dict, memory=None) -> str:
    """zal8: what her record holds about the person asking, for "what do you
    know about me?". Theirs, so all of it: names, how she knows them, what
    they told her, and what their own conversations were about."""
    name = _main_name(person)
    others = [n for n in person.get("names", []) if n != name]
    parts = [f"{name}" + (f" (also {', '.join(others)})" if others else "")
             + (f": {person['relationship'].rstrip('.')}" if person.get("relationship") else "") + "."]
    facts = [f["text"].rstrip(".") for f in person.get("facts", []) if f.get("status") != "wrong"][:8]
    if facts:
        parts.append("What they've told you: " + "; ".join(facts) + ".")
    if CREATOR.casefold() not in (n.casefold() for n in person.get("names", [])):
        try:
            from gaia_common.utils.conversation_memory import ConversationMemory, local_day
            memory = memory or ConversationMemory()
            sids = {a.get("id") for a in person.get("accounts", []) if a.get("kind") == "session"}
            sids |= {f"discord_dm_{a.get('id')}" for a in person.get("accounts", []) if a.get("kind") == "discord"}
            recs = [r for s in sids if s for r in memory._read(memory._path(s))]
            if recs:
                everyone_named = {w for n in person.get("names", []) for w in n.casefold().split()}
                topics = _topics([str(r.get("user") or "") for r in recs], everyone_named, n=6)
                last = max(str(r.get("ts") or "") for r in recs)
                parts.append(f"You've talked {len(recs)} time(s), last on {local_day(last)}"
                             + (f", about {', '.join(topics)}" if topics else "") + ".")
        except Exception:
            logger.debug("about_person_text: conversations unread", exc_info=True)
    return " ".join(parts)



# ── m6cu: "you can tell people that ..." ──

_SHARE_RE = re.compile(
    r"\b(?:you\s+can|you\s+may|feel\s+free\s+to|it'?s\s+(?:fine|ok(?:ay)?|cool|alright)\s+(?:for\s+you\s+)?to|"
    r"go\s+ahead\s+and)\s+(?:tell|share|mention)\b(?P<rest>[^.!?\n]*)", re.I)
_SHARE_TARGET_RE = re.compile(
    r"^\s*(?:(?P<ref>that|this|it)\b)?\s*(?:(?:with|to)\s+)?(?P<target>people|anyone|anybody|others|everyone|folks|"
    r"other\s+people|whoever)?\b\s*(?:(?:that|:)\s*)?(?P<what>.*)$", re.I)
_UNSHARE_RE = re.compile(
    r"\b(?:keep\s+(?:that|this|it)\s+(?:between\s+us|private|to\s+yourself)|"
    r"don'?t\s+(?:tell|share|mention)\s+(?:that|this|it|anyone|anybody|people|others)|"
    r"that'?s\s+(?:private|between\s+us))\b(?P<rest>[^.!?\n]*)", re.I)
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|my|me|myself)\b", re.I)
RECENT_FACT_SECONDS = 1800


def _about_them(sentence: str, name: str) -> str:
    """'I play the cello' -> 'Robin plays the cello' is beyond a regex; 'Robin:
    I play the cello' isn't wrong. Only the plainest forms are turned."""
    out = re.sub(r"\bI(?:'m| am)\b", f"{name} is", sentence)
    out = re.sub(r"\bI've\b", f"{name} has", out)
    out = re.sub(r"\bmy\b", f"{name}'s", out, flags=re.I)
    if re.search(r"\b(?:I|me|myself)\b", out):
        return f"{name}: {sentence.strip()}"
    return out.strip()


def _sentences(text: str) -> List[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text or "") if x.strip()]


def _same_fact(a: str, b: str) -> bool:
    from gaia_common.utils.lookup_memory import content_terms
    ta, tb = content_terms(a), content_terms(b)
    return bool(ta and tb) and len(ta & tb) / min(len(ta), len(tb)) >= 0.6


def note_sharing(person: Optional[Dict], text: str, registry: Optional["PeopleRegistry"] = None,
                 where: str = "", previous: str = "") -> str:
    """m6cu: a person says what of theirs may be shared ("you can tell people
    I play the cello", "feel free to share that") or may not ("keep that
    between us"). Only about themselves: `person` is who the transport says
    is speaking. Returns "shared", "unshared" or ""."""
    if not person or not (text or "").strip():
        return ""
    registry = registry or PeopleRegistry()
    name = (_main_name(person) or "they").split()[0]
    facts = [f for f in person.get("facts", []) if f.get("status") != "wrong"]

    def recent() -> List[Dict]:
        now = datetime.now(timezone.utc)
        out = []
        for f in facts:
            try:
                if (now - datetime.fromisoformat(f.get("when", ""))).total_seconds() <= RECENT_FACT_SECONDS:
                    out.append(f)
            except ValueError:
                continue
        return out

    def latest() -> List[Dict]:
        """"that": the last thing they said may be shared, not everything."""
        rec = [f for f in recent() if f.get("share")]
        if not rec:
            return []
        last = max(f.get("share_at") or f.get("when", "") for f in rec)
        return [f for f in rec if (f.get("share_at") or f.get("when", "")) == last]

    m = _UNSHARE_RE.search(text)
    if m:
        what = re.sub(r"^\s*(?:that|:)\s*", "", m.group("rest") or "").strip()
        hit = [f for f in facts if what and _same_fact(f["text"], _about_them(what, name))] or latest()
        return "unshared" if registry.set_share(person["id"], [f["id"] for f in hit], False) else ""

    m = _SHARE_RE.search(text)
    if not m:
        return ""
    t = _SHARE_TARGET_RE.match(m.group("rest") or "")
    what = (t.group("what") if t else "").strip(" ,")
    if not t or not (t.group("target") or t.group("ref")):
        return ""                              # "you can tell me about X": not about sharing
    if what.lower().startswith(("me ", "me,", "us ")) or what.lower() in ("me", "us"):
        return ""
    if what and len(what.split()) >= 2:
        stated = [what]
    else:                                      # "you can share that with anyone"
        before = text[:m.start()]
        stated = [x for x in _sentences(before) if _FIRST_PERSON_RE.search(x)]
        if not stated and previous:
            stated = [x for x in _sentences(previous) if _FIRST_PERSON_RE.search(x)]
        if not stated:
            ids = [f["id"] for f in recent()]
            return "shared" if ids and registry.set_share(person["id"], ids, True) else ""
    changed = False
    for said in stated:
        fact_text = _about_them(said.rstrip(".!? "), name)
        same = [f for f in facts if _same_fact(f["text"], fact_text)]
        if same:
            changed |= bool(registry.set_share(person["id"], [f["id"] for f in same], True))
        else:
            changed |= bool(registry.add_fact(person["id"], fact_text, told_by=name, where=where, share=True))
    if changed:
        logger.info("People: %s said what may be shared (%d statement(s))", person.get("id"), len(stated))
    return "shared" if changed else ""
