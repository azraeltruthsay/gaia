"""The other mind checks what the generating one said (b9ts).

One mind generates on the GPU; the other watches from the CPU. Asked to judge a
reply it sees, it barely can: on 12 replies with known mistakes the existing
prompt caught 0 on Core and 2 on Prime. So it doesn't judge. It answers the
question itself, blind to the reply, and the code looks for names and numbers in
the reply that neither that answer nor what is known can back: 9/12 caught on
either mind, with 2-3 false alarms on 12 good replies (2026-11-03).

It never interrupts. Her reply goes out whole; if it seems necessary, the other
mind then adds a follow-up in its own words (Azrael, 2026-11-03). It voices doubt
rather than correcting: it can be wrong too. Everything else is only logged.
"""
import json
import logging
import os
import re
import threading
import time
from collections import Counter
from typing import Callable, List, Optional

logger = logging.getLogger("GAIA.SecondMind")

LOG_PATH = os.environ.get("SECOND_MIND_LOG", "/shared/observer/second_mind.jsonl")
_MAX_LOG_BYTES = 5 * 1024 * 1024
_MAX_REPLY_CHARS = 4000
# A capital not opening a sentence, line or list item, or a number.
_CLAIM_RE = re.compile(r"(?<![.!?]\s)(?<!^)(?<!\n)(?<![-*:]\s)\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]+)*|\d[\d:.,]*\d|\d")
_PATH_RE = re.compile(r"(?<![\w.:/])/(?:[\w.-]+/)+[\w.-]*")
# A bare file or folder name is a claim too: "PROJECT_TRAJECTORY.md, THEME.md,
# and RESOURCES/" were invented, and only the path beside them was doubted
# (2026-11-24). Extensions of files, not of web addresses.
_FILE_RE = re.compile(r"(?<![\w./-])(?:[\w.-]+/)*[\w-]+\.(?:md|py|jsonl?|ya?ml|txt|toml|sh|cfg|ini|gguf|safetensors|"
                      r"js|ts|html|css|csv|log|lock)\b|(?<![\w./-])[A-Z][A-Z0-9_]{2,}/(?![\w/])")
_LABEL_RE = re.compile(r"^\s*(?:\[[^\]\n]{1,80}\]\s*|\*\[[^\n]*\]\*\s*)+")
_MARKUP_RE = re.compile(r"[*_`]+|^#{1,6}\s+", re.MULTILINE)
_FAKE_RESULT_RE = re.compile(r"</?tool_(?:result|response)>", re.IGNORECASE)
_busy = threading.Lock()


def _words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _plain(reply: str) -> str:
    """The reply without its label and markdown: "**Explanation**:" opens a
    line, it isn't a name (2026-11-05)."""
    return _MARKUP_RE.sub("", _LABEL_RE.sub("", reply or "", count=1))


# Ids aren't claims: "palace_id: 2026-11-12_8fddd0dba2", its "_" stripped as
# markup, read "…-128fddd…" and came back as "I can't back up what I just
# said about 128" (0kv2).
_ID_RE = re.compile(r"\S*_\S*\d\S*|\S*\d\S*_\S*|\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{8,}\b")
# An issue id read as a number: "gi-c27955" came back as "I can't back up what I
# just said about 27955" (y5x9, 2026-11-23). An identifier is one claim, whole:
# backed if the text holds it, else the id is what's doubted, not its digits.
# Hyphenated ids with a part that mixes letters and digits ("gi-c27955",
# "sv-1a2b3c4d", "Qwen3-8B"), hex hashes ("a1b2c3d"), and versions ("v2.1").
# Dates ("2026-11-12") and plain figures ("Gear 16", "400 ships") stay numbers.
_IDENT_RE = re.compile(
    r"(?<![\w.-])(?:"
    r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*-(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"
    r"|[A-Za-z0-9]*(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]+-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"
    r"|(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}"
    r"|v\d+(?:\.\d+)+"
    r")(?![\w-])(?!\.\w)")


# 24bs: what isn't a claim about the world (2026-11-25 range battery: 30 of 288
# replies got a doubt, 19 of them right answers). Her citation's address
# ("Highwayengineering", from …/wiki/Highway_engineering once "_" is stripped as
# markup) and its label ("Source" in "(Source: web_search)") are where she read
# it, not what she says.
_URL_RE = re.compile(r"https?://\S+|\bwww\.\S+")
_CITATION_RE = re.compile(r"\((?:sources?|via|from my [^:()\n]{0,40}):[^()\n]*(?:\([^()\n]*\)[^()\n]*)*\)"
                          r"|\b(?:Sources?|Note|According to|Citation)\b:?", re.IGNORECASE)
# Worked out from what the question gives: "Thursday" for "yesterday was two
# days before Friday", "100" for the bat and ball's $1.10 and $1.00.
_DAY_OR_MONTH_RE = re.compile(r"^(?:mon|tues|wednes|thurs|fri|satur|sun)day$|^(?:january|february|march|april|"
                              r"may|june|july|august|september|october|november|december)$", re.IGNORECASE)
_NUMBER_RE = re.compile(r"^[\d:.,]+$")


def _worked_out(claim: str, question: str) -> bool:
    """A number or day the reply derived from the question's own numbers or days."""
    q = question or ""
    if _NUMBER_RE.match(claim):
        return bool(re.search(r"\d", q))
    return bool(_DAY_OR_MONTH_RE.match(claim)) and any(_DAY_OR_MONTH_RE.match(w) for w in re.findall(r"[A-Za-z]+", q))


def unbacked(reply: str, known: str, question: str = "") -> List[str]:
    """Names and numbers in a reply that `known` doesn't hold. With the
    question, a number or day it lets her work out isn't one."""
    words = {w.rstrip("s") for w in _words(known)}
    lowered = (known or "").lower()
    reply = _CITATION_RE.sub(" ", _URL_RE.sub(" ", reply or ""))
    # A formula's symbols aren't names: "Wavelength = Speed / Frequency", "R_total"
    # (its numbers still count).
    symbols = {w for ln in reply.splitlines() if "=" in ln
               for w in re.findall(r"[A-Za-z]+", _MARKUP_RE.sub("", ln))}
    # Before the markup strip: it drops "_", which made "…-12_8fddd…" read "128".
    body = _ID_RE.sub(" ", reply or "")
    # y5x9: an identifier counts whole, then leaves the body so its digits
    # aren't read as a figure.
    idents = [i for i in dict.fromkeys(_IDENT_RE.findall(_PATH_RE.sub(" ", body)))
              if i.lower() not in lowered]
    body = _plain(_IDENT_RE.sub(" ", body))
    # A file path is a claim too ("what I read from /proc/driver/nvidia/gpu/0").
    out = [p for p in dict.fromkeys(x.rstrip("/.") for x in _PATH_RE.findall(reply or ""))
           if p not in (known or "")]
    for f in dict.fromkeys(x.rstrip("/") for x in _FILE_RE.findall(_PATH_RE.sub(" ", reply or ""))):
        if f not in (known or "") and f not in out:
            out.append(f)
    out += [i for i in idents if i not in out and not any(i in x for x in out)]
    for claim in _CLAIM_RE.findall(body):
        # Also as a substring: "9950" is backed by "9950X3D", "Gemma" by "Gemma4";
        # and run together, as a site's name is in its address: "History Hit"
        # by historyhit.com (2026-11-23).
        if (not {w.rstrip("s") for w in _words(claim)} <= words and claim.lower() not in lowered
                and re.sub(r"\W+", "", claim.lower()) not in lowered and claim not in out
                and not _worked_out(claim, question) and claim not in symbols):
            out.append(claim)
    return out


# om8n: a path or file name she didn't look up this turn may still be real:
# "/gaia/GAIA_Project/" and "gaia-core.yaml" were, and the other mind said "I
# don't actually have a /gaia/GAIA_Project directory" (2026-11-24). What exists
# where she lives isn't doubted. The trees she can see from here, names only.
_TREE_ROOTS = tuple(r for r in os.environ.get(
    "SECOND_MIND_TREES", "/gaia/GAIA_Project:/knowledge:/app").split(":") if r)
_TREE_SKIP = {".git", ".venv", "venv", "venv_notebooklm", "node_modules", "__pycache__", ".mypy_cache",
              ".pytest_cache", ".ruff_cache", "google-cloud-sdk", "instance", "session_vectors", "site-packages",
              "MagicMock", "seeds"}  # MagicMock: test leftovers (filed); seeds: thought-seed backlog
_TREE_MAX = 200_000
_TREE_TTL_S = 600
_tree = {"at": 0.0, "names": {}}
_tree_lock = threading.Lock()


def _tree_names() -> dict:
    """{file or folder name: [its paths]} for the trees she can see, cached."""
    with _tree_lock:
        if time.time() - _tree["at"] < _TREE_TTL_S:
            return _tree["names"]
        names: dict = {}
        count = 0
        for root in _TREE_ROOTS:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in _TREE_SKIP and not d.endswith(".bak")]
                for n in dirnames + filenames:
                    names.setdefault(n, []).append(f"{dirpath}/{n}")
                count += len(dirnames) + len(filenames)
                if count > _TREE_MAX:
                    break
        _tree.update(at=time.time(), names=names)
        return names


def exists_here(claim: str) -> bool:
    """A path or file name that is real where she lives: an absolute path that
    exists, or a name (with any folders before it) found in her trees."""
    c = (claim or "").strip().rstrip("/.")
    if not c or not (c.startswith("/") or _FILE_RE.fullmatch(c) or _FILE_RE.fullmatch(c + "/")):
        return False
    try:
        if c.startswith("/"):
            return os.path.exists(c)
        tail = "/" + c.lstrip("./")
        return any(p.endswith(tail) for p in _tree_names().get(c.rsplit("/", 1)[-1], ()))
    except Exception:
        logger.debug("Second mind: existence check failed for %s", c, exc_info=True)
        return False


def _loops(reply: str) -> bool:
    """The same sentence three times or more: Core on the CPU can fall into this."""
    seen = Counter(s.strip().lower() for s in re.split(r"[.!?]+\s+", reply or "") if len(s.split()) >= 3)
    return bool(seen) and max(seen.values()) >= 3


def _adds_a_section(reply: str, text: str) -> bool:
    """A heading the text doesn't have: she has carried on writing the document."""
    return any(h.strip().lower() not in (text or "").lower()
               for h in re.findall(r"^#{1,6}\s+(.+)$", reply or "", re.MULTILINE))


def keeps_to_text(reply: str, text: str, question: str, opinion: bool = False) -> bool:
    """Whether a reply about a document stays with it: no invented names, enough
    of its words from the text, and any article asked for under its real title.
    An opinion can range further."""
    if not (reply or "").strip() or _loops(reply) or _adds_a_section(reply, text) or unbacked(reply, f"{question}\n{text}"):
        return False
    from gaia_common.utils.doc_sections import asked_articles, sections
    from gaia_common.utils.lookup_memory import content_terms
    said = content_terms(reply)
    # An opinion is hers: it needn't echo the text, only not invent names. "I don't
    # disagree with it" has no words of the document in it, and it's still an answer.
    if not opinion and (not said or len(said & content_terms(text)) / len(said) < 0.5):
        return False
    for article in ([] if opinion else asked_articles(question)):  # a view needn't recite the title
        for heading, _body in sections(text):
            if re.search(rf"\barticle\s+{article}\b", heading, re.IGNORECASE):
                title = heading.split(":", 1)[-1]
                if not content_terms(title) <= content_terms(reply):
                    return False
    return True


def states_something(reply: str) -> bool:
    """Whether a reply holds any name, number, path or file name at all."""
    return bool(_CLAIM_RE.findall(_plain(reply)) or _PATH_RE.search(reply or "") or _FILE_RE.search(reply or ""))


_RESEARCH_RE = re.compile(r"\b(?:research\w*|stud(?:y|ies)|scholar\w*|published|peer[- ]reviewed|papers?|"
                          r"journals?|scientists?|academics?)\b", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")


def ai_pages_as_research(reply: str, known: str) -> List[str]:
    """AI-written answer pages among the sources that the reply calls research
    (w8c9: "Research published recently on sites like Ithy confirms...").
    The page's name being in her sources is why the doubt check passed it."""
    from urllib.parse import urlparse
    from gaia_common.utils.source_kinds import AI_ANSWER, site_kind
    hosts = {urlparse(u).netloc.lower().split(":")[0].removeprefix("www.")
             for u in _URL_RE.findall(known or "") if site_kind(u) == AI_ANSWER}
    found = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n", _plain(reply)):
        if not _RESEARCH_RE.search(sentence):
            continue
        for host in hosts:
            name = host.split(".")[-2] if "." in host else host
            # "you" (you.com) is a word; a short name counts only as the address.
            pattern = re.escape(host) if len(name) < 4 else rf"\b{re.escape(name)}\b"
            if re.search(pattern, sentence, re.IGNORECASE):
                found.add(host)
    return sorted(found)


# 24bs: asked for her own pick or for something made up, what she names is her
# choice: her favourite poem ("Road Not Taken") and the philosopher she'd ask
# ("Martin Heidegger") were doubted, and so was "West" in her limerick.
_HER_CHOICE_RE = re.compile(
    r"\byour\s+(?:own\s+)?(?:favou?rite|preferred|top|best-loved)\b|\bif you could\b"
    r"|\bwould you (?:choose|pick|ask|want|rather|like)\b|\bwhich (?:one )?would you\b"
    r"|\bwhat do you (?:think|feel|like|prefer|enjoy)\b|\bdo you (?:like|prefer|enjoy)\b"
    r"|\b(?:write|compose|make up|invent)\b[^.?!]{0,40}\b(?:poem|haiku|limerick|sonnet|verse|story|joke|song|lines?)\b"
    r"|\btell me a (?:joke|story)\b", re.IGNORECASE)


def asks_her_choice(question: str) -> bool:
    """The question asks for her own pick, opinion or something made up."""
    return bool(_HER_CHOICE_RE.search(question or ""))


def check(question: str, reply: str, known: str, generate: Callable[[str], str]) -> Optional[dict]:
    """What the other mind makes of a reply; None if nothing needs asking.
    A reply with no names or numbers beyond what is known costs no generation."""
    reply = (reply or "")[:_MAX_REPLY_CHARS]
    if _FAKE_RESULT_RE.search(reply):
        return {"verdict": "fake_tool_result", "unbacked": []}
    ai_pages = ai_pages_as_research(reply, known)
    if ai_pages:
        return {"verdict": "ai_page_as_research", "unbacked": [], "sites": ai_pages}
    if asks_her_choice(question):
        return None
    base = f"{question}\n{known}"
    claims = [c for c in unbacked(reply, base, question) if not exists_here(c)]
    if not claims:
        return None
    context = f"What is known: {known}\n" if known.strip() else ""
    own = generate(f"{context}Question: {question}\nAnswer briefly. If you cannot know, say so.")
    if not (own or "").strip():
        # x9sw: no answer of its own, so nothing to compare: it can't tell a
        # good reply from a bad one, and doubting everything says nothing.
        return {"verdict": "no_answer", "unbacked": claims}
    remaining = [c for c in unbacked(reply, f"{base}\n{own}", question) if not exists_here(c)]
    if not remaining:
        return None
    filled = {}
    # Its weights know history, not her rooms or files: asked about herself,
    # it fills what the sentence hints ("the ____ (secrets, keys…)" → "Vault",
    # a room she hasn't got), so there the doubt stands.
    for claim in ([] if _HERS_RE.search(question or "") else remaining[:_MAX_FILLS]):
        filled[claim] = fill_blank(claim, reply, known, generate, question)
    remaining = [c for c in remaining if not filled.get(c, {}).get("backed")]
    if not remaining:
        return None
    return {"verdict": "unbacked", "unbacked": remaining, "own_answer": own,
            "filled": {c: f["fill"] for c, f in filled.items() if f.get("fill")}}


# Its own answer is short and answers the question, not every detail: "1903"
# went unmentioned when asked about the Anunnaki, "Mesopotamian" when it listed
# Akkadian, Babylonian, Assyrian (2026-11-23 DM). So each doubt gets one blind
# question of its own: her sentence with the word blanked, which it fills.
_MAX_FILLS = 4
# About her things or her state: "your Operational Wing" however it's
# capitalised, "are you", "do you remember". Not "do you think" or "can you
# explain why the sky is blue": those it can fill.
_HERS_RE = re.compile(r"\b(?:your|yours|yourself)\b|\b(?:are|were) you\b"
                      r"|\byou(?:'ve| have| had| run| use| remember| recall| feel| keep| store)\b", re.IGNORECASE)
_FILL_PROMPT = ("{context}{asked}Fill in the blank with what is true. Reply with only the missing words, "
                "or \"unknown\" if you don't know.\n\n{sentence}")


def blanked(reply: str, claim: str) -> str:
    """Her sentence holding the claim, the claim replaced by a blank; '' if none."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", _plain(reply or "")):
        if claim in sentence:
            return sentence.replace(claim, "____").strip()
    return ""


def _same(claim: str, fill: str) -> bool:
    """The fill names the claim: its words, plurals aside. A number whole:
    "34" isn't in "1234567890", but "1903" is in "1903."."""
    f = (fill or "").lower()
    if re.fullmatch(r"[\d:.,]+", claim):
        return bool(re.search(rf"(?<![\d.,:]){re.escape(claim)}(?![\d]|[.,:]\d)", f))
    return {w.rstrip("s") for w in _words(claim)} <= {w.rstrip("s") for w in _words(f)}


def fill_blank(claim: str, reply: str, known: str, generate: Callable[[str], str], question: str = "") -> dict:
    """{'backed': its fill names the claim, 'fill': what it said}. A path, or a
    sentence that is nothing but the blank, stays doubted."""
    sentence = blanked(reply, claim)
    if claim.startswith("/") or _FILE_RE.fullmatch(claim) or _FILE_RE.fullmatch(claim + "/") or len(re.sub(r"_+", "", sentence).split()) < 3:
        return {"backed": False, "fill": ""}
    context = f"What is known: {known[:1500]}\n\n" if (known or "").strip() else ""
    asked = f"Asked: {question[:300]}\n\n" if (question or "").strip() else ""
    fill = (generate(_FILL_PROMPT.format(context=context, asked=asked, sentence=sentence)) or "").strip()
    return {"backed": bool(fill) and _same(claim, fill), "fill": fill[:120]}


_ABOUT_HER_RE = re.compile(r"\b(?:you|your|yours|yourself|gaia)\b", re.IGNORECASE)
# A name in the question means it's about that, whatever "you" it also has:
# "What is in your memory palace about The Raven?"
_NAMES_SOMETHING_RE = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}")
# A short answer with a few specifics can be doubted. A long one from her weights
# ("the history of Tashkent") flags everything, true or not.
_MAX_CLAIMS_FOR_DOUBT = 3
_MAX_SENTENCE_CHARS = 280


def about_her(question: str) -> bool:
    """A question about GAIA herself, not about something it names."""
    q = question or ""
    return bool(_ABOUT_HER_RE.search(q)) and not _NAMES_SOMETHING_RE.search(q.replace("GAIA", ""))


def is_necessary(question: str, result: Optional[dict], ran_tool: bool, had_source: bool) -> bool:
    """Whether what the check found is worth saying out loud."""
    if not result:
        return False
    if result["verdict"] == "fake_tool_result":
        return not ran_tool   # ran_tool: a call this turn that worked (av4l)
    if result["verdict"] == "ai_page_as_research":
        return True
    if result["verdict"] != "unbacked" or not result.get("unbacked"):
        return False
    if had_source or about_her(question):
        return True
    return "?" in (question or "") and len(result["unbacked"]) <= _MAX_CLAIMS_FOR_DOUBT


_DENIES_RE = re.compile(r"\b(?:do(?:n't|n’t| not)|does(?:n't|n’t| not)|did(?:n't|n’t| not))\s+(?:actually\s+|really\s+)?"
                        r"(?:have|exist|contain|hold)\b|\bno such\b|\bthere (?:is|are) no\b|\bnon-?existent\b"
                        r"|\b(?:isn't|isn’t|is not|aren't|aren’t|are not) (?:real|there)\b", re.IGNORECASE)


def _plain_followup(result: dict) -> str:
    if result["verdict"] == "fake_tool_result":
        # av4l: ran_tool counts only calls that worked, so a failed one ran
        # and still returned nothing like this
        return "That tool result wasn't real: no tool call returned it, so please don't rely on it."
    if result["verdict"] == "ai_page_as_research":
        sites = result["sites"]
        what = f"{sites[0]} is a site" if len(sites) == 1 else f"{' and '.join(sites)} are sites"
        return (f"One correction: {what} whose pages an AI writes, not published research, "
                "so that part is less solid than I made it sound.")
    return f"I can't back up what I just said about {', '.join(result['unbacked'][:3])}, so please check that."


def followup(reply: str, known: str, result: dict, generate: Callable[[str], str]) -> str:
    """The follow-up, in the other mind's words if they name the actual doubt."""
    plain = _plain_followup(result)
    if result["verdict"] != "unbacked":
        return plain
    doubts = ", ".join(result["unbacked"][:3])
    context = f"What is known: {known[:1500]}\n" if known.strip() else ""
    said = generate(
        f"{context}You are the part of GAIA that was listening. She just said: {reply[:600]}\n"
        f"Nothing looked up this turn backs up: {doubts}. That doesn't make it false.\n"
        "Write one short sentence to the person, in the first person, saying which part wasn't checked.")
    first = re.split(r"(?<=[.!?])\s|\n", (said or "").strip(), maxsplit=1)[0].strip()
    named = any(_words(d) & _words(first) for d in result["unbacked"][:3])
    if _DENIES_RE.search(first):
        # Unchecked isn't absent: "I don't actually have a /gaia/GAIA_Project
        # directory" was said of a real one (om8n).
        return plain
    return first if named and 0 < len(first) <= _MAX_SENTENCE_CHARS and first[0] not in '<{["*' else plain


_UNAVAILABLE_RE = re.compile(r"\b503\b|not loaded|standby|cannot reach|connection (?:refused|failed)"
                             r"|prime unavailable|training holds the gpu", re.IGNORECASE)


def observer_unavailable(error: BaseException) -> bool:
    """The error says the other mind wasn't there to ask (standby, not loaded,
    unreachable), not that the check itself went wrong."""
    return bool(_UNAVAILABLE_RE.search(str(error)))


def review(question: str, reply: str, known: str, generate: Callable[[str], str], observer: str,
           session_id: str = "", ran_tool: bool = False, had_source: bool = False) -> str:
    """Check a reply and write down what was found. Returns a follow-up if one
    seems necessary, else "". One at a time: a CPU mind skips rather than queues."""
    if os.environ.get("SECOND_MIND_ENABLED", "1").lower() not in ("1", "true", "yes", "on"):
        return ""
    if not _busy.acquire(blocking=False):
        _write({"ts": time.time(), "session_id": session_id, "observer": observer, "verdict": "skipped_busy"})
        return ""
    t0 = time.time()
    entry = {"ts": t0, "session_id": session_id, "observer": observer, "question": question[:300], "reply": reply[:600]}
    try:
        result = check(question, reply, known, generate)
        said = followup(reply, known, result, generate) if is_necessary(question, result, ran_tool, had_source) else ""
        _write({**entry, "seconds": round(time.time() - t0, 1), **(result or {"verdict": "ok"}), "followup": said})
        return said
    except Exception as e:
        # Never a doubt because the checker couldn't answer: the reply goes
        # unchecked and the log says why (jtwf).
        if observer_unavailable(e):
            logger.info("Second mind: skipped, %s is unavailable: %s", observer, str(e)[:160])
            _write({**entry, "verdict": "skipped_unavailable", "error": str(e)[:200]})
        else:
            logger.info("Second mind: check failed: %s", e)
            _write({**entry, "verdict": "error", "error": str(e)[:200]})
        return ""
    finally:
        _busy.release()


def _write(entry: dict) -> None:
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        if os.path.exists(LOG_PATH) and os.path.getsize(LOG_PATH) > _MAX_LOG_BYTES:
            os.replace(LOG_PATH, LOG_PATH + ".1")
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.debug("Second mind: could not log: %s", e)
