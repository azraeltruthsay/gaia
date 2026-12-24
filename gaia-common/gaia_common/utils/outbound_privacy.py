"""One check for everything she sends outside the box (2o3b).

ndnw (2026-12-16) kept questions that name a campaign entry off the web
search. Azrael, 2026-12-17: do the same for every outbound query and fetch,
and for real people's names from her registry, private details and secrets.

Where it runs: gaia-mcp's execute_limb, before any tool that leaves the box
(web search, web fetch, the browser, Discord posts, NotebookLM). Every caller,
in any service, reaches those tools there, so one call covers them all.
gaia-core's Groq fallback uses ``redact_for_cloud`` on what it sends; her
replies pass ``redact_secrets`` in gaia-core's voice gate.

What it looks for:
- secrets: key and token shapes, and the values of this process's own
  KEY/TOKEN/SECRET/PASSWORD environment variables and of the secret files in
  /run/secrets (kept as hashes only), also percent-, base64-, base32- or
  hex-encoded, reversed, or split by spaces or slashes;
- people: every name someone in her people registry answers to, also as a
  slug, in CamelCase or reversed;
- campaign: entry names of the private campaign (hashes from Kanka, as
  campaign_scope does);
- paths: local file paths (the host's /gaia, /home, /mnt, and the containers'
  /knowledge, /shared, /models, /logs).

Names are matched by hash. Nothing here logs or returns the text it matched:
only the kind ("person", "secret", ...).

What happens on a hit depends on the egress (``EGRESS``):
- query (web_search): a secret blocks; a name, entry or path is left out,
  and if what's left is no longer a search, it doesn't search and says so;
- url (web_fetch, browser): any hit blocks (a URL can't lose a part safely);
- content (Discord, NotebookLM): those are his own spaces, so names stay;
  secrets and host paths are replaced with "[redacted]".

OUTBOUND_PRIVACY=0 turns it off. Each block and redaction is counted in
``OUTBOUND_PRIVACY_STATS`` (default /shared/privacy/outbound.json) for the
doctor.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple
import base64
import binascii
from urllib.parse import quote, unquote, unquote_plus, urlsplit, parse_qsl

logger = logging.getLogger("GAIA.OutboundPrivacy")

KINDS = ("secret", "person", "campaign", "path")


def enabled() -> bool:
    return os.environ.get("OUTBOUND_PRIVACY", "1").strip().lower() not in ("0", "false", "off", "no")


# ── Secrets ──────────────────────────────────────────────────────────────

_SECRET_RES = [re.compile(p) for p in (
    r"\bsk-(?:ant-)?[A-Za-z0-9_\-]{20,}",            # OpenAI / Anthropic style
    r"\bgsk_[A-Za-z0-9]{20,}",                         # Groq
    r"\bgh[pousr]_[A-Za-z0-9]{30,}",                   # GitHub
    r"\bgithub_pat_[A-Za-z0-9_]{30,}",
    r"\bhf_[A-Za-z0-9]{30,}",                          # Hugging Face
    r"\bAKIA[0-9A-Z]{16}\b",                           # AWS access key
    r"\bAIza[0-9A-Za-z_\-]{35}",                       # Google API key
    r"\bxox[abposr]-[A-Za-z0-9\-]{10,}",               # Slack
    r"\b[MNO][A-Za-z\d]{23,27}\.[\w\-]{6}\.[\w\-]{27,}",  # Discord bot token
    r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",  # JWT
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)\b(?:api[_\-]?key|access[_\-]?token|auth[_\-]?token|secret|password|passwd|bearer)"
    r"\b\s*[:=]?\s*[\"']?(?=[A-Za-z0-9_\-./+]*\d)[A-Za-z0-9_\-./+]{16,}",
)]
_SECRET_ENV_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)
_MIN_ENV_SECRET = 16


def _looks_random(v: str) -> bool:
    """A key's value, not a setting that happens to have KEY in its name."""
    return (len(v) >= _MIN_ENV_SECRET and not re.search(r"[\s/]", v)
            and bool(re.search(r"\d", v)) and bool(re.search(r"[A-Za-z]", v)))


def _env_secrets() -> List[str]:
    return [v for k, v in os.environ.items() if _SECRET_ENV_RE.search(k) and v and _looks_random(v)]


# Secrets held in files (Docker secrets) are matched as well as the env
# values. Only hashes of each value and its encoded forms are kept.
SECRETS_TTL_S = 300
_MIN_FILE_SECRET = 12
_PREFIX = 8
_FILE_TOKEN_RE = re.compile(r"[A-Za-z0-9+/=_\-.~]{16,}")
_known: Dict = {"at": 0.0, "by_len": {}, "prefixes": frozenset(), "env": ""}


def _secrets_dir() -> Path:
    return Path(os.environ.get("OUTBOUND_PRIVACY_SECRETS_DIR", "/run/secrets"))


def _file_secrets() -> List[str]:
    out: List[str] = []
    try:
        files = [f for f in _secrets_dir().iterdir() if f.is_file()]
    except OSError:
        return out
    for f in files:
        try:
            if f.stat().st_size > 65536:
                continue
            raw = f.read_text(errors="ignore").strip()
        except OSError:
            continue
        if not raw:
            continue
        if len(raw) >= _MIN_FILE_SECRET and not re.search(r"\s", raw):
            out.append(raw)
            continue
        out += [t for t in _FILE_TOKEN_RE.findall(raw) if _looks_random(t)]
    return out


def _forms(v: str) -> List[str]:
    """A secret and the encodings it could travel in."""
    b = v.encode()
    forms = {v, v[::-1], quote(v, safe=""), b.hex(), b.hex().upper()}
    for enc in (base64.b64encode(b), base64.urlsafe_b64encode(b), base64.b32encode(b)):
        e = enc.decode()
        forms |= {e, e.rstrip("=")}
    squeezed = re.sub(r"[^A-Za-z0-9]", "", v)
    forms.add(squeezed)
    return [f for f in forms if len(f) >= _MIN_FILE_SECRET]


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _known_secrets() -> Dict:
    """Hashes (by length) of every known secret value in all its forms."""
    env = sorted(set(_env_secrets()))
    env_sig = _hash("\0".join(env))
    with _lock:
        if time.time() - _known["at"] < SECRETS_TTL_S and _known["env"] == env_sig:
            return _known
    by_len: Dict[int, set] = {}
    prefixes = set()
    for v in set(env) | set(_file_secrets()):
        for f in _forms(v):
            by_len.setdefault(len(f), set()).add(_hash(f))
            prefixes.add(hash(f[:_PREFIX]))
    with _lock:
        _known.update(at=time.time(), by_len={k: frozenset(x) for k, x in by_len.items()},
                      prefixes=frozenset(prefixes), env=env_sig)
        return _known


def _known_spans(text: str) -> List[Tuple[int, int]]:
    k = _known_secrets()
    if not k["by_len"]:
        return []
    spans = []
    lengths = sorted(k["by_len"])
    prefixes = k["prefixes"]
    for i in range(0, max(0, len(text) - _MIN_FILE_SECRET + 1)):
        if hash(text[i:i + _PREFIX]) not in prefixes:
            continue
        for n in lengths:
            if i + n <= len(text) and _hash(text[i:i + n]) in k["by_len"][n]:
                spans.append((i, i + n))
    return spans


def _shape_spans(text: str) -> List[Tuple[int, int]]:
    return [m.span() for r in _SECRET_RES for m in r.finditer(text)]


def _direct_spans(text: str) -> List[Tuple[int, int]]:
    return _shape_spans(text) + _known_spans(text)


def unquote_stable(text: str, plus: bool = False, rounds: int = 5) -> str:
    """Percent-decode until nothing changes (a value encoded twice or more)."""
    fn = unquote_plus if plus else unquote
    for _ in range(rounds):
        nxt = fn(text)
        if nxt == text:
            break
        text = nxt
    return text


_TOKEN_RE = re.compile(r"[A-Za-z0-9+/=_\-%.~]{16,}")
_PIECE_SPLIT = re.compile(r"[=&?:]")


def _printable(b: bytes) -> Optional[str]:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if s and all(c.isprintable() or c in "\n\t" for c in s) else None


def _decodings(token: str) -> List[str]:
    """What a token could be hiding: percent, base64, base32 and hex
    decodings, the token reversed and without split marks."""
    out = []
    un = unquote_stable(token, plus=True)
    if un != token:
        out.append(un)
    out.append(token[::-1])
    joined = re.sub(r"[/\\|,;]", "", token)
    if joined != token:
        out.append(joined)
    pieces = {token, un} | {p for p in _PIECE_SPLIT.split(un) if len(p) >= 16}
    for p in pieces:
        if len(p) < 16:
            continue
        cands = []
        pad = "=" * (-len(p) % 4)
        for fn in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                cands.append(fn(p + pad))
            except (binascii.Error, ValueError):
                pass
        try:
            cands.append(base64.b32decode(p.upper() + "=" * (-len(p) % 8)))
        except (binascii.Error, ValueError):
            pass
        if len(p) % 2 == 0 and re.fullmatch(r"[0-9a-fA-F]+", p):
            cands.append(bytes.fromhex(p))
        for c in cands:
            d = _printable(c)
            if d and len(d) >= 8:
                out.append(d)
    return out


def _squeezed_known_spans(text: str) -> List[Tuple[int, int]]:
    """Known secrets split by spaces or punctuation ("abcd efgh")."""
    idx = [i for i, c in enumerate(text) if c.isalnum()]
    if len(idx) == len(text):
        return []
    squeezed = "".join(text[i] for i in idx)
    return [(idx[a], idx[b - 1] + 1) for a, b in _known_spans(squeezed)]


def _secret_spans(text: str) -> List[Tuple[int, int]]:
    spans = _direct_spans(text)
    # reversed text
    n = len(text)
    spans += [(n - b, n - a) for a, b in _shape_spans(text[::-1])]
    spans += _squeezed_known_spans(text)
    # encoded tokens: the whole token is the hit
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0)
        if any(a <= m.start() and m.end() <= b for a, b in spans):
            continue
        if any(_direct_spans(d) for d in _decodings(tok)):
            spans.append(m.span())
    return _merge(spans)


# ── Local paths ──────────────────────────────────────────────────────────

_HOST_PATH = r"(?:/gaia/|/home/[A-Za-z0-9_.\-]+/|/mnt/[A-Za-z0-9_.\-]+/|/root/)"
_CONTAINER_PATH = r"(?:/knowledge/|/shared/|/models/|/logs/|/app/)"
_PATH_TAIL = r"[^\s\"'<>)\]]*"
_HOST_PATH_RE = re.compile(r"(?<![\w.:/%\-])" + _HOST_PATH + _PATH_TAIL)
_ANY_PATH_RE = re.compile(r"(?<![\w.:/%\-])(?:" + _HOST_PATH + "|" + _CONTAINER_PATH + ")" + _PATH_TAIL)


# ── Names, by hash ───────────────────────────────────────────────────────

def name_hash(name: str) -> str:
    """The same hash as campaign_scope and gaia-mcp's kanka_name_hashes."""
    return hashlib.sha256(" ".join((name or "").lower().split()).encode()).hexdigest()


_OWN_NAMES = frozenset(name_hash(n) for n in ("gaia",))
NAMES_TTL_S = 300
CAMPAIGN_TTL_S = 1800
_lock = threading.Lock()
_people: Dict = {"at": 0.0, "hashes": frozenset(), "max_words": 1, "words": frozenset(),
                 "singles": frozenset()}
_campaign: Dict = {"at": 0.0, "hashes": frozenset(), "max_words": 1, "loading": None}
_campaign_source: Optional[Callable[[], Dict]] = None


def _people_root() -> Optional[Path]:
    root = os.environ.get("OUTBOUND_PRIVACY_PEOPLE_DIR")
    return Path(root) if root else None


def _load_people() -> Dict:
    """Hashes of every name someone in the registry answers to (cached)."""
    with _lock:
        if time.time() - _people["at"] < NAMES_TTL_S:
            return _people
    hashes, words, parts, singles = set(), 1, set(), set()
    try:
        from gaia_common.utils.people import PeopleRegistry, answers_to
        for person in PeopleRegistry(_people_root()).everyone():
            for n in answers_to(person):
                n = " ".join(str(n or "").split())
                if len(n) < 3:
                    continue
                h = name_hash(n)
                if h in _OWN_NAMES:
                    continue
                hashes.add(h)
                words = max(words, len(n.split()))
                if len(n.split()) == 1:
                    singles.add(h)
                else:
                    parts |= {name_hash(w) for w in n.split() if len(w) >= 3}
    except Exception:
        logger.debug("outbound privacy: people registry unreadable", exc_info=True)
    with _lock:
        _people.update(at=time.time(), hashes=frozenset(hashes), max_words=min(words, 6),
                       words=frozenset(parts), singles=frozenset(singles))
        return _people


def register_campaign_source(fn: Callable[[], Dict]) -> None:
    """``fn()`` returns {"hashes": [...], "max_words": n} (kanka_name_hashes)."""
    global _campaign_source
    _campaign_source = fn


def _fill_campaign() -> None:
    try:
        res = _campaign_source() if _campaign_source else {}
        hashes = frozenset((res or {}).get("hashes") or ())
        with _lock:
            if hashes:
                _campaign.update(at=time.time(), hashes=hashes,
                                 max_words=int((res or {}).get("max_words") or 1))
            else:   # try again in a minute
                _campaign["at"] = time.time() - CAMPAIGN_TTL_S + 60
    except Exception:
        logger.debug("outbound privacy: campaign names unavailable", exc_info=True)
        with _lock:
            _campaign["at"] = time.time() - CAMPAIGN_TTL_S + 60


def _load_campaign(wait_s: float = 5.0) -> Dict:
    """Cached campaign hashes; refreshed in the background. Only the first
    fill is waited for (briefly): without it a campaign name would go out."""
    if _campaign_source is None:
        return _campaign
    with _lock:
        stale = time.time() - _campaign["at"] >= CAMPAIGN_TTL_S
        t = _campaign.get("loading")
        if stale and (t is None or not t.is_alive()):
            t = threading.Thread(target=_fill_campaign, name="outbound-campaign-names", daemon=True)
            _campaign["loading"] = t
            t.start()
        filled = bool(_campaign["hashes"])
    if stale and not filled and t is not None:
        t.join(timeout=wait_s)
    return _campaign


# Words split at hyphens, underscores, dots and camelCase ("quentin-marlowe",
# "Quentin_Marlowe", "QuentinMarlowe" are each two words).
_WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+(?:'[a-z]+)*")
_TIGHT_GAP = re.compile(r"[\-_.+']{1,2}")

# Single names that are also everyday words: not matched in lowercase.
_COMMON_WORDS = frozenset("""
will may june april august mark bill rose grace hope faith joy art sue pat ray dawn eve iris ruby
jack frank rich chase hunter cash sky river summer autumn winter amber crystal destiny honey penny
daisy lily violet holly ivy heather jasmine hazel olive pearl jade sage rowan forest brook brooke
stone hill wood moore young king queen price long short black white brown green gray grey bell
carter cook baker smith miller taylor walker hall wells mason page nick don gene van bob max sam
ben dean drew guy lane reed rod roger rob faye kit lee sol tom tony wade victor victoria angel
star storm rain glen dale miles major judge earl duke prince bishop knight piper archer porter
""".split())


def _tokens(text: str) -> List[Tuple[int, int, str]]:
    toks = []
    for m in _WORD_RE.finditer(text):
        w = re.sub(r"'s$", "", m.group(0))
        toks.append((m.start(), m.start() + len(w), w))
    return toks


def _name_spans(text: str, names: Dict, kind: str) -> List[Tuple[int, int]]:
    """Spans of names in ``names`` (hashes), longest first.

    Words may be joined by spaces, or tightly by - _ . + ' or a camelCase
    boundary ("quentin-marlowe", "QuentinMarlowe").
    people: a name of two or more words matches in any case and in either
    order; a single word only when capitalized and standing alone ("Nick",
    not the "Nick" in "Nick Drake", a different person). A hit takes the
    joined words of the same person's name with it (the surname too).
    campaign: as campaign_scope does, the first word capitalized."""
    if not names["hashes"]:
        return []
    toks = _tokens(text)
    if not toks:
        return []

    def joined(i: int) -> bool:   # token i and i+1 are part of one phrase
        if i + 1 >= len(toks):
            return False
        gap = text[toks[i][1]:toks[i + 1][0]]
        return gap == "" or gap.isspace() or bool(_TIGHT_GAP.fullmatch(gap))

    def matches(i: int, n: int) -> bool:
        words = [t[2] for t in toks[i:i + n]]
        cands = {" ".join(words), text[toks[i][0]:toks[i + n - 1][1]]}
        if kind == "person" and n > 1:
            cands.add(" ".join(reversed(words)))
        return any(name_hash(c) in names["hashes"] for c in cands)

    found, used = [], set()
    for n in range(min(names["max_words"], len(toks)), 0, -1):
        for i in range(len(toks) - n + 1):
            idx = set(range(i, i + n))
            if idx & used:
                continue
            if any(not joined(j) for j in range(i, i + n - 1)):
                continue
            first = toks[i][2]
            if kind == "campaign" and not first[:1].isupper():
                continue
            if kind == "person" and n == 1:
                if not first[:1].isupper():
                    continue
                if (i > 0 and joined(i - 1) and toks[i - 1][2][:1].isupper() and i - 1 != 0) or \
                        (joined(i) and toks[i + 1][2][:1].isupper()):
                    continue
            if matches(i, n):
                a, b = i, i + n - 1
                if kind == "person":   # take the rest of the name along
                    part_of = names.get("words") or frozenset()
                    while a > 0 and a - 1 not in used and joined(a - 1) and name_hash(toks[a - 1][2]) in part_of:
                        a -= 1
                    while b + 1 < len(toks) and b + 1 not in used and joined(b) and \
                            name_hash(toks[b + 1][2]) in part_of:
                        b += 1
                found.append((toks[a][0], toks[b][1]))
                used |= set(range(a, b + 1))
    return found


def _url_component_spans(text: str, names: Dict) -> List[Tuple[int, int]]:
    """A single registry name standing as a whole URL path segment or query
    value, in any case ("/people/quentin", "?who=quentin"), unless the name
    is also an everyday word."""
    singles = names.get("singles") or frozenset()
    if not singles:
        return []
    try:
        parts = urlsplit(text)
    except ValueError:
        return []
    comps = [c for c in parts.path.split("/") if c]
    comps += [v for _, v in parse_qsl(parts.query, keep_blank_values=False)]
    comps += [c for c in (parts.fragment or "").split("/") if c]
    spans = []
    for c in comps:
        w = c.strip().lower()
        if len(w) < 4 or not w.isalpha() or w in _COMMON_WORDS:
            continue
        if name_hash(w) in singles:
            start = text.lower().find(w)
            if start != -1:
                spans.append((start, start + len(w)))
    return spans


# ── Scanning ─────────────────────────────────────────────────────────────

@dataclass
class Hit:
    kind: str
    start: int
    end: int


def scan(text: str, kinds: Iterable[str] = KINDS, host_paths_only: bool = False,
         url: bool = False) -> List[Hit]:
    """Private material in ``text``: kinds and spans, never the text."""
    text = text or ""
    kinds = set(kinds)
    hits: List[Hit] = []
    if not text.strip():
        return hits
    if "secret" in kinds:
        hits += [Hit("secret", a, b) for a, b in _secret_spans(text)]
    if "path" in kinds:
        rx = _HOST_PATH_RE if host_paths_only else _ANY_PATH_RE
        hits += [Hit("path", *m.span()) for m in rx.finditer(text)]
    if "person" in kinds:
        people = _load_people()
        hits += [Hit("person", a, b) for a, b in _name_spans(text, people, "person")]
        if url:
            hits += [Hit("person", a, b) for a, b in _url_component_spans(text, people)]
    if "campaign" in kinds:
        hits += [Hit("campaign", a, b) for a, b in _name_spans(text, _load_campaign(), "campaign")]
    return hits


def redact(text: str, hits: List[Hit], mark: str = "") -> str:
    """``text`` with every hit replaced by ``mark`` (spaces tidied)."""
    if not hits:
        return text
    out, last = [], 0
    for a, b in _merge([(h.start, h.end) for h in hits]):
        out.append(text[last:a])
        out.append(mark)
        last = b
    out.append(text[last:])
    return re.sub(r"[ \t]{2,}", " ", "".join(out)).strip()


def _merge(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    merged: List[List[int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def redact_secrets(text: str) -> Tuple[str, int]:
    """(text with secrets replaced by "[redacted]", how many). For payloads
    that must still go (the Groq fallback): only secrets, nothing else."""
    if not enabled() or not text:
        return text, 0
    hits = scan(text, ("secret",))
    return (redact(text, hits, "[redacted]"), len(hits)) if hits else (text, 0)


_PLACEHOLDER = {"person": "person", "campaign": "campaign entry", "path": "local path", "secret": "redacted"}


def redact_for_cloud(text: str, labels: Optional[Dict[str, str]] = None) -> Tuple[str, Dict[str, int]]:
    """For text that must still go to a cloud model (the Groq fallback):
    secrets become "[redacted]"; registry names, campaign entry names and
    local paths become numbered placeholders ("[person 1]"), the same one
    for the same name across a call when ``labels`` is shared.
    Returns (text, counts by kind)."""
    if not enabled() or not text:
        return text, {}
    hits = scan(text, KINDS)
    if not hits:
        return text, {}
    labels = {} if labels is None else labels
    counts: Dict[str, int] = {}
    order = {k: i for i, k in enumerate(KINDS)}
    chosen: List[Hit] = []
    for h in sorted(hits, key=lambda h: h.start):
        if chosen and h.start < chosen[-1].end:   # overlapping: one placeholder
            last = chosen[-1]
            kind = h.kind if order[h.kind] < order[last.kind] else last.kind
            chosen[-1] = Hit(kind, last.start, max(last.end, h.end))
        else:
            chosen.append(h)
    out, last = [], 0
    for h in chosen:
        out.append(text[last:h.start])
        if h.kind == "secret":
            mark = "[redacted]"
        else:
            key = h.kind + ":" + name_hash(text[h.start:h.end])
            if key not in labels:
                n = sum(1 for k in labels if k.startswith(h.kind + ":")) + 1
                labels[key] = f"[{_PLACEHOLDER[h.kind]} {n}]"
            mark = labels[key]
        out.append(mark)
        counts[h.kind] = counts.get(h.kind, 0) + 1
        last = h.end
    out.append(text[last:])
    return "".join(out), counts


_STOP = frozenset("""a an the and or of to in on at for by with from about is are was were be been
what who whom whose which when where why how does did do can could would should will
tell me my your his her their our its this that these those any some please search look up find
""".split())


def _still_a_search(query: str) -> bool:
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", query)]
    return len([w for w in words if w not in _STOP and len(w) >= 3]) >= 2


# ── Egress points ────────────────────────────────────────────────────────

_BROWSER = ("browser_browse", "browser_snapshot", "browser_links", "browser_forms",
            "browser_click", "browser_type", "browser_screenshot")
EGRESS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "web_search": ("query", ("query", "domain_filter")),
    "web_fetch": ("url", ("url",)),
    **{m: ("url", ("url", "text", "selector")) for m in _BROWSER},
    "discord_post": ("content", ("message", "text", "content")),
    "send_discord_message": ("content", ("content",)),
    "notebooklm_chat": ("content", ("question",)),
    "notebooklm_create_note": ("content", ("title", "content")),
    "notebooklm_add_text_source": ("content", ("title", "content")),
    "notebooklm_generate_audio": ("content", ("instructions",)),
    # the campaign's own service: campaign names go; secrets and host paths don't
    "kanka_search": ("content", ("query",)),
    "kanka_create_entity": ("content", ("name", "entry")),
    "kanka_update_entity": ("content", ("append_entry",)),
}

_SAY = {
    "secret": "a key or password",
    "person": "the name of someone I know",
    "campaign": "a name from the private campaign",
    "path": "a local file path",
}


@dataclass
class Decision:
    params: Dict
    blocked: bool = False
    kinds: List[str] = field(default_factory=list)
    message: str = ""

    def refusal(self, method: str) -> Dict:
        return {"ok": False, "privacy_blocked": True, "kinds": self.kinds, "error": self.message,
                "method": method}


def _kinds_said(kinds: List[str]) -> str:
    said = [_SAY[k] for k in KINDS if k in kinds]
    return said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]


def check_call(method: str, params: Optional[Dict]) -> Decision:
    """The call's params as they may leave, or a block (Decision.blocked)."""
    params = dict(params or {})
    spec = EGRESS.get(method)
    if spec is None or not enabled():
        return Decision(params)
    profile, keys = spec
    kinds_found: List[str] = []
    try:
        for key in keys:
            val = params.get(key)
            if not isinstance(val, str) or not val.strip():
                continue
            if profile == "url":
                hits = scan(unquote_stable(val, plus=True), url=True)
                if hits:
                    kinds = sorted({h.kind for h in hits}, key=KINDS.index)
                    return _note(method, Decision(params, True, kinds,
                                 f"I didn't open that address: it carries {_kinds_said(kinds)}, "
                                 f"and that stays private."))
            elif profile == "query":
                val = unquote_stable(val)
                hits = scan(val)
                if not hits:
                    continue
                kinds = sorted({h.kind for h in hits}, key=KINDS.index)
                kinds_found += [k for k in kinds if k not in kinds_found]
                rest = redact(val, [h for h in hits])
                if "secret" in kinds or (key == "query" and not _still_a_search(rest)):
                    return _note(method, Decision(params, True, kinds_found,
                                 f"I didn't search the web: the search would have carried "
                                 f"{_kinds_said(kinds_found)}, and that stays private."))
                params[key] = rest
            else:   # content: his own spaces; secrets and host paths only
                hits = scan(val, ("secret", "path"), host_paths_only=True)
                if not hits:
                    continue
                kinds_found += [k for k in sorted({h.kind for h in hits}, key=KINDS.index)
                                if k not in kinds_found]
                params[key] = redact(val, hits, "[redacted]")
    except Exception:
        # A broken check must not open the gate for a URL or a search; content
        # (his own spaces) goes on.
        logger.warning("outbound privacy: check failed for %s", method, exc_info=True)
        if profile in ("url", "query"):
            return _note(method, Decision(params, True, ["error"],
                         "I didn't send that out: my privacy check couldn't run."))
        return Decision(params)
    if kinds_found:
        note = (f"Left out of the search: {_kinds_said(kinds_found)}." if profile == "query"
                else f"Removed before sending: {_kinds_said(kinds_found)}.")
        return _note(method, Decision(params, False, kinds_found, note))
    return Decision(params)


# ── Counting, for the doctor ─────────────────────────────────────────────

_stats_lock = threading.Lock()


def stats_path() -> Path:
    return Path(os.environ.get("OUTBOUND_PRIVACY_STATS", "/shared/privacy/outbound.json"))


def _note(method: str, d: Decision) -> Decision:
    action = "blocked" if d.blocked else "redacted"
    logger.info("Outbound privacy: %s %s (%s)", action, method, ", ".join(d.kinds))
    try:
        p = stats_path()
        with _stats_lock:
            try:
                s = json.loads(p.read_text())
            except (OSError, ValueError):
                s = {}
            s[action] = int(s.get(action, 0)) + 1
            for k in d.kinds:
                s.setdefault("by_kind", {})[k] = int(s.get("by_kind", {}).get(k, 0)) + 1
            s.setdefault("by_method", {}).setdefault(method, {})
            s["by_method"][method][action] = int(s["by_method"][method].get(action, 0)) + 1
            s["last_at"] = datetime.now(timezone.utc).isoformat()
            s["last"] = {"method": method, "action": action, "kinds": d.kinds}
            p.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(s, f, indent=1)
            os.replace(tmp, p)
    except Exception:
        logger.debug("outbound privacy: stats not written", exc_info=True)
    return d


def reset_caches() -> None:
    """For tests."""
    with _lock:
        _people.update(at=0.0, hashes=frozenset(), max_words=1, words=frozenset(), singles=frozenset())
        _campaign.update(at=0.0, hashes=frozenset(), max_words=1, loading=None)
        _known.update(at=0.0, by_len={}, prefixes=frozenset(), env="")
