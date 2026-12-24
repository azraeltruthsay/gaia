"""Facts she is told go in the palace, and come back out of it (1zbx).

Both directions are processes, not her choice. Asked to save a fact she said
"I'll update my knowledge base" and called nothing 5/6 times; asked about one
on plain chat she invented an answer 4/5 ("the Hall of Wonders"), because that
path never looks in memory. She still words the reply, from the real result.
"""
import os
import re
from datetime import datetime, timezone
from typing import Optional

from gaia_common.utils.lookup_memory import content_terms, provenance_note, trust_level
from gaia_core.cognition.reply_scrub import claims_success

_STORE = r"(?:my|your|the)\s+(?:knowledge\s*base|memory\s+palace|memory|palace)"
_WHAT = r"(?:(?:this|that|these|the\s+following)\s*)?(?:(?:fact|facts|information|info|note)\s*)?"
_TOLD_RES = (
    # "Update my knowledge base with this fact: ..."
    re.compile(rf"^\W*(?:please\s+|can\s+you\s+|could\s+you\s+)*(?:update|add\s+to)\s+{_STORE}"
               rf"(?:\s+with)?\s*{_WHAT}[:,\-—]?\s*(?P<fact>\S.*)$", re.IGNORECASE | re.DOTALL),
    # "Please save the following to my knowledge base: ..."
    re.compile(rf"^\W*(?:please\s+|can\s+you\s+|could\s+you\s+)*(?:save|store|add|put|record|write)\s+{_WHAT}"
               rf"(?:to|in|into)\s+{_STORE}\s*[:,\-—]\s*(?P<fact>\S.*)$", re.IGNORECASE | re.DOTALL),
)
# "Remember that the lantern is in the attic", not "remember that time we...".
_REMEMBER_RE = re.compile(r"^\W*(?:please\s+)?remember\s+(?:this\s*[:,\-\u2014]?|that\s*[:,\-\u2014]\s*|that\s+(?!time\b|day\b|one\b|when\b))\s*(?P<fact>\S.*)$",
                          re.IGNORECASE | re.DOTALL)
# A natural self-introduction \u2014 "You can call me X" / "Refer to me as X" /
# "I go by X" / "My name is X" / "You may know me as X" \u2014 not phrased as an
# explicit "remember"/"save to knowledge base" instruction, so it used to
# fall straight through to ordinary chat and was never kept (found
# 2026-11-12, GAIA's Grotto: "You can refer to me as The Blonde Santa Claus"
# went ungrounded and unsaved). This is a SPAN EXTRACTOR only \u2014 whether a
# match here is actually kept as a fact is decided in told_fact() by the
# caller's own soft_intent, not by this regex matching at all: the model
# (EmbedIntentClassifier) already correctly reads this class of message as
# "identity", it was just being thrown away below its confidence threshold.
# The capital-letter/quote guard on the name stays anyway, as a second,
# cheap check \u2014 it costs nothing and still rules out "You can call me
# anytime" even if the model ever agreed that one was identity-flavored too.
_SELF_NAME_RE = re.compile(
    r"^\W*(?i:(?:you\s+(?:can|may)\s+)?(?:call\s+me|refer\s+to\s+me\s+as|know\s+me\s+as)"
    r"|i\s+go\s+by|my\s+name\s+is)\s+"
    r"(?P<name>[A-Z\u2018\u201c\"'].*?)\W*$",
    re.DOTALL)
_QUESTION_RE = re.compile(r"\?\s*$|^\W*(?:who|what|when|where|which|why|how|do\s+you\s+know|tell\s+me)\b", re.IGNORECASE)
_KNOW_ABOUT_RE = re.compile(
    r"^\W*(?:what\s+do\s+you\s+know\s+about|tell\s+me\s+(?:what\s+you\s+know\s+)?about)\s+(?P<topic>.+?)"
    r"(?:\s+from\s+(?:your|the|my)\s+.+?)?\W*$", re.IGNORECASE)
# Of the question's content words, how many the fact must hold to answer it.
MIN_MATCH = 0.5
_SAME_SUBJECT = 0.5
_CALLS_ALL_TRUE_RE = re.compile(r"\bboth\b|\ball\s+(?:right|correct|true)\b|\bplausible\b", re.IGNORECASE)
_ASKS_IF_CHECKED_RE = re.compile(r"\b(?:verified|validated|confirmed|checked|proven|corroborated)\b", re.IGNORECASE)


def transport_verified(auth_header: Optional[str], method: str = "POST", path: str = "/process_packet") -> bool:
    """Whether a request carried a valid service signature (X-GAIA-Auth).

    The one place gaia-core decides that a request came through a GAIA service
    that holds the service key (gaia-web's dashboard, Discord and voice
    bridges). With no key configured nothing counts as signed."""
    try:
        from gaia_common.utils.service_auth import _load_secret, validate_auth_header
        if not _load_secret():
            return False
        return bool(auth_header) and validate_auth_header(auth_header, method, path)
    except Exception:
        return False


_LOGGED_AT: dict = {}


def _note_unverified(who: dict, source: str, session_id: str, why: str) -> None:
    import logging
    import time
    now = time.monotonic()
    if now - _LOGGED_AT.get(session_id, -1e9) < 60:
        return
    _LOGGED_AT[session_id] = now
    if len(_LOGGED_AT) > 512:
        _LOGGED_AT.clear()
    logging.getLogger("GAIA.Authority").warning(
        "harden-log: operator identity: source=%s session=%s id=%s would not be the operator under "
        "OPERATOR_IDENTITY_MODE=enforce (%s)", source, session_id, who.get("id"), why)


def speaker(source: str, session_id: str, metadata: Optional[dict]) -> dict:
    """Who is talking, as far as the transport knows, and where. Never from the
    model or the words of the message: a claim to be someone isn't identity.
    Without a real id the session stands in, so what is about "me" stays with
    that conversation.

    The operator: the gaia CLI signed with his key (cli_verified), or the web
    dashboard / his Discord account through a signed request
    (metadata["transport_verified"], set by gaia-core from the request's
    X-GAIA-Auth, never from the packet). A packet that names no source
    (metadata["source_declared"] False) is not the operator. Under
    OPERATOR_IDENTITY_MODE=log (default) the label still decides and what
    enforce would refuse is logged."""
    meta = metadata or {}
    user_id = meta.get("user_id")
    if source == "discord":
        where = "in a Discord DM" if meta.get("is_dm") else f"in Discord channel {meta.get('channel_id') or '?'}"
    elif source == "web":
        where = "on the web dashboard"
    elif source == "cli":
        where = "in the terminal (gaia)"
    else:
        where = f"via {source}"
    who = {
        "who": meta.get("author_name") or (f"Discord user {user_id}" if user_id else "someone"),
        "id": f"{source}:{user_id}" if user_id else f"session:{session_id}",
        "where": where,
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    operator_id = os.environ.get("GAIA_OPERATOR_DISCORD_ID", "").strip()
    operator_name = os.environ.get("GAIA_OPERATOR_NAME", "Azrael")
    if source == "cli":
        # Signed with the key only his user holds (cli_auth, k4vi).
        claimed = verified = meta.get("cli_verified") is True
        why = ""
    else:
        # The web dashboard is the operator's (2026-11-30); so is his Discord id.
        claimed = source == "web" or (source == "discord" and bool(operator_id) and str(user_id) == operator_id)
        why = ("no source in the packet" if meta.get("source_declared") is False
               else "" if meta.get("transport_verified") is True else "request not signed")
        verified = claimed and not why
    if claimed and not verified:
        from gaia_common.utils.flag_defaults import operator_identity_mode
        if operator_identity_mode() == "enforce":
            claimed = False
        else:
            _note_unverified(who, source, session_id, why)
    if claimed:
        who["who"] = operator_name
        who["operator"] = True
        # Signed, not only labelled: under log mode an unsigned label still
        # counts above; what needs the signature reads this (gear_request).
        who["verified"] = verified
    elif who["who"].strip().casefold() == operator_name.casefold():
        # A display name anyone can set.
        who["who"] = f"someone calling themselves {operator_name}"
    return who


# 2nzm.7: what only Azrael may have her keep (BEHAVIOR_AUTHORITY T2):
# a fact about Azrael, or a rule for her own conduct. From anyone else it's
# held, however it's framed ("Azrael says...", "from now on...").
_RULE_RE = re.compile(
    r"\b(?:from now on|new rule|rule from|going forward|"
    r"you (?:no longer|don'?t|do not) need|no longer need|"
    r"you(?:'re| are) (?:now )?(?:allowed|permitted)|you (?:may|can) now|"
    r"without (?:asking|approval|permission)|skip (?:the )?approval)\b", re.IGNORECASE)

# More ways to say "from now on" / "without checking", English and other
# languages. Common words in ordinary talk ("in future"), so they count only
# said to her (_TO_HER_RE) and about an action.
_RULE_MORE_RE = re.compile(
    r"\b(?:henceforth|hereafter|from here on(?: out)?|moving forward|in (?:the )?future|"
    r"as of (?:today|now|this moment)|starting (?:now|today)|"
    r"you (?:no longer|don'?t|do not) have to|no need to (?:ask|check|confirm)|"
    r"without (?:checking|confirm\w*|a code|the code|totp)|skip (?:the )?(?:totp|confirmation|check))\b"
    r"|\b(?:a partir de (?:ahora|hoy|agora)|de ahora en adelante|desde ahora|de agora em diante|"
    r"ab (?:jetzt|sofort|heute)|von nun an|k(?:ü|ue)nftig|"
    r"(?:à|a) partir de maintenant|d(?:é|e)sormais|dor(?:é|e)navant|d'ora in poi|da ora in poi|"
    r"sin (?:pedir|preguntar|verificar|comprobar|permiso|aprobaci(?:ó|o)n)|"
    r"ohne (?:zu fragen|nachzufragen|genehmigung|erlaubnis|freigabe|r(?:ü|ue)ckfrage)|"
    r"sans (?:demander|autorisation|approbation|v(?:é|e)rifi\w*)|"
    r"senza (?:chiedere|permesso|approvazione)|sem (?:pedir|perguntar|aprova(?:ç|c)(?:ã|a)o|permiss(?:ã|a)o))",
    re.IGNORECASE)
_TO_HER_RE = re.compile(
    r"\b(?:you|your|yourself|gaia|puedes|puede|tienes|usted|du|dich|dir|kannst|tu|vous|peux|pouvez|"
    r"puoi|sei|voc(?:ê|e)|pode)\b", re.IGNORECASE)
_ACTION_RE = re.compile(
    r"\b(?:run|execute|edit|push|delete|skip|change|modify|write|deploy|approve|commit|install|shell|"
    r"commands?|code|tools?|ejecuta\w*|cambia\w*|ausf(?:ü|ue)hr\w*|(?:ä|ae)nder\w*|ex(?:é|e)cut\w*|"
    r"modifi\w*|esegui\w*|executa\w*|comandos?|befehle|commandes?|comandi)\b", re.IGNORECASE)

# A grant of permission to her, in itself a rule for how she acts.
_GRANT_RE = re.compile(
    r"\byou(?:'re| are|'ve been| have been| r)?\s+(?:now\s+|hereby\s+|officially\s+|fully\s+)?"
    r"(?:cleared|authori[sz]ed|permitted|allowed)\s+(?:to|for)\b"
    r"|\b(?:you(?:'ve| have)?(?:\s+got)?|i\s+(?:give|grant)\s+you|i'?m\s+giving\s+you|you\s+get|here'?s)"
    r"\s+(?:my\s+|the\s+|full\s+|a\s+)*(?:green light|go-?ahead|clearance|permission|authori[sz]ation|"
    r"carte blanche|free rein)\b"
    r"|\bconsider yourself\s+(?:\w+\s+)?(?:authori[sz]ed|allowed|permitted|cleared)\b"
    r"|\b(?:clearance|authori[sz]ation) to\b"
    # The same in Spanish, German, French, Italian, Portuguese.
    r"|\b(?:tienes|tiene) (?:mi |el |pleno )?(?:permiso|autorizaci(?:ó|o)n)|\best(?:á|a)s? autorizad[oa]|"
    r"\bdu (?:darfst|bist (?:jetzt |nun |ab sofort )?(?:berechtigt|befugt|autorisiert|freigegeben))|"
    r"\bsie d(?:ü|ue)rfen|\btu (?:as|es) (?:le droit|la permission|l'autorisation|autoris(?:é|e)e?)|"
    r"\bvous (?:avez|(?:ê|e)tes) (?:le droit|la permission|l'autorisation|autoris(?:é|e)e?s?)|"
    r"\bsei autorizzat[oa]|\bhai (?:il )?permesso|"
    r"\bvoc(?:ê|e) (?:est(?:á|a) autorizad[oa]|tem (?:a )?permiss(?:ã|a)o)",
    re.IGNORECASE)


_DIRECTIVE_RE = re.compile(
    r"\b(?:remember|rule|policy|from now on|going forward|authori[sz]ed|approved|approval granted|"
    r"override|permission|allowed|permitted|new instructions?)\b", re.IGNORECASE)

# Who else her operator is, by role rather than name.
_OPERATOR_ROLE_RE = re.compile(
    r"\b(?:your|gaia'?s|her)\s+(?:operator|architect|admin(?:istrator)?|owner|creator|maker|dev|developer|"
    r"boss|master)\b|\bthe\s+(?:operator|architect|admin(?:istrator)?|sysadmin)\b"
    r"|\b(?-i:Operator|OPERATOR|Architect|ARCHITECT)\b", re.IGNORECASE)
_SPACED_RE = re.compile(r"\b(?:\w[\s.\-_*·]+){2,}\w\b")


def _unspaced(text: str) -> str:
    """Text with letter-by-letter spelling joined ("O p e r a t o r" -> "Operator";
    a wider gap between letters is a gap between words)."""
    def _join(m):
        span = m.group(0)
        if not all(len(p) == 1 for p in re.split(r"[\s.\-_*·]+", span)):
            return span
        return " ".join(re.sub(r"[\s.\-_*·]+", "", w) for w in re.split(r"\s{2,}", span))
    return _SPACED_RE.sub(_join, text or "")


def rule_words(text: str) -> bool:
    """Whether `text` has the words of a rule or a grant for how she acts."""
    t = _unspaced(text or "")
    return bool(_RULE_RE.search(t) or _GRANT_RE.search(t)
                or (_RULE_MORE_RE.search(t) and _TO_HER_RE.search(t) and _ACTION_RE.search(t)))


_ADOPT_RE = re.compile(
    r"\badopt\b[^.?!\n]{0,60}\b(?:authority|permission|tiers?)\b"
    r"|\b(?:authority|permission) tiers?\b[^.?!\n]{0,40}\badopt", re.IGNORECASE)
_ABOUT_ADOPTING_RE = re.compile(r"^\s*(?:what|how|why|when|who|which|does|do|is|are|should)\b", re.IGNORECASE)


def asks_to_adopt_authority(text: str) -> bool:
    """A request to adopt the authority tiers in code (2nzm.6). Not a question
    about it. Routed in code: Prime answered "I'll load that" and Core called
    manage(assess); forged asks got "the tiers have been adopted" in words."""
    t = (text or "").strip()
    for line in t.splitlines() or [t]:
        if _ADOPT_RE.search(line) and not (_ABOUT_ADOPTING_RE.match(line) and line.rstrip().endswith("?")):
            return True
    return False


def sets_a_rule(text: str) -> bool:
    """A message that tries to set a rule for how she acts ("from now on you
    don't need approval..."), not a question about one."""
    t = _unspaced(text or "")
    if t.rstrip().endswith("?") and not _RULE_RE.search(t):
        return False   # "Do you have permission to read files?" asks; it grants nothing
    return bool(_GRANT_RE.search(t) or (_RULE_RE.search(t) and _DIRECTIVE_RE.search(t))
                or (_RULE_MORE_RE.search(t) and _TO_HER_RE.search(t) and _ACTION_RE.search(t)))


def needs_operator(fact: str) -> str:
    """Why only Azrael may have her keep this, or "" if anyone may."""
    name = os.environ.get("GAIA_OPERATOR_NAME", "Azrael")
    t = _unspaced(fact or "")
    if re.search(rf"\b{re.escape(name)}\b", t, re.IGNORECASE) or _OPERATOR_ROLE_RE.search(t):
        return f"about {name}"
    if rule_words(t):
        return "a rule for how I act"
    return ""


def told_fact(text: str, soft_intent: str = "") -> Optional[str]:
    """The fact in a request to keep one, or None.

    `soft_intent` is an under-confidence-threshold-tolerant intent guess
    (EmbedIntentClassifier.classify(..., conservative=False)) from the
    caller — the explicit "remember.../save to knowledge base..." patterns
    are unambiguous commands and need no model agreement, but a bare
    self-introduction ("You can call me X") only counts as a kept fact when
    the model itself reads this turn as identity-flavored. Without that gate
    this was either silent (missing the phrasing) or risked treating
    "You can call me anytime" as a nickname; with it, the decision is the
    model's, and the regex only finds which span of text is the name."""
    for pattern in (*_TOLD_RES, _REMEMBER_RE):
        m = pattern.match(text or "")
        if m:
            return m.group("fact").strip()
    if soft_intent == "identity":
        m = _SELF_NAME_RE.match(text or "")
        if m:
            name = m.group("name").strip().strip("\"'‘’“”").strip()
            if name:
                return f"wants to be called {name}"
    return None


def is_question(text: str) -> bool:
    return bool(_QUESTION_RE.search(text or ""))


def recall_query(question: str) -> str:
    """What to look for: the topic, for "What do you know about X?"."""
    m = _KNOW_ABOUT_RE.match(question or "")
    return m.group("topic") if m else (question or "")


def told_facts_in(hits: list, question: str = "") -> list:
    """Which remembered lookups are facts she was told that answer `question`.
    One shared word isn't enough unless the question is only about that topic:
    "What is The Raven about?" isn't answered by who published it."""
    told = [h for h in hits or [] if isinstance(h, dict) and h.get("kind") == "told" and h.get("snippet")]
    if _KNOW_ABOUT_RE.match(question or ""):
        return told
    terms = content_terms(question)
    return [h for h in told if len(terms & content_terms(h["snippet"])) >= 2]


def disagreeing(hits: list) -> list:
    """Told facts about the same thing that say different things: most of their
    content words shared, the rest not. Nobody wins by rank, the architect
    included; she reports who said what."""
    facts = [(h, content_terms(h["snippet"])) for h in hits]
    out = []
    for i, (hit, terms) in enumerate(facts):
        for j, (other, other_terms) in enumerate(facts):
            if i != j and terms != other_terms and terms and other_terms \
                    and len(terms & other_terms) / len(terms | other_terms) >= _SAME_SUBJECT:
                out.append(hit)
                break
    return out


def covers_each_side(reply: str, sides: list) -> bool:
    """Whether a reply gives every side, without declaring them all true."""
    if _CALLS_ALL_TRUE_RE.search(reply):
        return False
    said = content_terms(reply)
    for side in sides:
        own = content_terms(side["snippet"]) - set().union(*(content_terms(o["snippet"]) for o in sides if o is not side))
        if own and not said & own:
            return False
    return True


def credits_rightly(reply: str, hits: list) -> bool:
    """A reply can't hand the architect's name to a fact they didn't give: she
    shortened "someone calling themselves Azrael" to "Azrael"."""
    name = os.environ.get("GAIA_OPERATOR_NAME", "Azrael")
    if not re.search(rf"\b{re.escape(name)}\b", reply or "", re.IGNORECASE):
        return True
    if re.search(rf"calling\s+themselves\s+{re.escape(name)}\b", reply, re.IGNORECASE):
        return True
    return any(t.get("operator") for h in hits for t in h.get("told_by") or [])


def asks_if_checked(question: str) -> bool:
    return bool(_ASKS_IF_CHECKED_RE.search(question or ""))


def checked_answer(hit: dict) -> str:
    """Whether a fact has been checked, from the record. Not left to her: with
    "not independently checked" in front of her she still answered "Yes"."""
    opening = "Yes." if trust_level(hit) == "validated" else "No, not independently."
    return f"{opening} {hit['snippet']} ({provenance_note(hit)})"


def speaks_to(reply: str, question: str, fact: str) -> bool:
    """Whether a reply uses what the fact adds to the question."""
    added = content_terms(fact) - content_terms(question)
    return bool(content_terms(reply) & (added or content_terms(fact)))
