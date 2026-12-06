"""Post-generation quality gate: an empty or too-short reply from Core, or a
recitation that came back as a summary, goes to Prime on the GPU.

The gate shifts to FOCUSING for it (CPU Prime is for observing) and back to
AWAKE after, only when it was the one that shifted: it used to post AWAKE
every time, so in her resting gear 2 (since 2026-11-04) an escalation left
her in gear 1.
"""
import logging
import os

from gaia_core.utils.output_router import _strip_think_tags_robust as strip_think_tags

logger = logging.getLogger("GAIA.AgentCore")

_GREETINGS = ["hi", "hello", "hey", "bye", "thanks"]
_RECITE_WORDS = ["recite", "recitation", "full text", "reproduce", "quote the"]
# Lines of the requested work present: a recitation, not an analysis.
_POEM_LINES = ["'twas brillig", "twas brillig", "vorpal blade", "snicker-snack", "callooh! callay",
               "once upon a", "shall i compare thee"]
_ANALYSIS = ["nonsense poem", "allegory", "metaphor", "literary", "analysis", "published in", "written by",
             "features made-up", "is a poem", "from his novel", "tells a brief", "action items",
             "cross-reference", "knowledge graph", "i can recite", "i'll recite", "here is a summary"]
_PREFERRED_DOMAINS = ["poets.org", "poetryfoundation.org"]   # clean text, less cruft than Wikipedia


def recitation_summarized(user_input: str, reply: str) -> bool:
    low = (user_input or "").lower()
    if not any(w in low for w in _RECITE_WORDS):
        return False
    r = reply.lower()
    if not any(line in r for line in _POEM_LINES) and any(p in r for p in _ANALYSIS):
        logger.info("Quality gate: recitation requested but Core summarized instead (%d chars, %d newlines)",
                    len(reply), reply.count("\n"))
        return True
    return False


def reason(user_input: str, reply: str, selected_model_name: str):
    """(why Prime should answer instead or None, recitation summarized)."""
    if selected_model_name in ("prime", "groq_fallback"):
        return None, False
    # NB: the greeting exemption matches substrings ("hi" in "this"), as it always has.
    too_short = len(reply) < 10 and not any(t in (user_input or "").lower() for t in _GREETINGS)
    summarized = recitation_summarized(user_input, reply)
    if summarized:
        return "recitation request got summary instead of full text", True
    if not reply:
        return "empty response", False
    if too_short:
        return f"response too short ({len(reply)} chars)", False
    return None, False


def ensure_prime_loaded(prime_endpoint: str):
    """Generator: Prime's model loaded on the GPU (managed mode reports
    active; GGUF just says ok). Raises when loading fails."""
    import httpx
    ph = httpx.get(f"{prime_endpoint}/health", timeout=5)
    health = ph.json() if ph.status_code == 200 else {}
    if health.get("model_loaded") or health.get("mode") == "active" or health.get("status") == "ok":
        return
    logger.info("Prime in standby — loading model for escalation")
    yield {"type": "token", "value": "[(i) Loading Prime model...]\n"}
    model = os.environ.get("PRIME_MODEL_PATH", "/models/prime")  # 2bwj: was a deleted model
    resp = httpx.post(f"{prime_endpoint}/model/load", json={"model": model, "device": "cuda"}, timeout=180.0)
    if resp.status_code == 409:   # already loaded (a race): fine
        logger.info("Prime already loaded (409) — proceeding")
    elif resp.status_code != 200 or not resp.json().get("ok"):
        raise RuntimeError(f"Prime model load failed: {resp.text[:200]}")
    else:
        logger.info("Prime model loaded for escalation")


def _fetch_full_text(results):
    """Generator: the full text from the first trusted page that has it."""
    import gaia_core.utils.mcp_client as mcp_client
    urls = [r.get("url") for r in results if r.get("trust_tier") == "trusted" and r.get("url")]
    urls.sort(key=lambda u: 0 if any(d in u for d in _PREFERRED_DOMAINS) else 1)
    for url in urls[:2]:
        try:
            logger.info("Fetching full content from %s", url)
            yield {"type": "token", "value": f"[(i) Fetching full text from {url.split('/')[2]}...]\n"}
            yield {"type": "flush"}
            got = mcp_client.call_jsonrpc("web_fetch", {"url": url})
            if got.get("ok"):
                r = got.get("response", {}).get("result", {})
                text = r.get("content", r.get("text", ""))
                if isinstance(text, str) and len(text) > 50:
                    logger.info("Fetched %d chars from %s", len(text), url)
                    return text[:2000]   # enough for most poems
        except Exception as err:
            logger.warning("web_fetch failed for %s: %s", url, err)
    return ""


def tool_context(packet, summarized: bool):
    """Generator: the turn's web results for Prime (for a recitation, the full page)."""
    routing = getattr(packet, 'tool_routing', None)
    result = getattr(routing, 'execution_result', None) if routing else None
    output = getattr(result, 'output', None) if result else None
    if not (isinstance(output, dict) and output.get("results")):
        return ""
    fetched = (yield from _fetch_full_text(output["results"])) if summarized else ""
    if fetched:
        return f"\n\nFull content fetched from web:\n{fetched}"
    snippets = [f"Source: {r.get('title', '')}\n{r.get('snippet', '')}" for r in output["results"][:3]]
    return "\n\nWeb search results:\n" + "\n---\n".join(snippets)


def _text_of(result) -> str:
    text = ""
    if isinstance(result, dict):
        text = result.get("response", "") or result.get("text", "")
        if not text and "choices" in result:
            text = result["choices"][0].get("message", {}).get("content", "")
    elif isinstance(result, str):
        text = result
    return strip_think_tags(text).strip() if text else ""


def _direct(prime_endpoint: str, user_input: str) -> str:
    """Prime's API directly: no tools, but an answer."""
    import httpx
    resp = httpx.post(f"{prime_endpoint}/v1/chat/completions",
                      json={"messages": [{"role": "user", "content": user_input}],
                            "max_tokens": 2048, "temperature": 0.7}, timeout=120.0)
    return _text_of(resp.json()) if resp.status_code == 200 else ""


def ask_prime(agent, packet, user_input: str, summarized: bool, prime_endpoint: str):
    """Generator: Prime's answer through the model pool (system prompt, tool
    results), else its API directly. Returns (text, how)."""
    prime = agent.model_pool.models.get("prime") if "prime" in agent.model_pool.models else None
    if not prime:
        return _direct(prime_endpoint, user_input), "direct"
    text = ""
    try:
        msgs = []
        sys_prompt = getattr(packet, '_system_prompt', '') or ''
        if sys_prompt:
            msgs.append({"role": "system", "content": sys_prompt})
        asked = user_input + (yield from tool_context(packet, summarized))
        if summarized:
            asked += "\n\nIMPORTANT: Please reproduce the FULL TEXT of the requested work, not a summary. Recite it verbatim."
        msgs.append({"role": "user", "content": asked})
        max_tok = packet.context.constraints.max_tokens if hasattr(packet.context, 'constraints') else 2048
        text = _text_of(prime.create_chat_completion(messages=msgs, max_tokens=max_tok))
    except Exception as err:
        logger.warning("Model pool escalation failed: %s — falling back to direct API", err)
    return (text, "pool") if text else (_direct(prime_endpoint, user_input), "direct")


def restore_gear(before) -> None:
    """Back to AWAKE, unless she was already FOCUSING before the gate shifted
    (her resting gear 2): then the gate never shifted and there is nothing to undo."""
    if before == "focusing":
        return
    import httpx
    from gaia_core.cognition.turn.model_select import orchestrator
    try:
        resp = httpx.post(f"{orchestrator()}/consciousness/awake", timeout=120.0)
        if resp.status_code == 200:
            logger.info("Consciousness transition back to AWAKE: %s", resp.json().get("configuration"))
        else:
            logger.warning("Consciousness AWAKE transition failed: %s", resp.status_code)
    except Exception as err:
        logger.warning("Consciousness AWAKE transition failed: %s", err)


_SHIFT_FALLBACK = {
    "rejected": "[(i) GPU swap failed — using Prime on CPU.]\n",
    "timeout": "[(i) GPU swap still in progress — trying Prime anyway.]\n",
    "error": "[(i) Orchestrator unavailable — using Prime on CPU.]\n",
}


def run(agent, packet, user_input: str, full_response: str, selected_model_name: str):
    """Generator: returns (reply, responding model)."""
    from gaia_core.cognition.turn.model_select import gear_now, shift_to_focusing
    reply = strip_think_tags(full_response).strip() if full_response else ""
    why, summarized = reason(user_input, reply, selected_model_name)
    if not why:
        return full_response, selected_model_name
    logger.warning("Post-generation quality gate: %s from %s. Attempting Prime escalation.", why, selected_model_name)
    prime_endpoint = os.environ.get("PRIME_ENDPOINT", "http://gaia-prime:7777")
    before = gear_now()
    escalated = False
    try:
        yield {"type": "token", "value": f"\n\n[(i) Core response insufficient ({why}). "
                                         "Requesting FOCUSING mode — swapping Prime to GPU...]\n\n"}
        if before != "focusing":
            yield {"type": "token", "value": "[(i) Switching to FOCUSING mode...]\n"}
            yield {"type": "flush"}
            outcome = yield from shift_to_focusing()
            if outcome != "focusing":
                yield {"type": "token", "value": _SHIFT_FALLBACK[outcome]}
        yield from ensure_prime_loaded(prime_endpoint)
        text, how = yield from ask_prime(agent, packet, user_input, summarized, prime_endpoint)
        if text and len(text) > len(reply):
            full_response, selected_model_name, escalated = text, "prime", True
            logger.info("Post-generation escalation to Prime%s succeeded (%d chars)",
                        " (direct)" if how == "direct" else "", len(text))
            yield {"type": "token", "value": text}
    except Exception as err:
        logger.warning("Post-generation escalation to Prime failed: %s", err)
    restore_gear(before)   # whether or not it worked: don't leave Prime on the GPU
    if not escalated:
        logger.warning("Post-generation escalation failed; using original response")
    return full_response, selected_model_name
