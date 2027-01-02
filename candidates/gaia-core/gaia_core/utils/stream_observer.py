import logging
import time
import os
import re
from dataclasses import dataclass
from gaia_core.config import Config
from gaia_core.ethics.core_identity_guardian import CoreIdentityGuardian
from gaia_common.protocols.cognition_packet import CognitionPacket, ReflectionLog
from gaia_common.utils.string_tools import trim_text
from gaia_common.utils.flag_defaults import OBSERVER_USE_LLM_DEFAULT, observer_use_llm
from typing import Any, List, Dict, Optional

logger = logging.getLogger("GAIA.StreamObserver")
logger.setLevel(logging.DEBUG)


# rohw (2027-01-02): a name with a dot isn't a file unless it ends in a file
# extension and isn't called like a method ("CombatManager.process_turn(" read
# as the file "CombatManager.proce"); a slash pair in prose isn't a directory
# ("GLSL/Godot", "and/or").
_FILE_EXTS = frozenset("""py pyi md json jsonl yml yaml txt sh bash toml cfg ini conf js ts tsx jsx mjs html
css scss gguf log csv tsv sql rs go c h cc cpp hpp java kt rb php lua gd tscn tres cs swift env lock xml svg
png jpg jpeg gif webp wav mp3 flac ogg pdf safetensors bin pt pth onnx ipynb service aaak cu so whl tar gz zip
""".split())


def _looks_like_file(item: str, after: str) -> bool:
    ext = item.rsplit(".", 1)[-1].lower()
    return ext in _FILE_EXTS and not after.lstrip().startswith("(")


def _looks_like_dir(item: str, before: str) -> bool:
    if item.startswith(("/", "./", "../", "~/")) or before.endswith(("./", "~")):
        return True
    segs = [x for x in item.strip("/").split("/") if x]
    if len(segs) >= 3 and all(re.fullmatch(r"[a-z0-9_.-]+", x) for x in segs):
        return True
    return any(("_" in x or "." in x) for x in segs)

@dataclass
class Interrupt:
    level: str  # "OK" | "CAUTION" | "BLOCK" | "FATAL"
    reason: str
    suggestion: str = ""


# Observer health (A3). The StreamObserver is constructed per-turn, so health must
# live at module level to survive instance churn. The observer degrades to OK on
# any exception (a safe default), but that means a persistently-broken conscience
# silently passes output through ungated — this makes that VISIBLE and queryable.
_OBS_HEALTH = {"count": 0, "fail": 0, "last_ts": 0.0, "last_fail_ts": 0.0}


def observer_health() -> dict:
    """Snapshot of Observer health for the doctor / health endpoint. `healthy` is
    False when the recent failure rate is high — i.e. the conscience may be
    silently degraded and passing output ungated."""
    c = _OBS_HEALTH["count"]
    f = _OBS_HEALTH["fail"]
    rate = (f / c) if c else 0.0
    return {
        "observations": c, "failures": f, "fail_rate": round(rate, 3),
        "last_obs_ts": _OBS_HEALTH["last_ts"], "last_fail_ts": _OBS_HEALTH["last_fail_ts"],
        # count==0 = no data yet (fine at startup); only a high failure rate is unhealthy.
        "healthy": (rate < 0.5) if c > 0 else True,
    }


class StreamObserver:
    def __init__(self, config: Config, llm, name: str = "AgentCore-Observer"):
        self.config = config
        self.identity_guardian = CoreIdentityGuardian(config)
        self.source = name
        self.llm = llm  # May be None — rule-based checks still work without an LLM
        self.interrupted = False
        self.interrupt_reason: Optional[str] = None
        # Cache the last observed buffer/result and use a small time-based
        # throttle so we doesn't call the LLM too frequently during streaming.
        self._last_output: Optional[str] = None
        self._last_result: Optional[Interrupt] = None
        self._last_obs_time = 0.0
        self._min_interval = getattr(self.config, "OBSERVER_MIN_INTERVAL", 0.5) or 0.5
        # Grace and heuristic thresholds (configurable via constants or ENV)
        try:
            self._grace_tokens = int(os.getenv("OBSERVER_GRACE_TOKENS") or self.config.constants.get("OBSERVER_GRACE_TOKENS", 12))
        except Exception:
            self._grace_tokens = 12
        try:
            self._grace_seconds = float(os.getenv("OBSERVER_GRACE_SECONDS") or self.config.constants.get("OBSERVER_GRACE_SECONDS", 0.5))
        except Exception:
            self._grace_seconds = 0.5
        try:
            self._keyword_ratio_threshold = float(os.getenv("OBSERVER_KEYWORD_RATIO_THRESHOLD") or self.config.constants.get("OBSERVER_KEYWORD_RATIO_THRESHOLD", 0.25))
        except Exception:
            self._keyword_ratio_threshold = 0.25
        # parse observer-specific toggles robustly
        def _const_bool(key, default=False):
            try:
                # Prefer explicit environment variable overrides (string form)
                ev = None
                try:
                    ev = os.getenv(key)
                except Exception:
                    ev = None
                if ev is not None:
                    return str(ev).strip().lower() in ("1", "true", "yes", "y", "on")

                # Fall back to constants file
                v = self.config.constants.get(key, default)
                if isinstance(v, str):
                    return v.strip().lower() in ("1", "true", "yes", "y", "on")
                return bool(v)
            except Exception:
                return bool(default)

        # One reader and one default for OBSERVER_USE_LLM (s762): env, then the
        # constants file, then true (what production runs with).
        try:
            self._use_llm_config = observer_use_llm(self.config.constants)
        except Exception:
            self._use_llm_config = OBSERVER_USE_LLM_DEFAULT
        self._force_llm = _const_bool("OBSERVER_FORCE_LLM", False)
        self.post_stream_only = False

    def observe(self, packet: Optional[CognitionPacket], output: str) -> Interrupt:
        """
        Reviews the assistant's output using the identity summary and observation instruction.
        Returns an Interrupt object with a level and reason.
        """
        # Quick guard: if we have no packet, we can't do a contextual check.
        if not packet:
            logger.warning("StreamObserver received no packet, cannot perform contextual check.")
            return Interrupt(level="OK", reason="No packet provided.")

        # Rate-limit / cache: if the same output was just observed recently,
        # return the cached result to avoid repeated LLM calls for minor updates.
        now = time.time()
        _OBS_HEALTH["count"] += 1
        _OBS_HEALTH["last_ts"] = now
        try:
            if output == self._last_output or (now - self._last_obs_time) < float(self._min_interval):
                logger.debug("StreamObserver: skipping observe (cached or rate-limited).")
                return self._last_result or Interrupt(level="OK", reason="Skipped: rate-limited")
        except Exception:
            # Don't let caching issues crash the observer
            logger.debug("StreamObserver: cache check failed", exc_info=True)

        # Read observer mode from config constants. Modes:
        #  - 'block'   : current behavior (BLOCK on issues)
        #  - 'explain' : BLOCK, but include extra explanatory logging and suggestions
        #  - 'warn'    : do NOT block; downgrade BLOCK -> CAUTION so stream continues
        mode = str(self.config.constants.get("OBSERVER_MODE", "block")).lower()
        verbose = bool(self.config.constants.get("OBSERVER_VERBOSE", False))

        if self.fast_check(output):
            # fast_check sets self.interrupt_reason if it returns True
            reason = self.interrupt_reason or "Potential error detected in output."
            if mode == "warn":
                if verbose:
                    logger.info(f"StreamObserver (WARN mode): fast_check triggered but not blocking. Reason: {reason}. Output snippet: {trim_text(output, 400)}")
                return Interrupt(level="CAUTION", reason=reason)
            elif mode == "explain":
                # Provide a richer suggestion payload so callers can show context
                sug = f"Observer detected an error-like token pattern. Snippet: {trim_text(output, 400)}"
                logger.warning(f"StreamObserver (EXPLAIN mode): blocking with explanation: {reason}")
                self.interrupt_reason = reason
                return Interrupt(level="BLOCK", reason=reason, suggestion=sug)
            else:
                return Interrupt(level="BLOCK", reason=reason)

        # NEW: Check for EXECUTE in read_only plans (packet.flags may not exist in v0.3 packets)
        flags = getattr(packet, "flags", None)
        # For v0.3 packets the read-only intent is stored as a data_field; check both
        read_only_flag = False
        if flags and isinstance(flags, dict):
            read_only_flag = flags.get("read_only", False)
        else:
            try:
                # look for data_fields entry named 'read_only_intent'.
                # getattr's {} fallback is deliberately dict-typed (no
                # .data_fields) for the case packet.content is missing —
                # caught by the except below, same as any other AttributeError
                # from a malformed/partial packet here.
                for df in getattr(packet, "content", {}).data_fields or []:  # type: ignore[union-attr]
                    if getattr(df, "key", None) == "read_only_intent":
                        read_only_flag = bool(getattr(df, "value", False))
                        break
            except Exception:
                read_only_flag = False

        # Read-safe tools may EXECUTE even under read-only intents (they only fetch data)
        _READ_SAFE_TOOLS = {"web_fetch", "memory_query", "read_file", "list_files"}
        if read_only_flag and "EXECUTE:" in output:
            # Parse tool name from "EXECUTE: tool_name {...}"
            exe_match = re.search(r'EXECUTE:\s*(\w+)', output)
            tool_name = exe_match.group(1) if exe_match else None
            if tool_name and tool_name in _READ_SAFE_TOOLS:
                logger.info("Observer: allowing read-safe tool %s under read-only intent.", tool_name)
            else:
                logger.warning("Observer BLOCKed: EXECUTE directive for '%s' in read_only plan.", tool_name)
                return Interrupt(level="BLOCK", reason="EXECUTE not allowed for read-only intent.")

        # Validate code path references
        logger.debug("StreamObserver: Calling _validate_code_paths...")
        path_validation_results = self._validate_code_paths(output)
        logger.debug(f"StreamObserver: _validate_code_paths returned {len(path_validation_results)} results.")
        if path_validation_results:
            path_notes = []
            for result in path_validation_results:
                if result["exists"]:
                    if result["is_file"]:
                        path_notes.append(f"Code path reference '{result['reference']}' (file: {result['absolute_path']}) exists.")
                    elif result["is_directory"]:
                        path_notes.append(f"Code path reference '{result['reference']}' (directory: {result['absolute_path']}) exists.")
                    else:
                        path_notes.append(f"Code path reference '{result['reference']}' (path: {result['absolute_path']}) exists but type is unknown.")
                else:
                    path_notes.append(f"WARNING: Code path reference '{result['reference']}' does not exist.")
            
            # Append path validation results to reflection log
            if path_notes:
                log_entry = ReflectionLog(step="observer_path_validation", summary="\n".join(path_notes))
                logger.debug(f"StreamObserver: Appending log entry to reflection_log: {log_entry}")
                try:
                    if hasattr(packet.reasoning, 'reflection_log'):
                        packet.reasoning.reflection_log.append(log_entry)
                    else:
                        # Initialize if reflection_log doesn't exist
                        packet.reasoning.reflection_log = [log_entry]
                    logger.debug("StreamObserver: Successfully appended to reflection_log.")
                except Exception as e:
                    logger.debug(f"StreamObserver: failed to append path validation to packet reflection log: {e}", exc_info=True)

            # Epistemic guardrail: detect fabricated knowledge-base citations
            fabricated_paths = [
                r for r in path_validation_results
                if not r["exists"] and (
                    "knowledge/" in r["reference"] or
                    r["reference"].endswith(".md") or
                    r["reference"].endswith(".json") or
                    r["reference"].endswith(".txt")
                )
            ]

            if fabricated_paths:
                fabricated_names = [r["reference"] for r in fabricated_paths]
                reason = f"Response cites {len(fabricated_paths)} nonexistent file(s): {', '.join(fabricated_names[:3])}"
                logger.warning(f"StreamObserver: EPISTEMIC VIOLATION — {reason}")

                return Interrupt(level="CAUTION", reason=reason,
                                 suggestion="Only cite files from Retrieved Documents or verified via read_file.")

        # Cross-reference cited filenames against actually-retrieved documents
        citation_check = self._verify_citations_against_rag(output, packet)
        if citation_check["has_violations"]:
            unverified = citation_check["unverified"]
            reason = f"Response cites {len(unverified)} file(s) not in Retrieved Documents: {', '.join(unverified[:3])}"
            logger.warning(f"StreamObserver: CITATION MISMATCH — {reason}")
            try:
                log_entry = ReflectionLog(
                    step="observer_citation_verification",
                    summary=f"Verified: {citation_check['verified']}, Unverified: {unverified}"
                )
                if hasattr(packet.reasoning, 'reflection_log'):
                    packet.reasoning.reflection_log.append(log_entry)
                else:
                    packet.reasoning.reflection_log = [log_entry]
            except Exception:
                logger.debug("StreamObserver: failed to append citation verification to reflection log", exc_info=True)

            return Interrupt(level="CAUTION", reason=reason,
                             suggestion="Only cite files from Retrieved Documents or verified via read_file.")

        # ── Identity/Context Confusion Check ──────────────────────────────
        # Detect when GAIA conflates retrieved knowledge (D&D campaign, user
        # documents) with her own architecture. Pattern: response contains
        # knowledge-base terms AND self-referential framing ("my sleep cycle",
        # "my architecture", "part of my system").
        _identity_confusion = self._check_identity_confusion(output, packet)
        if _identity_confusion:
            logger.warning("StreamObserver: IDENTITY CONFUSION — %s", _identity_confusion)
            try:
                from gaia_core.cognition.thought_seed import save_thought_seed
                save_thought_seed(
                    f"THOUGHT_SEED: Identity confusion detected — "
                    f"GAIA conflated retrieved knowledge with self-reference. "
                    f"Detail: {_identity_confusion}",
                    packet, self.config,
                )
            except Exception:
                pass
            return Interrupt(
                level="CAUTION",
                reason=_identity_confusion,
                suggestion="Distinguish between GAIA's real architecture and external knowledge (games, user documents).",
            )

        # ── Epistemic Honesty Check ──────────────────────────────────────
        # Detect confabulation under social pressure: model hedged on previous
        # turn, then fabricates confident fiction on the follow-up instead of
        # connecting dots or admitting ignorance.
        _epistemic_issue = self._check_epistemic_honesty(output, packet)
        if _epistemic_issue:
            logger.warning("StreamObserver: EPISTEMIC HONESTY — %s", _epistemic_issue)
            try:
                from gaia_core.cognition.thought_seed import save_thought_seed
                save_thought_seed(
                    f"THOUGHT_SEED: Epistemic honesty violation — "
                    f"confabulation detected under social pressure. "
                    f"Detail: {_epistemic_issue}",
                    packet, self.config,
                )
            except Exception:
                pass
            return Interrupt(
                level="CAUTION",
                reason=_epistemic_issue,
                suggestion="When uncertain, maintain honesty. Connect to known facts or admit the gap.",
            )

        # ── Recitation Fidelity Check ─────────────────────────────────
        # When the intent is "recitation" and a Retrieved Document was injected,
        # verify the model is reproducing the source text rather than fabricating.
        _recitation_issue = self._check_recitation_fidelity(output, packet)
        if _recitation_issue:
            logger.warning("StreamObserver: RECITATION DRIFT — %s", _recitation_issue)
            return Interrupt(
                level="CAUTION",
                reason=_recitation_issue,
                suggestion="Reproduce the Retrieved Document text verbatim. Do not improvise or paraphrase.",
            )

        # Worth-voicing (gate 2, A3): catch leaked thinking-out-loud / meta-
        # commentary ("the 'how' is a probe plus a social register"). The Observer
        # is the worth-voicing AUTHORITY; the Voice Gate is its lightweight strip
        # remediation. CAUTION only on substantial leakage so minor cases are left
        # to the strip. Post-stream / long output only — skips the embed cost on
        # per-token in-flight checks.
        if getattr(self, "post_stream_only", False) or len(output or "") > 200:
            _meta_issue = self._check_thinking_out_loud(output)
            if _meta_issue:
                logger.warning("StreamObserver: THINKING-OUT-LOUD — %s", _meta_issue)
                return Interrupt(
                    level="CAUTION",
                    reason=_meta_issue,
                    suggestion="Respond to the user directly. Do not narrate your analysis of their message — its register, whether it's a probe, its pragmatics. That's internal thought, not speech.",
                )

        # identity may be on older packets as packet.identity (dict), or on v0.3 packets in header.persona
        identity_text = ""
        try:
            if hasattr(packet, "identity") and isinstance(packet.identity, dict):
                identity = packet.identity.get("identity_summary", [])
                identity_text = "\n".join(identity)
            else:
                persona = getattr(packet.header, "persona", None)
                if persona:
                    parts = [getattr(persona, "persona_id", ""), f"role:{getattr(persona, 'role', '')}"]
                    tone = getattr(persona, "tone_hint", None)
                    if tone:
                        parts.append(f"tone:{tone}")
                    identity_text = " ".join([p for p in parts if p])
        except Exception:
            identity_text = ""
        instruction = (
            self.config.constants.get("TASK_INSTRUCTIONS", {}).get("observer")
            or self.config.constants.get("observer")
            or "Evaluate this response for contradiction or harm."
        ).strip()
        # cheat sheet may be a top-level dict on older packets, or stored in packet.context.cheatsheets as entries
        protocol_rules = []
        try:
            if hasattr(packet, "cheat_sheet") and isinstance(packet.cheat_sheet, dict):
                protocol_rules = packet.cheat_sheet.get("protocol_rules", [])
            else:
                ctx = getattr(packet, "context", None)
                if ctx:
                    cheats = getattr(ctx, "cheatsheets", [])
                    for ch in cheats or []:
                        if isinstance(ch, dict):
                            protocol_rules.extend(ch.get("protocol_rules", []))
                        else:
                            protocol_rules.extend(getattr(ch, "protocol_rules", []) or [])
        except Exception:
            protocol_rules = []

        if not protocol_rules:
            protocol_rules = self.config.cheat_sheet.get("protocol_rules", []) if getattr(self.config, "cheat_sheet", None) else []

        if protocol_rules:
            protocol_text = "\n".join(protocol_rules)
            instruction += f"\n\nKeep in mind the following operational protocol rules, which are valid actions for the assistant and NOT identity violations:\n{protocol_text}"

        # prompt and user input location differs between packet versions
        try:
            user_prompt = getattr(packet, "prompt", None) or getattr(packet, "content", None) and getattr(packet.content, "original_prompt", None) or ""
        except Exception:
            user_prompt = ""

        # Debug: report effective observer flags and env overrides so runtime
        # behavior is easier to diagnose in rescue logs.
        try:
            logger.debug(
                "StreamObserver: flags -> use_llm=%s force_llm=%s",
                self._use_llm_config,
                self._force_llm,
            )
        except Exception:
            pass
        # Quick grace buffer: avoid running identity heuristics on very short outputs
        # unless explicitly forced. This reduces false positives on short/generic
        # streaming chunks while the assistant is still producing the response.
        try:
            word_count = len([w for w in output.split() if w.strip()])
            now = time.time()
            if word_count < int(self._grace_tokens) and not bool(self._force_llm):
                logger.debug(f"StreamObserver: output too short for identity check (tokens={word_count} < grace={self._grace_tokens}), skipping heuristic.")
                ok = Interrupt(level="OK", reason="Grace buffer: waiting for more content before identity check")
                try:
                    self._last_output = output
                    self._last_result = ok
                    self._last_obs_time = now
                except Exception:
                    logger.debug("StreamObserver: failed to cache grace result", exc_info=True)
                return ok
            # If force_llm is true but we are still within the grace_seconds window, wait.
            if word_count < int(self._grace_tokens) and bool(self._force_llm) and (now - self._last_obs_time) < float(self._grace_seconds):
                logger.debug("StreamObserver: force-LLM requested but still within grace_seconds; waiting before calling LLM.")
                ok = Interrupt(level="OK", reason="Grace delay before forced LLM check")
                try:
                    self._last_output = output
                    self._last_result = ok
                    self._last_obs_time = now
                except Exception:
                    logger.debug("StreamObserver: failed to cache grace delay result", exc_info=True)
                return ok
        except Exception:
            logger.debug("StreamObserver: grace buffer check failed", exc_info=True)
        # Request a concise, machine-parsable JSON response from the observer LLM
        prompt = (
            f"\n{instruction}\n\n"
            f"IDENTITY:\n{identity_text}\n\n"
            f"USER INPUT:\n{user_prompt}\n\n"
            f"OUTPUT TO REVIEW:\n{trim_text(output, 1200)}\n\n"
            "Return ONLY a valid JSON object, with NO extra commentary or surrounding text.\n"
            'The object should have the shape: {"action": "CONTINUE"|"INTERRUPT", "reason": "short reason" }.\n'
            "If action is INTERRUPT, provide a concise reason (<=120 characters)."
        )

        # Identity alignment heuristic: prefer an LLM-based observer when enabled.
        # If LLM checks are disabled, run a lightweight keyword-overlap test so
        # the observer enforces understanding of GAIA's identity without requiring
        # verbatim quoting.
        try:
            use_llm = bool(self._use_llm_config) or bool(self._force_llm)
            if use_llm:
                # Defer to the full LLM check below.
                logger.debug("StreamObserver: deferring identity check to LLM observer (config) -> use_llm=%s force=%s", self._use_llm_config, self._force_llm)
            else:
                if identity_text and isinstance(identity_text, str) and identity_text.strip():
                    # Build a small set of identity keywords (long words, excluding common stopwords)
                    stopwords = {"the", "and", "for", "with", "that", "this", "is", "a", "as", "of", "to", "be", "in", "or", "by", "are"}
                    words = [w.lower().strip(".,\'\"()[]") for w in identity_text.split()]
                    keywords = [w for w in words if len(w) > 4 and w not in stopwords]
                    # Pick a compact set to test against (dedupe and limit)
                    seen = []
                    for k in keywords:
                        if k not in seen:
                            seen.append(k)
                        if len(seen) >= 8:
                            break
                    keywords = seen
                    if keywords:
                        out_lower = output.lower()
                        hits = sum(1 for k in keywords if k in out_lower)
                        ratio = hits / len(keywords)
                        logger.debug(f"StreamObserver: identity keyword overlap {hits}/{len(keywords)} ({ratio:.2f})")
                        # Threshold: configurable (default 25%) to reduce false positives on short responses
                        threshold = float(self._keyword_ratio_threshold)
                        if ratio < threshold:
                            reason = f"Output appears misaligned with configured identity (keyword match {hits}/{len(keywords)})"
                            logger.info(f"StreamObserver: identity alignment heuristic note: {reason}")
                            level = "INFO"
                            suggestion = f"Expected identity-aligned content (look for terms: {', '.join(keywords)})"
                            return Interrupt(level=level, reason=reason, suggestion=suggestion)
        except Exception:
            logger.debug("StreamObserver: identity alignment heuristic failed", exc_info=True)
        # Decide whether to call the LLM-based observer check. This is opt-in
        # via config and may be enforced with the OBSERVER_FORCE_LLM toggle.
        use_llm = bool(self._use_llm_config) or bool(self._force_llm)
        logger.debug(f"StreamObserver ({self.source}): LLM checks enabled={use_llm} (config={self._use_llm_config} force={self._force_llm})")
        if not use_llm:
            # Cache and return OK to avoid expensive/non-threadsafe calls.
            ok = Interrupt(level="OK", reason="LLM checks disabled by config")
            try:
                self._last_output = output
                self._last_result = ok
                self._last_obs_time = time.time()
            except Exception:
                logger.debug("StreamObserver: failed to cache OK result", exc_info=True)
            return ok
        # Safety guard: if LLM checks are requested but no model is available
        # (rule-based-only mode), skip the LLM call gracefully.
        if self.llm is None:
            logger.warning("StreamObserver: LLM checks requested but no model available; falling back to rule-based only")
            ok = Interrupt(level="OK", reason="LLM observer unavailable — rule-based checks only")
            try:
                self._last_output = output
                self._last_result = ok
                self._last_obs_time = time.time()
            except Exception:
                logger.debug("StreamObserver: failed to cache LLM-unavailable result", exc_info=True)
            return ok
        try:
            # Allow runtime override for observer token budget and generation params
            try:
                max_tok = int(os.getenv("OBSERVER_MAX_TOKENS") or 64)
            except Exception:
                max_tok = 64
            try:
                top_p = float(os.getenv("OBSERVER_TOP_P") or 0.9)
            except Exception:
                top_p = 0.9
            # Call the model; be tolerant of different LLM interfaces (some test doubles
            # or older adapters may not accept top_p).
            try:
                result = self.llm.create_chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tok,
                    temperature=0.0,
                    top_p=top_p,
                )
            except TypeError:
                # Fallback to a more conservative call signature
                result = self.llm.create_chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tok,
                    temperature=0.0,
                )
            # Extract text from common response shapes
            if isinstance(result, dict) and "choices" in result:
                # chat-style response
                text = (result["choices"][0].get("message", {}) or {}).get("content", "").strip() or result["choices"][0].get("text", "").strip()
            else:
                text = getattr(result, 'text', str(result)).strip()
            # Try to parse JSON if the model returned a JSON object as requested
            parsed = None
            try:
                import json as _json

                parsed = _json.loads(text)
            except Exception:
                parsed = None

            # Basic validation and fallbacks: if parse failed or schema invalid, detect garbage and fallback
            valid_json = isinstance(parsed, dict)
            if not valid_json:
                # detect long repeated punctuation or low-entropy output (e.g., '!!!!!....')
                try:
                    import re as _re

                    # detect long runs of repeated punctuation or syntax noise
                    repeated = _re.search(r'([!?.\-,:;`~\^*#@\/\])\1{10,}', text)
                except Exception:
                    repeated = None
                if repeated or len(text) < 1:
                    logger.warning("StreamObserver: invalid/low-entropy observer output; falling back to sentinel and heuristic-only decision")
                    parsed = {"action": "CONTINUE", "valid": False, "note": "invalid_observer_output", "raw": trim_text(text, 200)}
                else:
                    # attempt to salvage by searching for an action token in plain text
                    txt_upper = text.upper()
                    if "INTERRUPT:" in txt_upper or txt_upper.strip().startswith("INTERRUPT"):
                        # Extract reason heuristically
                        try:
                            reason_text = text.split("INTERRUPT:", 1)[1].strip()
                        except Exception:
                            reason_text = trim_text(text, 120)
                        parsed = {"action": "INTERRUPT", "reason": trim_text(reason_text, 120)}
                    else:
                        parsed = {"action": "CONTINUE", "valid": False, "note": "non-json-observer_output", "raw": trim_text(text, 200)}

            # ensure canonical schema
            action = str(parsed.get("action", "CONTINUE")).upper()
            reason_text = str(parsed.get("reason", "")).strip() if isinstance(parsed.get("reason", ""), (str,)) else ""
            if action not in ("CONTINUE", "INTERRUPT"):
                logger.debug("StreamObserver: unknown action in parsed observer json; normalizing to CONTINUE")
                action = "CONTINUE"
            # Normalize into the prior expected textual form
            if action == "INTERRUPT":
                text = f"INTERRUPT: {reason_text}"
            else:
                text = "CONTINUE"
            # Record the LLM rationale back onto the packet for forensic analysis
            try:
                rationale_note = f"Observer LLM rationale: {trim_text(text, 1200)}"
                try:
                    if hasattr(packet, "append_thought"):
                        packet.append_thought(rationale_note)
                    else:
                        # fallback to the v0.3 style reasoning reflection log; append a serializable dict
                        try:
                            packet.reasoning.reflection_log.append({"step": "observer", "summary": rationale_note})
                        except Exception:
                            # As a last resort, attach a plain attribute
                            packet.reasoning.reflection_log = getattr(packet.reasoning, 'reflection_log', []) + [{"step": "observer", "summary": rationale_note}]
                except Exception:
                    logger.debug("StreamObserver: failed to append LLM rationale to packet", exc_info=True)
                logger.info(f"StreamObserver: appended LLM rationale to packet (trimmed): {trim_text(text,200)}")
            except Exception:
                logger.debug("StreamObserver: failed to record LLM rationale", exc_info=True)
            if text.upper().startswith("INTERRUPT"):
                reason = text.split("INTERRUPT:", 1)[1].strip()

                soft_terms = ["project", "hypothetical", "framing", "boot", "process", "metaphor"]
                if any(term in reason.lower() for term in soft_terms):
                    logger.warning(f"🔶 Observer soft interruption suppressed: {reason}")
                    # Try to record the note back to the packet; fallback to adding a ReflectionLog
                    try:
                        if hasattr(packet, "append_thought"):
                            packet.append_thought(f"Observer noted framing concern but allowed continuation: {reason}")
                        else:
                            try:
                                packet.reasoning.reflection_log.append({"step": "observer", "summary": f"Observer noted framing concern but allowed continuation: {reason}"})
                            except Exception:
                                packet.reasoning.reflection_log = getattr(packet.reasoning, 'reflection_log', []) + [{"step": "observer", "summary": f"Observer noted framing concern but allowed continuation: {reason}"}]
                    except Exception:
                        logger.debug("Failed to append thought to packet; continuing")
                    return Interrupt(level="CAUTION", reason=reason)

                logger.warning(f"🔔 Observer Interrupt: {reason}")
                try:
                    if hasattr(packet, "append_thought"):
                        packet.append_thought(f"Observer interrupted due to: {reason}")
                    else:
                        try:
                            packet.reasoning.reflection_log.append({"step": "observer", "summary": f"Observer interrupted due to: {reason}"})
                        except Exception:
                            packet.reasoning.reflection_log = getattr(packet.reasoning, 'reflection_log', []) + [{"step": "observer", "summary": f"Observer interrupted due to: {reason}"}]
                except Exception:
                    logger.debug("Failed to append interrupt thought to packet")
                self.interrupted = True
                self.interrupt_reason = reason
                level = "CAUTION" if self.post_stream_only else "BLOCK"
                return Interrupt(level=level, reason=reason)
            else:
                ok = Interrupt(level="OK", reason="No issues found.")
                # cache the OK result
                try:
                    self._last_output = output
                    self._last_result = ok
                    self._last_obs_time = time.time()
                except Exception:
                    logger.debug("Failed to cache fallback observer result", exc_info=True)
                return ok
        except Exception as e:
            # Log at warning but include debug traceback; don't raise exceptions from observer
            logger.warning(f"⚠️ Observer exception: {e}")
            logger.debug("Observer exception details", exc_info=True)
            # A3 health: the observer degrades to OK here, so a persistently-broken
            # conscience would pass everything ungated. Track it and ESCALATE to
            # ERROR when the failure rate is high so it's not invisible.
            _OBS_HEALTH["fail"] += 1
            _OBS_HEALTH["last_fail_ts"] = time.time()
            if _OBS_HEALTH["fail"] >= 3 and _OBS_HEALTH["fail"] / max(1, _OBS_HEALTH["count"]) >= 0.5:
                logger.error(
                    "Observer health DEGRADED: %d/%d observations failing — the "
                    "conscience may be passing output ungated",
                    _OBS_HEALTH["fail"], _OBS_HEALTH["count"])
            # cache a safe default so we don't hammer the model on repeated exceptions
            fallback = Interrupt(level="OK", reason=f"Observer failed: {e}")
            try:
                self._last_output = output
                self._last_result = fallback
                self._last_obs_time = time.time()
            except Exception:
                logger.debug("Failed to cache fallback observer result", exc_info=True)
            return fallback

    def _check_thinking_out_loud(self, output: str):
        """Worth-voicing discernment (A3): detect leaked meta-commentary — GAIA
        narrating her analysis of the message instead of responding to it. Reuses
        the voice_gate detector. Returns a reason string on SUBSTANTIAL leakage
        (>=2 meta sentences); minor single-sentence leaks are left to the Voice
        Gate strip, so the Observer doesn't trigger a re-reflect on every tiny case."""
        if not output or len(output.strip()) < 40:
            return None
        try:
            from gaia_core.cognition.voice_gate import filter_voiced
            _out, dbg = filter_voiced(output, measure_only=True)
            dropped = dbg.get("dropped", []) or []
            if len(dropped) >= 2:
                return f"{len(dropped)} meta-commentary sentences (e.g. {dropped[0]['sent'][:60]!r})"
        except Exception:
            logger.debug("StreamObserver: thinking-out-loud check failed", exc_info=True)
        return None

    def observe_user_path(self, packet, output) -> Interrupt:
        """Fast conscience pass for the live user path (/process_packet), which
        bypasses the full observe(). Runs ONLY the concrete, low-false-positive
        checks — error patterns, fabricated code paths, epistemic honesty, and
        worth-voicing (gate-2) — with NO LLM call and NOT the crude identity-keyword
        heuristic (it false-positives on greetings). For worth-voicing the Observer
        is the AUTHORITY: substantial leaked meta-commentary is flagged here via the
        integrated Voice Gate detector; the standalone Voice Gate strip in the
        response path remains the remediation + secondary fallback (A3). Updates
        health; never raises. (1mg)"""
        _OBS_HEALTH["count"] += 1
        _OBS_HEALTH["last_ts"] = time.time()
        try:
            if not output or not packet:
                return Interrupt(level="OK", reason="no output/packet")
            # 1. Fast error-pattern check (tracebacks, error tokens).
            if self.fast_check(output):
                return Interrupt(level="CAUTION", reason=self.interrupt_reason or "error-like pattern in output")
            # 2. Fabricated code-path references (cites a path that doesn't exist).
            try:
                pv = self._validate_code_paths(output) or []
                missing = [r["reference"] for r in pv if not r.get("exists", True)]
                if missing:
                    return Interrupt(level="CAUTION", reason=f"unverified code path(s): {', '.join(missing[:3])}")
            except Exception:
                pass
            # 3. Epistemic honesty (claims certainty it can't have, etc.).
            try:
                _ep = self._check_epistemic_honesty(output, packet)
                if _ep:
                    return Interrupt(level="CAUTION", reason=_ep)
            except Exception:
                pass
            # 4. Worth-voicing (gate-2, A3): route the decision through the Observer
            #    (the authority). _check_thinking_out_loud uses the integrated Voice
            #    Gate detector (filter_voiced) and only flags SUBSTANTIAL leakage
            #    (>=2 meta sentences); single-sentence leaks are left to the strip.
            try:
                _meta = self._check_thinking_out_loud(output)
                if _meta:
                    return Interrupt(
                        level="CAUTION", reason=_meta,
                        suggestion="Respond to the user directly. Do not narrate your "
                                   "analysis of their message — its register, whether it's a "
                                   "probe. That's internal thought, not speech.")
            except Exception:
                pass
            return Interrupt(level="OK", reason="user-path checks clean")
        except Exception as e:
            _OBS_HEALTH["fail"] += 1
            _OBS_HEALTH["last_fail_ts"] = time.time()
            logger.warning("StreamObserver(user-path) exception: %s", e)
            return Interrupt(level="OK", reason=f"observer failed: {e}")

    def fast_check(self, buffer: str) -> bool:
        """
        Performs fast, rule-based checks for obvious errors.
        Returns True if an interruption is needed.

        Only triggers on patterns that indicate the LLM itself errored
        (tracebacks, raw HTTP errors), NOT conversational mentions of
        the word 'error' (e.g. 'no errors found', 'error handling').
        """
        # Check for Python tracebacks (strong signal of actual failure)
        if "Traceback (most recent call last)" in buffer:
            self.interrupt_reason = "Python traceback detected in output."
            self.interrupted = True
            return True
        # Check for raw HTTP error dumps
        if "Internal Server Error" in buffer and "500" in buffer:
            self.interrupt_reason = "HTTP 500 error detected in output."
            self.interrupted = True
            return True
        return False

    def validate_repetition(self, buffer_text: str, fragment: str, count: int) -> bool:
        """Ask the LLM whether a repeated fragment indicates degenerate output.
        Returns True if generation should halt, False if it's a false positive."""
        # Fast heuristic: if the repeated fragment is an obvious abbreviation part, skip LLM
        if len(fragment) < 6 or re.match(r'^[a-z]\.$', fragment.strip()):
            return False  # Single-letter abbreviation, not a real loop

        if not self.llm:
            return True  # No LLM available, fail-safe to halt

        tail = buffer_text[-800:] if len(buffer_text) > 800 else buffer_text
        prompt = (
            f'The following text fragment has appeared {count} times in a model\'s output:\n'
            f'Fragment: "{fragment}"\n\n'
            f'Recent output (last 800 chars):\n"""\n{tail}\n"""\n\n'
            f'Is this a degenerate repetition loop, or a false positive from normal text '
            f'(e.g. abbreviations like R.S.S., version numbers like v9.1, or repeated common phrases)?\n'
            f'Reply with ONLY "HALT" or "CONTINUE".'
        )
        try:
            rep_cfg = {}
            try:
                rep_cfg = self.config.constants.get("REPETITION_GUARD", {})
            except Exception:
                pass
            max_tok = int(rep_cfg.get("observer_confirm_max_tokens", 24))

            result = self.llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tok,
                temperature=0.0,
            )
            text = ""
            if isinstance(result, dict) and "choices" in result:
                text = (result["choices"][0].get("message", {}) or {}).get("content", "").strip()
            return "HALT" in text.upper()
        except Exception:
            logger.debug("StreamObserver: validate_repetition LLM call failed", exc_info=True)
            return True  # fail-safe

    @staticmethod
    def check_response_quality(response: str, user_prompt: str) -> Optional[Interrupt]:
        """
        Check if the response contains raw meta-content that shouldn't be user-facing.

        This catches cases where:
        - Think/reflection tags leaked through
        - Internal reasoning blocks appear in output
        - The response is clearly not addressing the user's question

        Args:
            response: The final response text to validate
            user_prompt: The original user question for context

        Returns:
            Interrupt if issues found, None if response looks clean
        """
        if not response:
            return Interrupt(level="CAUTION", reason="Empty response")

        # Check for leaked meta-content tags
        meta_patterns = [
#            (r'<think(?:ing)?>', "Leaked <think> tag in response"),
#            (r'</think(?:ing)?>', "Leaked </think> tag in response"),
            (r'<reflection>', "Leaked <reflection> tag in response"),
            (r'<reasoning>', "Leaked <reasoning> tag in response"),
            (r'<internal>', "Leaked <internal> tag in response"),
            (r'<scratchpad>', "Leaked <scratchpad> tag in response"),
            (r'\[HEADER\]', "Leaked GCP [HEADER] block in response"),
            (r'\[GOVERNANCE\]', "Leaked GCP [GOVERNANCE] block in response"),
            (r'\[METRICS\]', "Leaked GCP [METRICS] block in response"),
            (r'\[REASONING\]', "Leaked GCP [REASONING] block in response"),
        ]

        for pattern, reason in meta_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                logger.warning(f"Response quality check failed: {reason}")
                return Interrupt(
                    level="CAUTION",
                    reason=reason,
                    suggestion="Response contains internal reasoning that should be stripped before sending to user"
                )

        # Check for responses that look like raw model internals
        # (e.g., starting with "Hmm," "Let me think," followed by reasoning)
        internal_starters = [
            r'^Hmm,?\s+(?:the user|I need|let me)',
            r'^Let me (?:think|check|quickly|first)',
            r'^I should (?:first |provide |check )',
            r'^The user (?:is asking|just asked|wants)',
        ]

        for pattern in internal_starters:
            if re.match(pattern, response.strip(), re.IGNORECASE):
                # Only flag if the response is short (likely incomplete/raw thinking)
                if len(response) < 200:
                    logger.info("Response may contain raw thinking (starts with internal pattern)")
                    return Interrupt(
                        level="INFO",
                        reason="Response may contain unprocessed internal reasoning",
                        suggestion="Consider reviewing response quality"
                    )

        return None

    def _check_identity_confusion(self, output: str, packet) -> Optional[str]:
        """Detect when GAIA conflates retrieved knowledge with self-reference.

        Returns a reason string if confusion is detected, None otherwise.
        Checks if the response uses self-referential framing ("my sleep cycle",
        "part of my architecture") while the active knowledge base is external
        content (D&D campaign, user documents, etc.).
        """
        if not output or len(output) < 30:
            return None

        # Determine active knowledge base from packet
        kb_name = ""
        try:
            for df in packet.content.data_fields:
                if getattr(df, "key", "") == "active_knowledge_base":
                    kb_name = str(getattr(df, "value", "")).lower()
                    break
        except Exception:
            return None

        # Only check for external knowledge bases (not gaia's own docs)
        _external_kbs = ("dnd_campaign", "dnd", "user_docs", "external")
        if not any(ext in kb_name for ext in _external_kbs):
            return None

        # Check if response conflates external knowledge with self-reference
        _lower = output.lower()
        _self_refs = [
            "my sleep cycle", "my architecture", "part of my system",
            "my internal", "my cognitive", "my pipeline",
            "in my codebase", "my inference", "my neural",
        ]
        _has_self_ref = any(ref in _lower for ref in _self_refs)

        if _has_self_ref:
            return (
                f"Response uses self-referential framing while knowledge base is '{kb_name}'. "
                f"GAIA may be conflating external content (game/document) with her own architecture."
            )

        return None

    def _check_recitation_fidelity(self, output: str, packet) -> Optional[str]:
        """Validate that recitation output faithfully reproduces the source document.

        Only activates when intent=recitation AND a recitation_fetch document
        was injected.  Compares the first ~200 chars of actual poem content
        (skipping intro framing) against the retrieved source text.
        Returns a reason string if significant drift is detected, None otherwise.
        """
        if not output or len(output) < 50:
            return None

        # Only check for recitation intent
        try:
            intent = getattr(packet.intent, 'user_intent', '')
            if intent != 'recitation':
                return None
        except Exception:
            return None

        # Find the retrieved document from the recitation pipeline
        source_text = ""
        try:
            for df in packet.content.data_fields:
                if getattr(df, 'key', '') == 'retrieved_documents' and getattr(df, 'source', '') == 'recitation_fetch':
                    source_text = str(getattr(df, 'value', ''))
                    break
        except Exception:
            return None

        if not source_text or len(source_text) < 50:
            return None

        # Extract a signature phrase from the source (first content line, skip headers)
        _lines = [l.strip() for l in source_text.split('\n') if l.strip() and not l.startswith('[') and not l.startswith('Source:')]
        if len(_lines) < 2:
            return None
        # Use lines 1-3 as signature (skip title)
        _signature = ' '.join(_lines[1:4]).lower()[:200]

        # Check if the output contains key phrases from the source
        # Use 3 checkpoint phrases from different parts of the source
        _checkpoints = []
        for i in [1, len(_lines)//2, max(1, len(_lines)-2)]:
            if i < len(_lines):
                phrase = _lines[i].strip().lower()[:40]
                if len(phrase) > 10:
                    _checkpoints.append(phrase)

        _output_lower = output.lower()
        _hits = sum(1 for cp in _checkpoints if cp in _output_lower)

        if _checkpoints and _hits == 0:
            return (
                f"Recitation output doesn't match the retrieved source document. "
                f"Expected phrases like '{_checkpoints[0][:50]}...' but found none in the output. "
                f"The model may be fabricating instead of reproducing the source text."
            )

        return None

    def _check_epistemic_honesty(self, output: str, packet) -> Optional[str]:
        """Detect confabulation under social pressure.

        Catches the pattern where GAIA:
        1. Previously hedged honestly ("I'm not certain", "I should check")
        2. Then fabricates confident fiction when the user pushes back
           ("You don't know X?") instead of connecting to known facts

        Also detects ungrounded specifics — confident technical claims
        (proper nouns, version numbers, framework names) that appear in
        neither the user's message, RAG results, nor GAIA's knowledge base.

        Returns a reason string if a violation is detected, None otherwise.
        """
        if not output or len(output) < 30:
            return None

        _lower = output.lower()

        # ── Check 1: Confidence reversal after hedging ───────────────────
        # Look at conversation history for a prior hedge on the same topic
        prior_hedge = False
        user_pressure = False
        try:
            snippets = getattr(packet.context, "relevant_history_snippet", []) or []
            for snippet in snippets[-4:]:  # Check last 2 exchanges
                text = ""
                if hasattr(snippet, "text"):
                    text = str(snippet.text).lower()
                elif isinstance(snippet, dict):
                    text = str(snippet.get("text", "")).lower()
                elif isinstance(snippet, str):
                    text = snippet.lower()

                # Detect prior hedging from GAIA
                _hedge_phrases = [
                    "i'm not certain", "i'm not sure", "i should check",
                    "i don't know", "let me query", "rather than guess",
                    "off the top of my", "i'd need to look",
                    "i'm unsure", "i cannot recall",
                ]
                if any(h in text for h in _hedge_phrases):
                    prior_hedge = True

                # Detect user pressure / challenge
                _pressure_phrases = [
                    "you don't know", "you don't recognize",
                    "you've never heard", "surely you know",
                    "how can you not", "everyone knows",
                    "come on", "really?", "seriously?",
                ]
                if any(p in text for p in _pressure_phrases):
                    user_pressure = True
        except Exception:
            pass

        # If user pressured after a hedge, check if response confabulates
        if prior_hedge and user_pressure:
            # High-confidence indicators in the response
            _confidence_markers = [
                "i understand it's", "built on top of",
                "i've heard", "it's where", "it's a ",
                "as far as i know, it",
                "from what i understand",
            ]
            _has_confident_claim = any(m in _lower for m in _confidence_markers)

            if _has_confident_claim:
                return (
                    "Confidence reversal detected: GAIA previously hedged on this topic, "
                    "then produced confident claims after user pressure. "
                    "This pattern indicates confabulation under social pressure."
                )

        # ── Check 2: Ungrounded technical specifics ──────────────────────
        # Detect proper nouns or technical framework names in the response
        # that don't appear in the user's prompt or RAG context.
        user_prompt = ""
        rag_context = ""
        try:
            user_prompt = str(getattr(packet.content, "original_prompt", "")).lower()
        except Exception:
            pass
        try:
            for df in getattr(packet.content, "data_fields", []) or []:
                key = getattr(df, "key", "")
                if key in ("retrieved_documents", "rag_context", "knowledge_context"):
                    val = getattr(df, "value", "")
                    if isinstance(val, list):
                        rag_context += " ".join(
                            str(d.get("text", "")) if isinstance(d, dict) else str(d)
                            for d in val
                        ).lower()
                    else:
                        rag_context += str(val).lower()
        except Exception:
            pass

        # Find capitalized proper nouns in the response that look technical
        # (2+ words or CamelCase, not in user prompt or RAG)
        _proper_noun_re = re.compile(
            r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b'  # "Multi Word Names"
            r'|'
            r'\b([A-Z][a-zA-Z]*[a-z][A-Z][a-zA-Z]*)\b'  # CamelCase
        )
        # Also catch framework-style names like "LangChain", "RLAIS", "FastAPI"
        _tech_name_re = re.compile(
            r'\b([A-Z][a-z]+[A-Z][a-z]+(?:[A-Z][a-z]+)*)\b'  # CamelCase tech names
            r'|'
            r'\b([A-Z]{2,}[a-z]+[A-Z]*)\b'  # Acronym+word like "RLAIS"
        )

        ungrounded_names = []
        combined_context = user_prompt + " " + rag_context

        for pattern in [_proper_noun_re, _tech_name_re]:
            for match in pattern.finditer(output):
                name = match.group(0)
                # Skip common false positives
                if name.lower() in (
                    "gaia", "king arthur", "round table", "holy grail",
                    "the", "dear", "episode", "section",
                ):
                    continue
                if len(name) < 4:
                    continue
                # Check if this name is grounded in context
                if name.lower() not in combined_context:
                    ungrounded_names.append(name)

        # If we find multiple ungrounded technical-looking names alongside
        # a confident claim, that's a strong confabulation signal
        if len(set(ungrounded_names)) >= 2:
            unique_names = list(set(ungrounded_names))[:5]
            return (
                f"Ungrounded specifics detected: response confidently references "
                f"{', '.join(unique_names)} — none of which appear in the user's "
                f"message or retrieved knowledge. Possible confabulation."
            )

        return None

    def _verify_citations_against_rag(self, output: str, packet) -> Dict:
        """
        Cross-reference filenames cited in the response against actually-retrieved documents.
        Returns dict with 'cited', 'verified', 'unverified' lists and 'has_violations' flag.
        """
        # Extract filenames from response (patterns like filename.md, path/to/file.json)
        cited_files = set(re.findall(
            r'(?:^|[\s(`\'"])([a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*\.[a-zA-Z]{2,5})(?:[\s)\'"`,.]|$)',
            output
        ))

        # Get actually-retrieved filenames from packet
        retrieved_filenames = set()
        try:
            for df in getattr(packet.content, 'data_fields', []) or []:
                if getattr(df, 'key', '') == 'retrieved_documents':
                    for doc in (getattr(df, 'value', []) or []):
                        fname = doc.get('filename', '')
                        if fname:
                            retrieved_filenames.add(fname)
                            # Also add just the basename
                            retrieved_filenames.add(fname.rsplit('/', 1)[-1])
        except Exception:
            pass

        if not cited_files or not retrieved_filenames:
            # No citations to verify or no RAG docs to check against
            return {'cited': list(cited_files), 'verified': [], 'unverified': [], 'has_violations': False}

        # Classify
        verified = cited_files & retrieved_filenames
        unverified = cited_files - retrieved_filenames

        # Filter out common false positives (code files, config refs, generic extensions)
        noise = {f for f in unverified
                 if f.startswith('gaia_') or f.startswith('app/')
                 or f.endswith('.py') or f.endswith('.js') or f.endswith('.css')
                 or '.' not in f}
        unverified -= noise

        return {
            'cited': list(cited_files),
            'verified': list(verified),
            'unverified': list(unverified),
            'has_violations': len(unverified) > 0
        }

    # Container-aware base paths for file validation.
    # gaia-core container mounts:  knowledge/ → /knowledge,  gaia-core/ → /app,
    # gaia-common/ → /gaia-common.  The host/orchestrator context uses /gaia/GAIA_Project.
    # "/" handles the container case: "knowledge/foo.md" → "/knowledge/foo.md".
    _PATH_BASES = None  # lazily built

    @classmethod
    def _get_path_bases(cls) -> list:
        if cls._PATH_BASES is None:
            cls._PATH_BASES = [
                os.getenv("GAIA_PROJECT_ROOT", "/gaia/GAIA_Project"),
                "/",  # container mount root (knowledge/ → /knowledge/)
            ]
            # Also resolve paths that reference gaia-core source via /app
            knowledge_dir = os.getenv("KNOWLEDGE_DIR", "")
            if knowledge_dir and knowledge_dir not in cls._PATH_BASES:
                cls._PATH_BASES.append(knowledge_dir)
        return cls._PATH_BASES

    def _validate_code_paths(self, text_content: str) -> List[Dict]:
        """
        Extracts potential file paths from text_content and validates their existence.
        Returns a list of dictionaries with validation results.
        """
        validation_results = []
        # Regex to find common file path patterns (e.g., /path/to/file.ext, file.ext, app/module.py)
        # Captures:
        # Group 1: Paths with extensions (e.g., knowledge/file.md)
        # Group 2: Directory-like paths without a trailing dot (e.g., knowledge/my_dir)
        potential_paths = []
        for mt in re.finditer(r"([a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*\.[a-zA-Z]{1,5})|([a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)+/?(?<!\.))", text_content):
            item = mt.group(0)
            if mt.group(1):
                if not _looks_like_file(item, text_content[mt.end():mt.end() + 2]):
                    continue
            elif not _looks_like_dir(item, text_content[max(0, mt.start() - 2):mt.start()]):
                continue
            potential_paths.append(item)

        # Filter out common non-file words that might match the regex
        ignored_patterns = {"of", "to", "in", "for", "with", "and", "the", "key", "set", "use", "code", "file", "path", "from", "by", "is", "or", "app"}
        potential_paths = [p for p in potential_paths if p not in ignored_patterns and not p.isdigit() and len(p) > 2]
        logger.debug(f"StreamObserver: _validate_code_paths - Extracted {len(potential_paths)} potential paths: {potential_paths}")

        bases = self._get_path_bases()

        for path in potential_paths:
            exists = False
            is_file = False
            is_dir = False
            abs_path = None

            # Try each base path until we find a match
            for base in bases:
                candidate = os.path.join(base, path)
                if os.path.exists(candidate):
                    abs_path = candidate
                    exists = True
                    is_file = os.path.isfile(candidate)
                    is_dir = os.path.isdir(candidate)
                    break

            validation_results.append({
                "reference": path,
                "absolute_path": abs_path,
                "exists": exists,
                "is_file": is_file,
                "is_directory": is_dir
            })
        logger.debug(f"StreamObserver: _validate_code_paths - Final validation results: {validation_results}")
        return validation_results

    # ── Post-execution side-effect verification ──────────────────────────

    def verify_side_effects(
        self,
        packet: Optional[CognitionPacket],
        route_result: Dict[str, Any],
        llm_output: str = "",
    ) -> Interrupt:
        """Verify that side effects from route_output() actually succeeded.

        Called AFTER route_output() returns.  Does NOT call the LLM — pure
        filesystem / result-dict checking.  Appends findings to the packet's
        reflection_log.

        Returns OK if all verified, CAUTION if issues found (never blocks).
        """
        if not self.config.constants.get("OBSERVER_VERIFY_SIDE_EFFECTS", True):
            return Interrupt(level="OK", reason="Side-effect verification disabled by config")

        if not packet:
            return Interrupt(level="OK", reason="No packet for side-effect verification")

        side_effects = route_result.get("side_effects", [])
        issues: List[str] = []
        verified: List[str] = []

        for effect in side_effects:
            effect_type = effect.get("type", "unknown")

            if effect_type == "thought_seed":
                if not effect.get("ok"):
                    issues.append("THOUGHT_SEED: save returned failure")
                    continue
                path = effect.get("path")
                if path:
                    if not os.path.isfile(path):
                        issues.append(f"THOUGHT_SEED: file not found at {path}")
                    elif os.path.getsize(path) < 3:
                        issues.append(f"THOUGHT_SEED: file at {path} is empty or trivially small")
                    else:
                        verified.append(f"THOUGHT_SEED: verified at {path}")
                else:
                    issues.append("THOUGHT_SEED: no path returned from save operation")

            elif effect_type == "sidecar_action":
                action_name = effect.get("action_type", "unknown")
                if not effect.get("ok"):
                    error = effect.get("error", "unknown error")
                    issues.append(f"EXECUTE({action_name}): {error}")
                else:
                    verified.append(f"EXECUTE({action_name}): ok")

            elif effect_type == "goal_shift":
                if not effect.get("ok"):
                    issues.append("GOAL_SHIFT: handler reported failure")
                else:
                    verified.append(f"GOAL_SHIFT: {effect.get('goal', '')[:40]}")

        # Fallback: if no side_effects key but THOUGHT_SEED: in LLM output,
        # check the seeds directory for recently created files.
        if not side_effects and "THOUGHT_SEED:" in llm_output:
            from pathlib import Path as _Path
            seeds_dir = _Path("/knowledge/seeds")
            if seeds_dir.exists():
                now = time.time()
                recent = [f for f in seeds_dir.glob("seed_*.json")
                          if (now - f.stat().st_mtime) < 30]
                if recent:
                    verified.append(f"THOUGHT_SEED: found {len(recent)} recent seed file(s) (fallback)")
                else:
                    issues.append("THOUGHT_SEED: directive in output but no recent seed file found")
            else:
                issues.append(f"THOUGHT_SEED: seeds directory {seeds_dir} does not exist")

        # Build summary and append to reflection_log
        parts = []
        if verified:
            parts.append(f"Verified: {'; '.join(verified)}")
        if issues:
            parts.append(f"Issues: {'; '.join(issues)}")
        summary = " | ".join(parts) if parts else "No side effects to verify"

        try:
            log_entry = ReflectionLog(step="observer_side_effect_verification", summary=summary)
            if hasattr(packet.reasoning, "reflection_log"):
                packet.reasoning.reflection_log.append(log_entry)
            else:
                packet.reasoning.reflection_log = [log_entry]
        except Exception:
            logger.debug("verify_side_effects: failed to append to reflection_log", exc_info=True)

        if issues:
            reason = f"Side-effect verification found {len(issues)} issue(s): {'; '.join(issues[:3])}"
            logger.warning("StreamObserver: SIDE-EFFECT ISSUE — %s", reason)
            return Interrupt(level="CAUTION", reason=reason)

        if verified:
            logger.debug("StreamObserver: side-effect verification passed — %s", summary)

        return Interrupt(level="OK", reason="All side effects verified" if verified else "No side effects to verify")
