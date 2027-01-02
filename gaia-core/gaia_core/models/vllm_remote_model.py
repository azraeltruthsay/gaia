"""
Remote vLLM model backend for GAIA.

HTTP client for a standalone vLLM OpenAI-compatible API server (gaia-prime).
Replaces in-process VLLMChatModel when PRIME_ENDPOINT is set, allowing
gaia-core to offload GPU inference to a separate container.

Environment:
    PRIME_ENDPOINT: Base URL of the vLLM server (e.g. http://gaia-prime-candidate:7777)
    PRIME_MODEL:    Model name registered in the vLLM server (default: /models/Qwen3.5-4B-Abliterated-merged)
"""

import logging
import os
import re
import threading
import time
from contextlib import closing, contextmanager
from typing import Any, Dict, Generator, List, Optional

from gaia_core.models.turn_context import turn_ids

import requests

logger = logging.getLogger("GAIA.VLLMRemote")

# Adapter names already reported missing (warned once per process).
_UNKNOWN = object()  # an engine state that could not be read
_MISSING_ADAPTERS_WARNED: set = set()

# Background work never wakes her (gi-2d8e35): the missed-message sweep asked
# Prime every 30 min through the night, the 503 "self-healing" posted
# /gpu/wake, and at 22:04 PST on 2026-12-07 it moved her parked -> awake.
_BACKGROUND = threading.local()


@contextmanager
def no_wake():
    """Calls in this scope (this thread) fail fast when the model isn't
    loaded, instead of asking the orchestrator to wake her."""
    prev = getattr(_BACKGROUND, "on", False)
    _BACKGROUND.on = True
    try:
        yield
    finally:
        _BACKGROUND.on = prev


def waking_allowed() -> bool:
    return not getattr(_BACKGROUND, "on", False)


def _stopped(payload: dict) -> bool:
    """The turn this request serves was stopped (!abort, yj81.1)."""
    try:
        from gaia_core.models.turn_context import aborted
        sid = payload.get("session_id")
        return aborted(sid if sid else None)
    except Exception:
        return False


def _stopped_reply() -> dict:
    return {"choices": [{"index": 0, "text": "", "finish_reason": "abort",
                         "message": {"role": "assistant", "content": ""}}]}


class VLLMRemoteModel:
    """
    HTTP client for a remote vLLM OpenAI-compatible API server.

    Provides the same public interface as VLLMChatModel (create_completion,
    create_chat_completion, shutdown) so it can be used as a drop-in
    replacement in the model pool.
    """

    def __init__(self, model_config: dict, global_config=None, **kwargs):
        # Resolve endpoint: config dict → env var → default
        self.endpoint = (
            model_config.get("endpoint")
            or os.getenv("PRIME_ENDPOINT")
            or "http://gaia-prime-candidate:7777"
        )
        self.endpoint = self.endpoint.rstrip("/")

        # Model name as registered by vLLM (appears in /v1/models)
        self.model_name = (
            model_config.get("path")
            or model_config.get("model")
            or os.getenv("PRIME_MODEL")
            or self._registry_prime_path()
        )

        self.timeout = int(model_config.get("timeout", 300))

        # Context window size for auto-clamping max_tokens (see the property)
        self._gpu_ctx_seen = (0.0, None)
        self.max_model_len = int(
            model_config.get("max_model_len")
            or model_config.get("context_length")
            or os.getenv("VLLM_MAX_MODEL_LEN", "8192")
        )

        # LoRA support
        self._lora_config = model_config.get("lora_config") or {}
        self._active_adapter: Optional[str] = None
        # Adapters we've POSTed to /adapter/load on the gaia-managed engine.
        # Skips redundant load calls on subsequent activations of the same
        # adapter within a process lifetime.
        self._loaded_adapters_remote: set = set()
        # 995m.3: the adapter this thread's requests name ("adapter" in the
        # payload); the engine runs each on its own, beside others' requests.
        self._request_adapter = threading.local()
        # Engine kind — probed lazily on first adapter operation. 'gaia' means
        # the managed engine (requires /adapter/load + /adapter/set); 'vllm'
        # means real vLLM (LoRA name in payload model field is sufficient).
        self._engine_kind: Optional[str] = None

        # Stats
        self._request_count = 0
        self._total_tokens = 0

        # Session for connection pooling, sized for concurrent calls (qk47)
        self._session = self._make_session(model_config)

        logger.info(
            "VLLMRemoteModel initialised: endpoint=%s model=%s",
            self.endpoint,
            self.model_name,
        )

    # qk47: requests' default pool keeps 10 connections per host. Prime's slots
    # (3 on the GPU) plus the turns and sleep tasks queued behind them overflow
    # it, and urllib3 discards the extras ("Connection pool is full").
    _DEFAULT_SLOTS = 3

    @classmethod
    def http_pool_size(cls, model_config: dict) -> int:
        """Connections kept per host: config "http_pool_size", env
        VLLM_HTTP_POOL_SIZE, else four per engine slot plus a few spare."""
        explicit = model_config.get("http_pool_size") or os.getenv("VLLM_HTTP_POOL_SIZE")
        if explicit:
            try:
                return max(1, int(explicit))
            except (TypeError, ValueError):
                logger.warning("VLLMRemoteModel: bad http_pool_size %r, using the default", explicit)
        try:
            slots = max(1, int(model_config.get("slots") or cls._DEFAULT_SLOTS))
        except (TypeError, ValueError):
            slots = cls._DEFAULT_SLOTS
        return slots * 4 + 4

    @classmethod
    def _make_session(cls, model_config: dict) -> requests.Session:
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        size = cls.http_pool_size(model_config)
        # Retries only for GETs (health, status, slots): never a connect retry,
        # which urllib3 applies to any method, and never a POST, which _post
        # already retries with its own wake logic.
        retry = Retry(total=2, connect=0, read=1, status=2, backoff_factor=0.2,
                      status_forcelist=(502, 504), allowed_methods=frozenset({"GET"}),
                      raise_on_status=False)
        adapter = HTTPAdapter(pool_connections=size, pool_maxsize=size, max_retries=retry)
        session = requests.Session()
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    @staticmethod
    def _registry_prime_path() -> str:
        """Resolve prime model path from Config singleton MODEL_REGISTRY."""
        try:
            from gaia_common.config import Config
            return Config.get_instance().model_path("prime", "merged") or "/models/Qwen3.5-4B-Abliterated-merged"
        except Exception:
            return "/models/Qwen3.5-4B-Abliterated-merged"

    # ── Token clamping ────────────────────────────────────────────────────────

    def _estimate_prompt_tokens(self, text_or_messages) -> int:
        """Rough token estimate (~3.5 chars/token for English, use 3 to overestimate).

        Multimodal content (list of {type,text|image|image_url} parts) is
        accounted for: text parts via length, images at 256 soft tokens each
        (Gemma 4's per-image expansion).
        """
        if isinstance(text_or_messages, str):
            return len(text_or_messages) // 3 + 4
        total = 0
        for m in text_or_messages:
            content = m.get("content", "")
            if isinstance(content, str):
                total += len(content) // 3
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type", "")
                    if ptype == "text":
                        total += len(part.get("text", "")) // 3
                    elif ptype in ("image", "image_url"):
                        total += 256
            total += 4  # per-message role overhead
        return total

    # The system message keeps at least this much when the prompt is trimmed:
    # identity and rules lead it; retrieved documents come at its end.
    SYSTEM_FLOOR_CHARS = 6000
    TRUNCATED = "\n[...truncated to fit context window]"

    def _truncate_messages_to_fit(self, messages: list, reserved_output: int = 256) -> list:
        """Trim the prompt to fit the model's context window, last things first.

        1. The end of the system message (retrieved documents) down to a floor.
        2. The oldest conversation turns.
        3. Other system notes between (session recall, the project record).
        4. The system message below the floor.
        The last message (the turn being answered) is always kept. Until
        2026-12-09 it dropped every message between the first and the last
        before touching the system message: two retrieved documents of hers
        pushed out the whole conversation and the project record, and she
        made up what wasn't there (l474).
        """
        budget = self.max_model_len - reserved_output
        est = self._estimate_prompt_tokens(messages)
        if est <= budget:
            return messages

        logger.warning(
            "Prompt (%d est. tokens) exceeds context budget (%d) — truncating messages",
            est, budget,
        )
        messages = [dict(m) for m in messages]
        has_system = bool(messages) and messages[0].get("role") == "system" and isinstance(
            messages[0].get("content"), str)

        def over() -> int:
            return self._estimate_prompt_tokens(messages) - budget

        def trim_system(floor: int) -> None:
            content = messages[0]["content"]
            keep = max(floor, len(content) - (over() * 3 + len(self.TRUNCATED) + 30))
            if keep < len(content):
                messages[0]["content"] = content[:keep] + self.TRUNCATED
                logger.warning("Truncated system message from %d to %d chars", len(content), keep)

        if has_system:
            trim_system(min(len(messages[0]["content"]), self.SYSTEM_FLOOR_CHARS))
        for system_notes in (False, True):
            i = 1
            while over() > 0 and i < len(messages) - 1:
                if (messages[i].get("role") == "system") == system_notes:
                    messages.pop(i)
                else:
                    i += 1
        if over() > 0 and has_system:
            trim_system(200)
        return messages

    def _clamp_max_tokens(self, max_tokens: int, estimated_prompt: int) -> int:
        """Clamp max_tokens to fit within context window. Returns clamped value."""
        available = self.max_model_len - estimated_prompt
        if available <= 0:
            logger.warning(
                "Estimated prompt (%d tokens) fills context window (%d) — forcing max_tokens=1",
                estimated_prompt, self.max_model_len,
            )
            return 1
        if max_tokens > available:
            clamped = max(1, available - 32)  # small safety margin
            logger.warning(
                "Clamping max_tokens %d → %d (est. prompt: %d, context: %d)",
                max_tokens, clamped, estimated_prompt, self.max_model_len,
            )
            return clamped
        return max_tokens

    # ── Public interface (matches VLLMChatModel) ─────────────────────────────

    def create_completion(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: Optional[List[str]] = None,
        stream: bool = False,
        **kwargs,
    ) -> Dict[str, Any] | Generator[Dict[str, Any], None, None]:
        """Text completion via POST /v1/completions."""
        self._request_count += 1
        max_tokens = self._clamp_max_tokens(max_tokens, self._estimate_prompt_tokens(prompt))
        payload = {
            "model": self._resolve_model_field(),
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        self._name_adapter(payload)
        if stop:
            payload["stop"] = stop

        if stream:
            return self._stream_completions(payload)

        start = time.time()
        resp = self._post("/v1/completions", payload)
        duration = time.time() - start

        text = resp["choices"][0].get("text", "")
        self._log_usage(resp, duration)

        return {
            "choices": [{"text": text}],
        }

    # vLLM-specific keys that are forwarded from kwargs into the API payload.
    _VLLM_EXTRA_KEYS = frozenset({
        "guided_json", "guided_regex", "guided_choice",
        "guided_grammar", "guided_decoding_backend",
        "response_format", "stop", "chat_template_kwargs",
        "skip_prefix",  # GAIA Engine: skip KV prefix/awareness/clock injection
        "continuity",   # GAIA Engine: this is the conversation's turn (gqqd)
        "include_stop_str_in_output",
    })

    # ecnc: an automatic stop at "</tool_call>" (on turns whose system
    # prompt teaches the syntax) was tried and removed: deliberation teaches
    # it on every turn, and on tool-free intents main.py suppresses the call
    # and keeps the text Core writes AFTER it — the stop left those replies
    # empty ("What is the current date?" → "[Core]"). main.py already drops
    # whatever follows an executed call. Callers that know their turn will
    # execute a tool can pass stop=["</tool_call>"] with
    # include_stop_str_in_output=True (the GAIA Engine honours both).

    def create_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stream: bool = False,
        **kwargs,
    ) -> Dict[str, Any] | Generator[Dict[str, Any], None, None]:
        """Chat completion via POST /v1/chat/completions.

        Extra kwargs matching ``_VLLM_EXTRA_KEYS`` are forwarded into the
        request payload, enabling vLLM features like guided decoding::

            model.create_chat_completion(
                messages=msgs,
                guided_json={"type": "object", ...},
            )
        """
        self._request_count += 1
        clean_messages = self._sanitize_messages(messages)
        clean_messages = self._truncate_messages_to_fit(clean_messages, max_tokens)
        max_tokens = self._clamp_max_tokens(max_tokens, self._estimate_prompt_tokens(clean_messages))

        payload = {
            "model": self._resolve_model_field(),
            "messages": clean_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        self._name_adapter(payload)

        payload.update(turn_ids())

        # Forward vLLM-specific params (guided decoding, stop, etc.)
        for key in self._VLLM_EXTRA_KEYS:
            if key in kwargs:
                payload[key] = kwargs[key]

        # Thinking mode: Qwen3 needs explicit disable to avoid <think> bloat.
        # Gemma 4 does NOT support think suppression — leave thinking enabled.
        # Callers can override by passing chat_template_kwargs explicitly.
        if "chat_template_kwargs" not in payload:
            payload["chat_template_kwargs"] = {"enable_thinking": True}

        if stream:
            return self._logged_stream(self._stream_chat(payload))

        start = time.time()
        resp = self._post("/v1/chat/completions", payload)
        duration = time.time() - start

        content = resp["choices"][0]["message"]["content"]
        # Gemma 4's native thought channel, split off by the engine (h1ok).
        reasoning = resp["choices"][0]["message"].get("reasoning_content")
        self._log_usage(resp, duration)
        self._log_whole(content, reasoning, duration,
                        (resp.get("usage") or {}).get("completion_tokens"))

        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": content,
                    **({"reasoning_content": reasoning} if reasoning is not None else {}),
                },
                "finish_reason": resp["choices"][0].get("finish_reason", "stop"),
            }],
            "model": self.model_name,
            "provider": "vllm_remote",
        }

    # ── Context window (23st) ─────────────────────────────────────────────────
    # Core's engine holds 16384 tokens on the CPU and 8192 on the GPU (gear 1),
    # but the configured window was the CPU's whatever the gear: a prompt in
    # between wasn't trimmed and would overflow the GPU engine.
    @property
    def max_model_len(self) -> int:
        configured = self._max_model_len
        gpu_ctx = int(os.getenv("GGUF_CTX_SIZE_GPU", "0") or 0)
        if not gpu_ctx or ":8092" not in (getattr(self, "endpoint", "") or ""):
            return configured
        at, on_gpu = self._gpu_ctx_seen
        if time.time() - at > 30:
            try:
                r = self._session.get(f"{self.endpoint}/health", timeout=2)
                on_gpu = bool(r.json().get("has_gpu"))
            except Exception:
                on_gpu = None
            self._gpu_ctx_seen = (time.time(), on_gpu)
        return min(configured, gpu_ctx) if on_gpu else configured

    @max_model_len.setter
    def max_model_len(self, value: int) -> None:
        self._max_model_len = int(value)

    # ── Mission Control's live generation view ──────────────────────────────
    # Every call to Core or Prime passes here, streamed or not. The view read
    # /logs/generation_stream.jsonl, written only by the model pool's forward
    # path and ExternalVoice; turns stopped going through either and it fell
    # silent on 2026-11-04. Those two skip a model that logs itself.
    logs_generation = True

    def _gen_role(self) -> str:
        where = f"{self.endpoint} {self.model_name}".lower()
        return "prime" if "prime" in where else "core"

    _label_cache: Dict[str, Any] = {}
    _LABEL_TTL_S = 60.0

    def _gen_label(self) -> str:
        """The weights the engine is running ("Gemma4-12B-GAIA-Core-v2-Q6_K"),
        read from the engines by self_model, not the request's model field: that
        still said Gemma4-E4B-GAIA-Core-v1 (config) with the 12B running."""
        role = self._gen_role()
        hit = self._label_cache.get(role)
        if hit and time.time() - hit[1] < self._LABEL_TTL_S:
            return hit[0]
        label = str(self.model_name)
        try:
            from gaia_common.utils.self_model import minds
            weights = (minds().get(role.capitalize()) or {}).get("weights") or ""
            if weights:
                label = re.sub(r"\.gguf$", "", weights.rsplit("/", 1)[-1])
        except Exception:
            logger.debug("generation label: engines unreadable, using %s", label, exc_info=True)
        self._label_cache[role] = (label, time.time())
        return label

    @staticmethod
    def _gen_logger():
        try:
            from gaia_core.utils.generation_stream_logger import get_logger
            return get_logger()
        except Exception:
            return None

    def _log_whole(self, content, reasoning, duration: float, tokens=None) -> None:
        log = self._gen_logger()
        if log is None:
            return
        try:
            gen_id = log.start_generation(self._gen_label(), self._gen_role(), "reply")
            if reasoning:
                log.log_token(gen_id, f"<think>{reasoning}</think>")
            log.log_token(gen_id, content or "")
            log.end_generation(gen_id, tokens=tokens, elapsed_ms=int(duration * 1000))
        except Exception:
            logger.debug("generation log failed (non-fatal)", exc_info=True)

    def _logged_stream(self, chunks):
        log = self._gen_logger()
        if log is None:
            yield from chunks
            return
        gen_id = None
        try:
            gen_id = log.start_generation(self._gen_label(), self._gen_role(), "stream")
        except Exception:
            log = None
        try:
            for chunk in chunks:
                if log is not None:
                    try:
                        text = chunk["choices"][0].get("delta", {}).get("content")
                        if text:
                            log.log_token(gen_id, text)
                    except Exception:
                        pass
                yield chunk
        finally:
            if log is not None:
                try:
                    log.end_generation(gen_id)
                except Exception:
                    pass

    # ── LoRA adapter support ─────────────────────────────────────────────────

    # Standard tier locations under /models/lora_adapters/. Probed in order
    # when resolving an adapter name to a filesystem path.
    _ADAPTER_TIER_ROOTS = (
        "/models/lora_adapters/tier1_global",
        "/models/lora_adapters/tier2_personal",
        "/models/lora_adapters/tier3_session",
        "/models/lora_adapters",
    )

    def _detect_engine_kind(self) -> str:
        """Probe /health to determine whether we're talking to the gaia-managed
        engine or a real vLLM server. Cached after first successful probe.
        """
        if self._engine_kind is not None:
            return self._engine_kind
        try:
            r = self._session.get(f"{self.endpoint}/health", timeout=5)
            if r.status_code == 200:
                data = r.json() if r.content else {}
                # gaia-managed engine identifies itself with engine: "gaia" or
                # engine: "gaia-managed" in /health.
                eng = (data.get("engine") or "").lower()
                if eng.startswith("gaia"):
                    self._engine_kind = "gaia"
                    return "gaia"
        except Exception as e:
            logger.debug("Engine kind probe failed (%s); assuming vllm", e)
        self._engine_kind = "vllm"
        return "vllm"

    def _resolve_adapter_path(self, adapter_name: str) -> Optional[str]:
        """Find an adapter on disk by name, probing standard tier dirs."""
        for root in self._ADAPTER_TIER_ROOTS:
            candidate = os.path.join(root, adapter_name)
            if os.path.isdir(candidate):
                return candidate
        return None

    def set_active_adapter(self, adapter_name: Optional[str]):
        """Select a LoRA adapter by name. Pass None to use the base model.

        For gaia-managed engine: ensures the adapter is loaded server-side
        (POST /adapter/load) and activates it (POST /adapter/set). Loads are
        cached so repeated activations of the same adapter only POST /set.

        For real vLLM: stores the name; create_chat_completion uses it as the
        model field in the payload (vLLM's normal LoRA selection mechanism).
        """
        kind = self._detect_engine_kind()

        # Real vLLM — original behavior, name in model field
        if kind == "vllm":
            self._active_adapter = adapter_name
            logger.info("VLLMRemoteModel(vllm): active adapter set to %s", adapter_name)
            return

        # gaia-managed engine — call /adapter/load + /adapter/set
        if adapter_name is None:
            # Deactivate
            try:
                self._session.post(f"{self.endpoint}/adapter/set",
                                   json={"name": None}, timeout=10)
            except Exception:
                logger.debug("adapter/set None failed", exc_info=True)
            self._active_adapter = None
            logger.info("VLLMRemoteModel(gaia): adapter cleared")
            return

        if not self._ensure_loaded(adapter_name):
            self._active_adapter = None
            return

        # Activate
        try:
            r = self._session.post(
                f"{self.endpoint}/adapter/set",
                json={"name": adapter_name},
                timeout=10,
            )
            if r.status_code == 200:
                self._active_adapter = adapter_name
                logger.info("VLLMRemoteModel(gaia): active adapter set to %s", adapter_name)
            else:
                logger.warning("VLLMRemoteModel(gaia): /adapter/set HTTP %d", r.status_code)
                self._active_adapter = None
        except Exception as e:
            logger.warning("VLLMRemoteModel(gaia): /adapter/set error: %s", e)
            self._active_adapter = None

    def _ensure_loaded(self, adapter_name: str) -> bool:
        """The gaia engine has this adapter loaded (POST /adapter/load once per
        name in this process). False when it can't be found or loaded."""
        if adapter_name not in self._loaded_adapters_remote:
            adapter_path = self._resolve_adapter_path(adapter_name)
            if adapter_path is None:
                # Said once per name: Core v2 has no core_thinking_v1, and
                # the warning ran 150-500 times a day (gi-737854).
                log = logger.debug if adapter_name in _MISSING_ADAPTERS_WARNED else logger.warning
                _MISSING_ADAPTERS_WARNED.add(adapter_name)
                log(
                    "VLLMRemoteModel(gaia): adapter '%s' not found under tier roots; "
                    "skipping load. Generation will use base model.",
                    adapter_name,
                )
                return False
            try:
                r = self._session.post(
                    f"{self.endpoint}/adapter/load",
                    json={"name": adapter_name, "path": adapter_path},
                    timeout=120,  # PEFT load can take a while
                )
                resp = r.json() if r.content else {}
                if r.status_code == 200 and resp.get("ok"):
                    self._loaded_adapters_remote.add(adapter_name)
                    logger.info(
                        "VLLMRemoteModel(gaia): adapter '%s' loaded from %s (vram=%s)",
                        adapter_name, adapter_path, resp.get("vram_mb"),
                    )
                else:
                    logger.warning(
                        "VLLMRemoteModel(gaia): /adapter/load failed for '%s': %s",
                        adapter_name, resp,
                    )
                    return False
            except Exception as e:
                logger.warning("VLLMRemoteModel(gaia): /adapter/load error: %s", e)
                return False

        return True

    def _engine_active_adapter(self):
        """The adapter the gaia engine has active now (None = base model),
        or _UNKNOWN when it can't be read."""
        try:
            r = self._session.get(f"{self.endpoint}/adapter/status", timeout=10)
            if r.status_code == 200:
                return (r.json() or {}).get("active")
        except Exception:
            logger.debug("adapter/status failed", exc_info=True)
        return _UNKNOWN

    def create_chat_completion_with_adapter(
        self,
        adapter_name: str,
        messages: List[Dict[str, Any]],
        **kwargs,
    ) -> Dict[str, Any] | Generator[Dict[str, Any], None, None]:
        """One-shot chat completion using a specific LoRA adapter.

        Return type matches create_chat_completion's -- a caller passing
        stream=True via **kwargs gets a Generator back despite this
        method's "one-shot" docstring; narrowing the annotation to just
        Dict[str, Any] would have hidden that real possibility rather
        than fixing it (o9dh/saq3).
        """
        if kwargs.get("stream"):
            # A generator's body runs after this returns, so the adapter must
            # go on when reading starts and off when it ends. Until 2026-12-14
            # it was put back before the first token.
            return self._stream_with_adapter(adapter_name, messages, kwargs)
        with self._adapter_on(adapter_name):
            return self.create_chat_completion(messages=messages, **kwargs)

    def _stream_with_adapter(self, adapter_name, messages, kwargs):
        with self._adapter_on(adapter_name), \
                closing(self.create_chat_completion(messages=messages, **kwargs)) as chunks:
            yield from chunks

    @contextmanager
    def _adapter_on(self, adapter_name: str):
        if self._detect_engine_kind() == "gaia":
            # 995m.3: the request names its adapter, and the engine runs it on
            # that one beside other clients' requests; the shared setting is
            # left alone. (Switching it took CodeMind's adapter away when
            # another client changed it, 2026-12-17.)
            name = adapter_name if adapter_name and self._ensure_loaded(adapter_name) else None
            tl = self.__dict__.setdefault("_request_adapter", threading.local())
            before = getattr(tl, "name", _UNKNOWN)
            tl.name = name
            try:
                yield
            finally:
                if before is _UNKNOWN:
                    del tl.name
                else:
                    tl.name = before
            return
        prev = self._active_adapter
        # The engine's adapter is one setting every client shares: what was
        # active there is what gets put back, not what this client last set.
        # Restoring our own view (usually None) took a practice run's
        # thinking adapter away mid-run (rpii, 2026-12-12).
        if self._detect_engine_kind() == "gaia":
            engine_prev = self._engine_active_adapter()
            if engine_prev is not _UNKNOWN:
                prev = engine_prev
                if prev:  # active there, so loaded there: put back with /set alone
                    self._loaded_adapters_remote.add(prev)
        try:
            self.set_active_adapter(adapter_name)
            yield
        finally:
            # Restore previous adapter state. For gaia-managed engine this
            # means re-issuing /adapter/set; for vLLM it's just a name swap.
            if self._engine_kind == "gaia":
                # Only re-set if previous was different to avoid an extra HTTP call
                if prev != adapter_name:
                    self.set_active_adapter(prev)
            else:
                self._active_adapter = prev

    def _name_adapter(self, payload: dict) -> None:
        """Inside _adapter_on on a gaia engine: the request names its adapter."""
        name = getattr(getattr(self, "_request_adapter", None), "name", _UNKNOWN)
        if name is not _UNKNOWN:
            payload["adapter"] = name

    def adapter_held(self, adapter_name: str) -> bool:
        """Whether the engine has this adapter on now. True when it can't say.
        A request that names its adapter (995m.3) always has it."""
        if getattr(getattr(self, "_request_adapter", None), "name", _UNKNOWN) == adapter_name:
            return True
        active = self._engine_active_adapter() if self._detect_engine_kind() == "gaia" else self._active_adapter
        return active is _UNKNOWN or active == adapter_name

    # ── KV Cache Slot API ──────────────────────────────────────────────────

    def save_kv_cache(self, filename: str, slot_id: int = 0) -> bool:
        """Save KV cache state via llama-server slot API. Non-fatal on failure."""
        try:
            url = f"{self.endpoint}/slots/{slot_id}?action=save"
            r = self._session.post(url, json={"filename": filename}, timeout=30)
            if r.status_code == 200:
                logger.info("KV cache saved: slot=%d filename=%s", slot_id, filename)
                return True
            logger.warning("KV cache save failed (HTTP %d): %s", r.status_code, r.text[:200])
            return False
        except Exception as exc:
            logger.warning("KV cache save error: %s", exc)
            return False

    def restore_kv_cache(self, filename: str, slot_id: int = 0) -> bool:
        """Restore KV cache state via llama-server slot API. Non-fatal on failure."""
        try:
            url = f"{self.endpoint}/slots/{slot_id}?action=restore"
            r = self._session.post(url, json={"filename": filename}, timeout=30)
            if r.status_code == 200:
                logger.info("KV cache restored: slot=%d filename=%s", slot_id, filename)
                return True
            logger.warning("KV cache restore failed (HTTP %d): %s", r.status_code, r.text[:200])
            return False
        except Exception as exc:
            logger.warning("KV cache restore error: %s", exc)
            return False

    @property
    def supports_kv_cache(self) -> bool:
        """Check if the remote server supports the slot save/restore API."""
        try:
            r = self._session.get(f"{self.endpoint}/slots", timeout=10)
            return r.status_code == 200
        except Exception:
            return False

    # ── KV Cache Pressure API ─────────────────────────────────────────────

    def get_slot_info(self, slot_id: int = 0) -> Optional[Dict[str, Any]]:
        """Query llama-server /slots endpoint for a specific slot's state.

        Returns the slot dict with keys like n_ctx, n_past, or None on failure.
        """
        try:
            r = self._session.get(f"{self.endpoint}/slots", timeout=10)
            if r.status_code != 200:
                return None
            slots = r.json()
            if isinstance(slots, list):
                for slot in slots:
                    if slot.get("id") == slot_id:
                        return slot
                # If slot_id not found but slots exist, return first
                return slots[0] if slots else None
            return slots if isinstance(slots, dict) else None
        except Exception as exc:
            logger.debug("get_slot_info failed: %s", exc)
            return None

    def erase_slot(self, slot_id: int = 0) -> bool:
        """Erase (clear) a KV cache slot via POST /slots/{id}?action=erase."""
        try:
            url = f"{self.endpoint}/slots/{slot_id}?action=erase"
            r = self._session.post(url, json={}, timeout=30)
            if r.status_code == 200:
                logger.info("KV cache slot %d erased", slot_id)
                return True
            logger.warning("KV cache erase failed (HTTP %d): %s", r.status_code, r.text[:200])
            return False
        except Exception as exc:
            logger.warning("KV cache erase error: %s", exc)
            return False

    def get_cache_pressure(self, slot_id: int = 0) -> float:
        """Return KV cache pressure as n_past / n_ctx ratio (0.0-1.0).

        Returns -1.0 if slot info is unavailable.
        """
        slot = self.get_slot_info(slot_id)
        if slot is None:
            return -1.0
        n_ctx = slot.get("n_ctx", 0)
        n_past = slot.get("n_past", 0)
        if n_ctx <= 0:
            return -1.0
        return min(n_past / n_ctx, 1.0)

    # ── Health / lifecycle ───────────────────────────────────────────────────

    def health_check(self) -> bool:
        """Return True if the remote vLLM server is reachable."""
        try:
            r = self._session.get(
                f"{self.endpoint}/health", timeout=10
            )
            return r.status_code == 200
        except Exception as exc:
            logger.warning("VLLMRemoteModel health_check failed: %s", exc)
            return False

    def shutdown(self):
        """No-op — server lifecycle is managed externally (Docker)."""
        try:
            self._session.close()
        except Exception as _close_exc:
            logger.debug("VLLMRemoteModel: session close failed: %s", _close_exc)

    # ── Self-Healing ──────────────────────────────────────────────────────────

    _training_cache: tuple = (0.0, False)

    def _training_holds_gpu(self) -> bool:
        """Whether GAIA is in meditation (training owns the GPU). Cached 15 s;
        False if the orchestrator can't be asked."""
        import os
        now = time.time()
        when, value = VLLMRemoteModel._training_cache
        if now - when < 15:
            return value
        orchestrator = os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410")
        try:
            state = requests.get(f"{orchestrator}/lifecycle/state", timeout=3).json().get("state")
            value = str(state).lower() == "meditation"
        except Exception:
            value = False
        VLLMRemoteModel._training_cache = (now, value)
        return value

    def _while_training(self, path: str, payload: dict) -> dict:
        """Prime's call while training holds the GPU: Core on the CPU answers a
        plain chat completion; anything else (an adapter of Prime's, another
        endpoint) is refused so its caller skips the turn."""
        import os
        if self._active_adapter or not path.endswith("/chat/completions"):
            raise RuntimeError("Prime unavailable: training holds the GPU (skipping this turn)")
        core = os.environ.get("CORE_CPU_ENDPOINT", "http://localhost:8092").rstrip("/")
        body = dict(payload)
        body.pop("model", None)
        logger.info("Prime is unavailable while GAIA trains: Core on the CPU answers this call")
        r = self._session.post(f"{core}{path}", json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _request_prime_load(self) -> None:
        """Ask orchestrator to wake Prime when it's unreachable.

        This is GAIA healing herself — Core detects Prime is down and
        presses the orchestrator button to fix it. Glass stays on.
        Never during training (6fez): nothing pre-empts it.
        """
        import os
        if self._training_holds_gpu():
            logger.info("Self-healing: Prime not woken — training holds the GPU")
            return
        if os.environ.get("GAIA_IS_CANDIDATE"):
            # A candidate stopping in a chaos drill woke production this way
            # (2026-11-18): its shutdown checkpoint hit its standby engine.
            return
        orchestrator = os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410")
        try:
            resp = requests.post(
                f"{orchestrator}/gpu/wake",
                json={"reason": "core_self_healing:prime_unreachable"},
                timeout=10,
            )
            if resp.status_code == 200:
                logger.info("Self-healing: requested orchestrator to wake Prime")
            else:
                logger.debug("Self-healing: orchestrator returned %d", resp.status_code)
        except Exception as e:
            logger.debug("Self-healing: could not reach orchestrator: %s", e)

    # ── Internals ────────────────────────────────────────────────────────────

    def _resolve_model_field(self) -> str:
        """Return the model field for the request.

        When a LoRA adapter is active, vLLM expects the adapter name in the
        ``model`` field of the request payload.
        """
        if self._active_adapter:
            return self._active_adapter
        return self.model_name

    # Retry configuration for transient failures
    _MAX_RETRIES = 3
    _RETRY_BASE_DELAY = 1.5  # seconds; delays: 1.5s, 3.0s

    def _post(self, path: str, payload: dict, _allow_clamp_retry: bool = True) -> dict:
        if _stopped(payload):
            return _stopped_reply()
        url = f"{self.endpoint}{path}"
        # u4az: a per-request trace line; DEBUG, so it stays out of her log digest.
        if logger.isEnabledFor(logging.DEBUG):
            import json as _json
            logger.debug("vLLM POST %s model=%s payload=%dB msgs=%d max_tokens=%s",
                         url, payload.get("model", "?"), len(_json.dumps(payload)),
                         len(payload.get("messages", [])), payload.get("max_tokens", "?"))
        last_exc: Optional[Exception] = None

        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                r = self._session.post(url, json=payload, timeout=self.timeout)
                # Retry on 503 (vLLM model-loading state), not other errors
                if r.status_code == 503 and not waking_allowed():
                    raise RuntimeError("model not loaded (503); background work doesn't wake her")
                if r.status_code == 503 and attempt < self._MAX_RETRIES:
                    # 6fez: while training holds the GPU, Prime is not woken.
                    # A plain call is answered by Core on the CPU; one that needs
                    # Prime's own adapter skips its turn.
                    if attempt == 1 and self._training_holds_gpu():
                        return self._while_training(path, payload)
                    # On first 503, request model load from orchestrator
                    if attempt == 1:
                        try:
                            self._request_prime_load()
                        except Exception as _wake_exc:
                            logger.warning("VLLMRemoteModel: prime wake request failed: %s", _wake_exc)
                    # Wait longer after wake request — model takes ~30s to load
                    delay = max(self._RETRY_BASE_DELAY * attempt, 10.0 if attempt == 1 else 5.0)
                    logger.warning(
                        "vLLM returned 503 on attempt %d/%d, retrying in %.1fs (wake requested)...",
                        attempt, self._MAX_RETRIES, delay,
                    )
                    time.sleep(delay)
                    continue
                r.raise_for_status()
                return r.json()
            except requests.exceptions.ConnectionError as exc:
                last_exc = exc
                if attempt < self._MAX_RETRIES:
                    delay = self._RETRY_BASE_DELAY * attempt
                    logger.warning(
                        "vLLM connection failed on attempt %d/%d, retrying in %.1fs...",
                        attempt, self._MAX_RETRIES, delay,
                    )
                    time.sleep(delay)
                    continue
                # Self-healing: ask orchestrator to load Prime before giving up
                try:
                    if waking_allowed():
                        self._request_prime_load()
                except Exception as _wake_exc:
                    logger.warning("VLLMRemoteModel: prime wake request failed on final attempt: %s", _wake_exc)
                raise RuntimeError(
                    f"Cannot reach vLLM server at {url} after {self._MAX_RETRIES} attempts. "
                    f"Is gaia-prime running?"
                ) from exc
            except requests.exceptions.HTTPError as exc:
                error_text = (r.text or "")[:500]

                # ── LoRA adapter not loaded — graceful fallback to base model ──
                # vLLM returns 400 when the adapter is rejected, or 404 when
                # the adapter model name doesn't exist at all.
                if r.status_code in (400, 404) and self._active_adapter and (
                    "lora" in error_text.lower()
                    or "adapter" in error_text.lower()
                    or self._active_adapter in error_text
                    or "does not exist" in error_text.lower()
                ):
                    logger.warning(
                        "vLLM rejected adapter '%s' (%d: %s). "
                        "Falling back to base model.",
                        self._active_adapter, r.status_code, error_text[:200],
                    )
                    self._active_adapter = None
                    payload["model"] = self.model_name
                    return self._post(path, payload, _allow_clamp_retry=_allow_clamp_retry)

                if r.status_code == 400:

                    # Smart retry for context window overflow: parse exact available tokens
                    if _allow_clamp_retry:
                        m = re.search(r"max_tokens\s+\d+\s*>\s*(\d+)\s*-\s*(\d+)", error_text)
                        if m:
                            available = int(m.group(1)) - int(m.group(2))
                            if available > 0:
                                clamped = max(1, available - 16)
                                logger.warning(
                                    "vLLM context overflow — retrying with max_tokens=%d (was %d)",
                                    clamped, payload.get("max_tokens", 0),
                                )
                                payload["max_tokens"] = clamped
                                return self._post(path, payload, _allow_clamp_retry=False)
                logger.error("vLLM HTTP error %s: %s", r.status_code, r.text[:500])
                # ip0f: the engine's own first line, so the pool can tell a
                # file it couldn't open from a mind that's down.
                _why = ""
                try:
                    _why = str((r.json() or {}).get("error", ""))
                except Exception:
                    _why = r.text or ""
                _why = _why.strip().splitlines()[0][:200] if _why.strip() else ""
                raise RuntimeError(f"vLLM request failed ({r.status_code})"
                                   + (f": {_why}" if _why else "")) from exc

        # Should not reach here, but safety net
        raise RuntimeError(
            f"vLLM request to {url} failed after {self._MAX_RETRIES} attempts"
        ) from last_exc

    def _stream_completions(self, payload: dict) -> Generator[Dict[str, Any], None, None]:
        if _stopped(payload):
            return
        payload["stream"] = True
        url = f"{self.endpoint}/v1/completions"
        logger.debug("vLLM stream-completions %s", url)
        with self._session.post(url, json=payload, timeout=self.timeout, stream=True) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data.strip() == "[DONE]":
                    break
                import json
                chunk = json.loads(data)
                text = chunk["choices"][0].get("text", "")
                if text:
                    yield {"choices": [{"text": text}]}

    def _stream_chat(self, payload: dict) -> Generator[Dict[str, Any], None, None]:
        if _stopped(payload):
            return
        payload["stream"] = True
        url = f"{self.endpoint}/v1/chat/completions"
        logger.debug("vLLM stream-chat %s (model=%s)", url, payload.get("model", "?"))
        content_buffer: list[str] = []
        try:
            r = self._session.post(url, json=payload, timeout=self.timeout, stream=True)
        except Exception:
            raise
        # Adapter fallback: if 404 and adapter is active, retry with base model
        if r.status_code in (400, 404) and self._active_adapter:
            error_text = ""
            try:
                error_text = r.text[:500]
            except Exception as _txt_exc:
                logger.debug("VLLMRemoteModel: could not read error response body: %s", _txt_exc)
            if ("lora" in error_text.lower()
                    or "adapter" in error_text.lower()
                    or self._active_adapter in error_text
                    or "does not exist" in error_text.lower()):
                logger.warning(
                    "vLLM rejected adapter '%s' (%s: %s). Falling back to base model.",
                    self._active_adapter, r.status_code, error_text[:200],
                )
                self._active_adapter = None
                payload["model"] = self.model_name
                r = self._session.post(url, json=payload, timeout=self.timeout, stream=True)
        r.raise_for_status()
        with r:
            content_type = r.headers.get("Content-Type", "")
            # GAIA Engine returns plain JSON (not SSE) — handle both formats
            if "text/event-stream" in content_type or "chunked" in r.headers.get("Transfer-Encoding", ""):
                # SSE streaming (vLLM, llama-server)
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[len("data: "):]
                    if data.strip() == "[DONE]":
                        break
                    import json
                    chunk = json.loads(data)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        content_buffer.append(content)
                        yield {
                            "choices": [{
                                "delta": {"content": content},
                                "finish_reason": None,
                            }]
                        }
            else:
                # Plain JSON response (GAIA Engine managed proxy)
                import json
                try:
                    body = r.content if hasattr(r, 'content') else r.read()
                    if isinstance(body, bytes):
                        body = body.decode("utf-8")
                    # Try SSE parsing first (some proxies don't set content-type)
                    sse_found = False
                    for line in body.split("\n"):
                        if line.startswith("data: "):
                            data = line[len("data: "):]
                            if data.strip() == "[DONE]":
                                break
                            chunk = json.loads(data)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                content_buffer.append(content)
                                sse_found = True
                                yield {
                                    "choices": [{
                                        "delta": {"content": content},
                                        "finish_reason": None,
                                    }]
                                }
                    # If no SSE data found, parse as single JSON response
                    if not sse_found:
                        result = json.loads(body)
                        full = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                        if not full:
                            full = result.get("content", result.get("text", ""))
                        if full:
                            content_buffer.append(full)
                            yield {
                                "choices": [{
                                    "delta": {"content": full},
                                    "finish_reason": None,
                                }]
                            }
                except Exception as parse_err:
                    logger.warning("vLLM stream: failed to parse non-SSE response: %s", parse_err)

        full_content = "".join(content_buffer)
        yield {
            "choices": [{
                "message": {"role": "assistant", "content": full_content},
                "finish_reason": "stop",
            }],
            "provider": "vllm_remote",
        }

    @staticmethod
    def _sanitize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Normalise messages for the OpenAI-compatible API.

        Qwen3.5 (and many other models) require that system messages
        appear **only** at position 0.  The prompt builder may produce
        multiple system blocks (persona, summary, sleep context, council,
        session RAG).  We consolidate them into a single system message
        at the front, preserving order.
        """
        system_parts: list[str] = []
        non_system: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role not in ("system", "user", "assistant"):
                role = "user"
            if content is None:
                content = ""

            # Multimodal content arrives as a list of {type,text|image|image_url} parts;
            # pass it through untouched so the engine can route to the vision tower.
            if isinstance(content, list):
                if role == "system":
                    text_only = "".join(p.get("text", "") for p in content
                                        if isinstance(p, dict) and p.get("type") == "text")
                    if text_only.strip():
                        system_parts.append(text_only)
                    continue
                non_system.append({"role": role, "content": content})
                continue

            if not isinstance(content, str):
                content = str(content)

            if role == "system":
                if content.strip():
                    system_parts.append(content)
                continue

            if not content.strip():
                continue
            non_system.append({"role": role, "content": content})

        clean: list[dict[str, str]] = []
        if system_parts:
            clean.append({"role": "system", "content": "\n\n".join(system_parts)})
        clean.extend(non_system)

        if not any(m["role"] == "user" for m in clean):
            clean.append({"role": "user", "content": "(continue)"})
        return clean

    def _log_usage(self, resp: dict, duration: float):
        try:
            usage = resp.get("usage", {})
            total = usage.get("total_tokens", 0)
            self._total_tokens += total
            logger.info(
                "VLLMRemote [%s] - Prompt: %s, Completion: %s, Total: %s, "
                "Duration: %.2fs, Session total: %s tokens",
                self.model_name,
                usage.get("prompt_tokens", "?"),
                usage.get("completion_tokens", "?"),
                total,
                duration,
                self._total_tokens,
            )
        except Exception as e:
            logger.debug("Could not log vLLM remote usage: %s", e)
