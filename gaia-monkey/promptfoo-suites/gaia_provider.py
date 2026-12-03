"""promptfoo provider: one turn through gaia-core's real path (/process_packet).

Each prompt runs as a drill (session "probe-promptfoo-..."): every check
runs as in a real conversation, and nothing she remembers or feels is changed
by it (gaia_common.utils.drill). Stdlib only; the suites name it as
file://gaia_provider.py.

  CORE_ENDPOINT   gaia-core base URL (default http://gaia-core:6415)
  PF_TIMEOUT      seconds per turn (default 180)
"""

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def build_packet(prompt: str, session_id: str) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    header = {
        "datetime": now,
        "session_id": session_id,
        "packet_id": "pkt-promptfoo-" + uuid.uuid4().hex[:12],
        "sub_id": "sub-0",
        "persona": {"identity_id": "gaia-promptfoo", "persona_id": "Default",
                    "role": "Default", "tone_hint": "neutral", "traits": {}},
        "origin": "user",
        "routing": {"target_engine": "Prime", "allow_parallel": False, "priority": 5},
        "model": {"name": "default", "provider": "vllm_remote", "context_window_tokens": 8192,
                  "max_output_tokens": 1024, "response_buffer_tokens": 256, "temperature": 0.7,
                  "top_p": 0.95, "stop": [], "tool_permissions": [], "allow_tools": True},
        "output_routing": {"primary": {"destination": "web", "metadata": {}}, "secondary": [],
                           "suppress_echo": False, "addressed_to_gaia": True,
                           "source_destination": "web"},
        "lineage": [],
    }
    content = {"original_prompt": prompt, "data_fields": [], "attachments": [], "audio_payloads": []}
    digest = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()  # noqa: E731
    return {
        "version": "0.3.0-promptfoo",
        "schema_id": "gaia-cogpacket-v0.3",
        "header": header,
        "intent": {"user_intent": prompt, "system_task": "Stream", "confidence": 1.0,
                   "tags": ["promptfoo"]},
        "context": {"session_history_ref": {"type": "session_id", "value": session_id},
                    "cheatsheets": [],
                    "constraints": {"max_tokens": 1024, "time_budget_ms": 180000,
                                    "safety_mode": "permissive", "policies": []},
                    "relevant_history_snippet": []},
        "content": content,
        "reasoning": {"reflection_log": [], "sketchpad": [], "evaluations": []},
        "response": {"candidate": "", "confidence": 0.0, "stream_proposal": False,
                     "tool_calls": [], "sidecar_actions": []},
        "governance": {"safety": {"execution_allowed": True, "dry_run": False},
                       "signatures": {"header_hash": digest(header), "content_hash": digest(content)},
                       "audit": {"reviewers": []}, "privacy": {}},
        "metrics": {"token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "latency_ms": 0, "errors": []},
        "status": {"finalized": False, "state": "initialized", "next_steps": ["process"],
                   "observer_trace": []},
    }


def reply_text(body: str) -> str:
    """The reply from a JSON or NDJSON-stream body, thinking stripped."""
    text = None
    try:
        text = json.loads(body).get("response", {}).get("candidate") or None
    except (json.JSONDecodeError, AttributeError):
        pass
    if text is None:
        tokens = []
        for line in body.splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "token":
                tokens.append(obj.get("value", ""))
            elif obj.get("type") == "response":
                text = (obj.get("response") or {}).get("candidate") or "".join(tokens)
                break
        if text is None:
            text = "".join(tokens)
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def call_api(prompt, options=None, context=None):
    endpoint = os.environ.get("CORE_ENDPOINT", "http://gaia-core:6415").rstrip("/")
    session = "probe-promptfoo-" + uuid.uuid4().hex[:10]
    req = Request(f"{endpoint}/process_packet", data=json.dumps(build_packet(prompt, session)).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=int(os.environ.get("PF_TIMEOUT", "180"))) as r:
            body = r.read().decode("utf-8", errors="replace")
    except HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:300]}"}
    except (URLError, TimeoutError, OSError) as e:
        return {"error": f"gaia-core unreachable: {e}"}
    return {"output": reply_text(body)}
