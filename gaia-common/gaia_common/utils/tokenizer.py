"""Token counts for prompt budgets (tiktoken).

The encoding used to be fetched at import time. tiktoken downloads it on
first use and caches it under /tmp, so with no network and an empty cache
(CodeMind's throwaway test container, z4k8) importing the prompt builder
failed, and with it every test that imports agent_core: one collection error
stopped the whole run. It is now loaded on first count; without it the count
is an estimate (about four characters a token), and a warning says so once.
"""

from __future__ import annotations

import logging
import re
import threading

logger = logging.getLogger("GAIA.Tokenizer")

_lock = threading.Lock()
_state = {"encoding": None, "tried": False}


def _encoding():
    if _state["tried"]:
        return _state["encoding"]
    with _lock:
        if not _state["tried"]:
            enc = None
            try:
                import tiktoken
                for name in ("cl100k_base", "gpt2"):
                    try:
                        enc = tiktoken.get_encoding(name)
                        break
                    except Exception:
                        continue
            except Exception:
                enc = None
            if enc is None:
                logger.warning("tokenizer: no tiktoken encoding available (offline?); "
                               "token counts are estimates")
            _state["encoding"] = enc
            _state["tried"] = True
    return _state["encoding"]


def _estimate(text: str) -> int:
    # about four characters a token for English, never less than the word count
    return max(len(re.findall(r"\S+", text)), (len(text) + 3) // 4)


def count_tokens(text: str) -> int:
    """
    Counts the number of tokens in a given text string using tiktoken.
    """
    if not isinstance(text, str):
        return 0
    enc = _encoding()
    if enc is None:
        return _estimate(text)
    return len(enc.encode(text))
