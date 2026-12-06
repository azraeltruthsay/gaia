"""Letter counting. Her tokenizer reads words in chunks, so she walks the word
herself, letter by letter with a running count, in a hidden step
(letter_count.py). Code used to count and hand her the answer, and told her
"hillbilly" has no l's (2026-11-26). Core does the walk in every gear, twice,
and a disagreement is shown to her: Prime can't spell double letters
("strawbery", "misipi"; 2 of 12 right), and two agreeing walks were right 95/95.

The working is kept off user_input: appended there, it was saved as the
person's words, made the turn look like a world question (web search), and set
off the engineering shift to Prime (2026-11-26). It reaches her prompt only,
as a data field the prompt builder adds.
"""
import logging
from typing import Optional

from gaia_core.utils.output_router import _strip_think_tags_robust as strip_think_tags

logger = logging.getLogger("GAIA.AgentCore")

# Pattern C (DISABLED — too aggressive, fires on D&D / quoted-name
# contexts where 'character' means a person, not a letter). Quoted
# words alone are not a strong enough signal.
#
# Original false positive: "to be fair he's actually MY character
# 🙂 ... you are 'playing' GAIA ..." → matched 'character' as
# letter-context AND found 'playing' as a quoted word, injected
# character data for 'playing', then Core E4B panicked at the
# contradicting "answer the question" instruction and echoed the
# user's message verbatim.

WORKING_MIND = "core"


def work_out(model_pool, user_input: str, on_gpu: bool) -> Optional[str]:
    from gaia_core.cognition.letter_count import WORKING_MAX_TOKENS, work_it_out

    def scratch(msgs):
        res = model_pool.forward_to_model(WORKING_MIND, messages=msgs,
                                          max_tokens=WORKING_MAX_TOKENS, temperature=0.0)
        return strip_think_tags(res["choices"][0]["message"]["content"])

    working = work_it_out(user_input, scratch, on_gpu=on_gpu)
    if working:
        logger.info("[LETTERS] %s worked the letters out itself (%d chars)", WORKING_MIND, len(working))
    return working
