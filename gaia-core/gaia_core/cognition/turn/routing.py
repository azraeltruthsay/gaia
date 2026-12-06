"""Responder routing: acquire the model that will answer.

d3px.5: the NeuralRouter (embed score + a Core "nano triage" call) is
retired. In ~36 h of logs it chose Prime only for two Samvega replays, never
for a person, and cost a Core call on most turns (0.4 s idle, 3.6 s busy).
Prime is reached through deliberation and the gearbox. Nano is retired too:
"nano" is only another name for Core's engine, and a SIMPLE turn sent there
got Nano's nameless prompt (x7p4), so it is answered as Core.
"""
import logging
from typing import Tuple

logger = logging.getLogger("GAIA.AgentCore")


def acquire(model_pool, selected_model_name: str) -> Tuple[str, object]:
    """(name, model). The name may be a concrete model key or a role name; both
    go through acquire so callers get a wrapped proxy and busy status."""
    if selected_model_name == "nano":
        selected_model_name = "core"
    if selected_model_name in model_pool.models:
        selected_model = model_pool.acquire_model(selected_model_name)
    else:
        selected_model = model_pool.acquire_model_for_role(selected_model_name)
    # gaia_common.utils.turn_review reads "selected_model_name=" from this line.
    logger.info("AgentCore: responder selected_model_name=%s -> %s", selected_model_name, selected_model)
    return selected_model_name, selected_model
