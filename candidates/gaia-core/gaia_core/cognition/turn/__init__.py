"""The stages of one turn, taken out of AgentCore.run_turn (r7wf).

run_turn was one 5,000-line function whose stages shared every local, so a
stage could read a name another set thousands of lines away, and a name left
unset on one branch failed only at runtime (2026-12-06: an unbound
_delib_intent crashed every deliberation for 25 minutes). Each module here is
one stage: what it needs comes in as arguments, what later stages need comes
back as its return value. scripts/stage_contract.py lists a stage's inputs
and outputs before it moves.

A stage that can end the turn is a generator: it yields its events and
returns True when it answered, and run_turn does
    if (yield from stage(...)):
        return
"""
