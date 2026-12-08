"""The initiative cycle runs a review over the topics code found (gjuh.9);
no model pool or nothing to look into means no turn."""
from types import SimpleNamespace
from unittest.mock import patch

from gaia_core.cognition.initiative_engine import InitiativeEngine


def test_no_pool_no_turn():
    assert InitiativeEngine({}, agent_core=None).execute_turn() is None


@patch("gaia_core.cognition.initiative_review.run", return_value={"refresh": {"open": 0}, "reviewed": []})
def test_nothing_to_look_into(_run):
    assert InitiativeEngine({}, SimpleNamespace(model_pool=object())).execute_turn() is None


@patch("gaia_core.cognition.initiative_review.run",
       return_value={"refresh": {}, "reviewed": [{"topic_id": "topic-3", "key": "k", "outcome": "note"}]})
def test_reports_the_review(_run):
    assert InitiativeEngine({}, SimpleNamespace(model_pool=object())).execute_turn() == \
        {"topic_id": "topic-3", "status": "note"}


@patch("gaia_core.cognition.initiative_review.run", side_effect=RuntimeError("boom"))
def test_a_failed_review_is_an_error(_run):
    assert InitiativeEngine({}, SimpleNamespace(model_pool=object())).execute_turn()["status"] == "error"
