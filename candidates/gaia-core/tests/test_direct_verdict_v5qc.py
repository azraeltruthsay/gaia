"""v5qc: her own line-first verdict counts only with a line really in the source."""
from gaia_core.cognition import finding_grounding as fg

SRC = "Harbor log: 40 ships listed. Muted: yes. Last sync 06:00."


def _gen(answer):
    return lambda messages: answer


def test_not_supported_with_a_real_line_is_a_contradiction():
    assert fg.confirm_direct("Twelve ships are listed.", "Twelve ships are listed.", SRC, "",
                             _gen("Harbor log: 40 ships listed.\nNOT SUPPORTED")) == fg.CONFIRMED


def test_supported_with_a_real_line_is_backed():
    assert fg.confirm_direct("I'm muted.", "I'm muted.", SRC, "", _gen("Muted: yes.\nSUPPORTED")) == fg.REJECTED


def test_none_or_an_invented_line_settles_nothing():
    assert fg.confirm_direct("The harbor is in Lisbon.", "The harbor is in Lisbon.", SRC, "",
                             _gen("NONE\nNOT SUPPORTED")) == fg.UNVERIFIED
    assert fg.confirm_direct("Twelve ships are listed.", "Twelve ships are listed.", SRC, "",
                             _gen("Harbor log: 12 ships listed.\nNOT SUPPORTED")) == fg.UNVERIFIED
    assert fg.confirm_direct("x y", "x y", SRC, "", _gen("no idea")) == fg.UNVERIFIED


def test_claim_not_in_reply_and_no_evidence():
    assert fg.confirm_direct("Something else.", "My reply.", SRC, "", _gen("")) == fg.REJECTED
    assert fg.confirm_direct("My reply.", "My reply.", "", "", _gen("")) == fg.UNVERIFIED


def test_vote_mode(monkeypatch):
    monkeypatch.setenv("GROUNDING_VERDICT", "vote")
    calls = {"blind": fg.CONFIRMED}
    monkeypatch.setattr(fg, "confirm_blind", lambda *a, **k: calls["blind"])
    claim = "Twelve ships are listed."
    # hers contradicts: contradicted, whatever the blind check says
    assert fg.confirm(claim, claim, SRC, "", _gen("Harbor log: 40 ships listed.\nNOT SUPPORTED")) == fg.CONFIRMED
    # the blind check contradicts, hers settles nothing: contradicted
    assert fg.confirm(claim, claim, SRC, "", _gen("NONE\nNOT SUPPORTED")) == fg.CONFIRMED
    # the blind check contradicts, hers backs it with a real line: not contradicted
    assert fg.confirm("I'm muted.", "I'm muted.", SRC, "", _gen("Muted: yes.\nSUPPORTED")) == fg.REJECTED
    calls["blind"] = fg.UNVERIFIED
    assert fg.confirm(claim, claim, SRC, "", _gen("NONE\nNOT SUPPORTED")) == fg.UNVERIFIED
