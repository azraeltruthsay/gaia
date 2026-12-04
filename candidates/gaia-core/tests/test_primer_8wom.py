"""8wom.4: the sleep writers start from her approved history."""
from datetime import datetime, timezone

from gaia_core.memory import journal_reflector, journal_writer, primer


def test_no_primer_means_no_block(tmp_path, monkeypatch):
    monkeypatch.setattr(primer, "PRIMER_PATH", str(tmp_path / "none.md"))
    assert primer.primer_block() == ""
    _, user = journal_writer._build_consolidator_prompt("", "", datetime.now(timezone.utc),
                                                        datetime.now(timezone.utc), 0, 0)
    assert user.startswith("Window:")


def test_both_writers_read_the_primer(tmp_path, monkeypatch):
    p = tmp_path / "gaia_primer.md"
    p.write_text("# Your History\nYou first ran on this workstation.")
    monkeypatch.setattr(primer, "PRIMER_PATH", str(p))
    now = datetime.now(timezone.utc)
    _, user = journal_writer._build_consolidator_prompt("tick", "", now, now, 1, 0)
    assert "You first ran on this workstation." in user and user.index("Your history") < user.index("Window:")
    _, user = journal_reflector._build_reflection_prompt([])
    assert "You first ran on this workstation." in user


def test_a_long_primer_is_capped(tmp_path, monkeypatch):
    p = tmp_path / "gaia_primer.md"
    p.write_text("x" * (primer.MAX_CHARS + 500))
    monkeypatch.setattr(primer, "PRIMER_PATH", str(p))
    assert len(primer.primer_text()) == primer.MAX_CHARS
