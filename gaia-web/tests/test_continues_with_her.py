"""A message is to her by where it sits in the channel (2027-01-02)."""
from gaia_web.attachment_handler import _extract_text
from gaia_web.discord_interface import CONTINUE_WINDOW_S, continues_with_her

HER, PIM, TOVA = "900", "101", "102"
NOW = 10_000.0


def test_the_next_word_from_the_person_she_answered():
    assert continues_with_her(PIM, HER, [(HER, NOW - 360), (PIM, NOW - 380)], NOW)


def test_her_reply_in_several_messages_still_counts():
    assert continues_with_her(PIM, HER, [(HER, NOW - 60), (HER, NOW - 61), (PIM, NOW - 90)], NOW)


def test_someone_else_stepping_in_is_not_to_her():
    assert not continues_with_her(TOVA, HER, [(HER, NOW - 30), (PIM, NOW - 60)], NOW)


def test_people_talking_to_each_other_is_not_to_her():
    assert not continues_with_her(PIM, HER, [(TOVA, NOW - 30), (HER, NOW - 90), (PIM, NOW - 120)], NOW)


def test_too_long_after_her_reply():
    assert not continues_with_her(PIM, HER, [(HER, NOW - CONTINUE_WINDOW_S - 1), (PIM, NOW - 900)], NOW)


def test_a_discord_reply_decides_it():
    assert continues_with_her(TOVA, HER, [(PIM, NOW - 5)], NOW, replied_to=HER)
    assert not continues_with_her(PIM, HER, [(HER, NOW - 5), (PIM, NOW - 9)], NOW, replied_to=TOVA)


def test_nothing_earlier():
    assert not continues_with_her(PIM, HER, [], NOW)


def test_an_svg_is_read_as_text_with_its_colours(tmp_path):
    f = tmp_path / "palette.svg"
    f.write_text('<?xml version="1.0"?>\n<svg width="128" height="64" xmlns="http://www.w3.org/2000/svg">'
                 '<rect fill="#7c30b7"/><rect fill="#7C30B7"/><rect fill="#EBFA62"/><circle fill="#fff"/></svg>')
    text = _extract_text(str(f), ".svg")
    first, second = text.splitlines()[:2]
    assert first == "SVG drawing, 128x64, 4 shapes."
    assert second == "Colours used (3), most used first: #7C30B7, #EBFA62, #FFFFFF"
    assert "<svg" in text


def test_a_long_svg_is_its_summary(tmp_path):
    f = tmp_path / "big.svg"
    rects = "".join(f'<rect fill="#{i:06X}"/>' for i in range(600))
    f.write_text(f'<svg width="128" height="128" xmlns="http://www.w3.org/2000/svg">{rects}</svg>')
    text = _extract_text(str(f), ".svg")
    assert "<svg" not in text and "600 shapes" in text and "is left out" in text
    assert "and 440 more" in text and len(text) < 2000
