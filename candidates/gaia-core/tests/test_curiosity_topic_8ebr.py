"""8ebr.4: her curiosity is a topic, never a fragment of someone's words."""
from gaia_core.cognition.affect_appraiser import curiosity_topic


def test_a_topic_is_kept():
    assert curiosity_topic("the gearbox clutch handoff") == "the gearbox clutch handoff"
    assert curiosity_topic("the tallest mountain in Washington state") == "the tallest mountain in Washington state"


def test_words_about_the_speakers_are_not_a_topic():
    assert curiosity_topic("and you re saying it leaves you slightly less than whole") is None
    assert curiosity_topic("I see 8 stale documents detected for review") is None
    assert curiosity_topic("you working on") is None


def test_a_sentence_is_not_a_topic():
    assert curiosity_topic("how many docker containers are used for the gaia codebase and why is that") is None


def test_never_cut_mid_word():
    t = curiosity_topic("thermodynamics of supercritical carbon dioxide turbines in power plants")
    assert t and len(t) <= 60 and "thermodynamics of supercritical carbon dioxide turbines in power plants".startswith(t)
    assert not t.endswith(("pow", "pla"))
