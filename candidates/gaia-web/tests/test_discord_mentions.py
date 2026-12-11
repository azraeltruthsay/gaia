"""She @mentions the people she addresses by name, never someone she only talks about."""
from gaia_web.mentions import channel_people, mention_names

SID = "discord_channel_148"
PEOPLE = [
    {"names": ["schwiftyboi", "Nick"], "name_sources": {"schwiftyboi": f"Discord display name in {SID}"},
     "accounts": [{"kind": "discord", "id": "111", "source": f"spoke in {SID}"}]},
    {"names": ["ShinyAndreon", "Andy"], "name_sources": {"ShinyAndreon": f"Discord display name in {SID}"},
     "accounts": [{"kind": "discord", "id": "222", "source": "seeded"}]},
    {"names": ["Azrael"], "name_sources": {"Azrael": "Discord display name in discord_channel_999"},
     "accounts": [{"kind": "discord", "id": "333", "source": "seeded"}]},
]
NAMES = channel_people(PEOPLE, SID)


def test_only_people_seen_here():
    assert NAMES == {"schwiftyboi": "111", "Nick": "111", "ShinyAndreon": "222", "Andy": "222"}


def test_name_two_people_share_is_dropped():
    twin = {"names": ["Andy"], "accounts": [{"kind": "discord", "id": "444", "source": f"spoke in {SID}"}]}
    assert "Andy" not in channel_people(PEOPLE + [twin], SID)


def test_opening_address():
    assert mention_names("Nick, it's yours.", NAMES) == "<@111>, it's yours."


def test_after_sentence_and_trailing_address():
    assert mention_names("Sure. Andy, welcome.", NAMES) == "Sure. <@222>, welcome."
    assert mention_names("What do you think, Andy?", NAMES) == "What do you think, <@222>?"


def test_at_name():
    assert mention_names("Ask @Nick about it.", NAMES) == "Ask <@111> about it."


def test_passing_mention_is_text():
    for t in ("Nick's handle is fine.", "I told Andy yesterday.", "Nickel, please."):
        assert mention_names(t, NAMES) == t


def test_once_per_person_and_skip_author():
    assert mention_names("Nick, hi. Sure, Nick.", NAMES) == "<@111>, hi. Sure, Nick."
    assert mention_names("Nick, hi.", NAMES, skip_ids=["111"]) == "Nick, hi."


def test_incoming_mentions_of_others_become_names():
    from types import SimpleNamespace as N
    from gaia_web.mentions import resolve_mentions
    her, other = N(id=1, display_name="GAIA"), N(id=2, display_name="Sam")
    text = "<@1> I met <@!2> yesterday. What does <@2> like?"
    assert resolve_mentions(text, [her, other], 1, name_for=None).strip() == \
        "I met @Sam yesterday. What does @Sam like?"


def test_known_person_named_as_she_knows_them():
    from types import SimpleNamespace as N
    from gaia_web.mentions import resolve_mentions
    other = N(id=2, display_name="ServerNick")
    out = resolve_mentions("what does <@2> like?", [other], 1, name_for=lambda i: "Sam" if i == 2 else "")
    assert out == "what does @Sam like?"


def test_her_mention_mid_sentence_stays_as_her_name():
    """iao6: deleting it left 'curious if   and @Robin ...'."""
    from types import SimpleNamespace as N
    from gaia_web.mentions import resolve_mentions
    her, other = N(id=1, display_name="GAIA"), N(id=2, display_name="Robin")
    out = resolve_mentions("I was curious if <@1> and <@2> might each have an idea.", [her, other], 1,
                           name_for=None)
    assert out == "I was curious if GAIA and @Robin might each have an idea."
    out = resolve_mentions("<@2> or <@!1> - want another round?", [her, other], 1, name_for=None)
    assert out == "@Robin or GAIA - want another round?"


def test_her_leading_mention_is_still_dropped():
    from types import SimpleNamespace as N
    from gaia_web.mentions import resolve_mentions
    her = N(id=1, display_name="GAIA")
    assert resolve_mentions("<@1>, what do you think?", [her], 1, name_for=None) == "what do you think?"
    assert resolve_mentions("  <@!1> hi", [her], 1, name_for=None) == "hi"
    assert resolve_mentions("what do you think <@1>?", [her], 1, name_for=None) == "what do you think GAIA?"
