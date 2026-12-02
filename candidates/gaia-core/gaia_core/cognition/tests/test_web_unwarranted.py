"""What a person says to GAIA goes to a web search engine only when it asks
about the world (2026-12-02)."""
import pytest

from gaia_core.cognition.nlu.intent_detection import web_unwarranted

# Invented examples of the shapes found in the outbound log (real messages
# aren't copied into this public repo).
STAY_HOME = [
    ("hey, how are you doing tonight?", "greeting"),
    ("Hello GAIA", "greeting"),
    ("Good morning GAIA", "greeting"),
    ("Thanks, that helps.", "statement"),
    ("This was a great chat, thank you", "statement"),
    ("I'm planning a board game night with my cousins this weekend.", "statement"),
    ("Just so you know, my favourite colour is teal.", "statement"),
    ("Partial success!!! 🙂", "statement"),
    ("Write a haiku about a cat watching snow.", "statement"),
    ("Look back at your recent turns and tell me if one went wrong", "about her"),
    ("Can you give me an overview of your memory palace?", "about her"),
    ("What is my favorite snack?", "about the person"),
    ("What do you mean by that?", "about the conversation"),
    ("what were we just talking about?", "about the conversation"),
]

GO_OUT = [
    "What is the capital of Australia?",
    "Who painted The Night Watch and why is it famous?",
    "What is the largest organ in the human body?",
    "Can you explain to me why the sky is blue?",
    "can you explain haikus to me?",
    "Tell me about fusion energy.",
    "Search the web for the boiling point of ethanol",
    "Look it up: what is the population of Reykjavik?",
    "capital of France",
    "A 6-inch inside-diameter pipe carries water at 3 ft/s. What is the flow in cfs and gpm?",
    "Is it legal for me to sign drawings digitally in Oregon?",
    "Who is the current UK prime minister?",
    "That's still not right, check again.",
]


@pytest.mark.parametrize("text,why", STAY_HOME)
def test_stays_home(text, why):
    assert web_unwarranted(text) == why


@pytest.mark.parametrize("text", GO_OUT)
def test_goes_out(text):
    assert web_unwarranted(text) == ""


def test_a_disputed_fact_may_be_looked_up():
    assert web_unwarranted("No, I'm pretty sure it's Sydney.") == "statement"
    assert web_unwarranted("No, I'm pretty sure it's Sydney.", pushback=True) == ""


@pytest.mark.parametrize("text,asks", [
    ("Search the web for the boiling point of ethanol", True),
    ("Because you're looking it up, tell me which section of the code covers seals.", True),
    ("Can you cite a source for that?", True),
    ("What is the capital of Australia?", False),
    ("Write a haiku about rain.", False),
])
def test_asks_to_look_up(text, asks):
    from gaia_core.cognition.nlu.intent_detection import asks_to_look_up
    assert asks_to_look_up(text) is asks
