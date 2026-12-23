"""The model's media control tokens never reach a reply (u8op).

Core sampled Gemma 4's end-of-image token mid-sentence: "A TCP handshake
establishes a<image|>connection between two hosts" (2026-11-22). gaia_cpp
renders control tokens as text, so the reply path has to take them out,
finished or streamed, without touching ordinary angle-bracket text.
"""
import asyncio
import json

import pytest

from gaia_common.utils.chat_format import ChatFormat
from gaia_common.utils.control_tokens import ControlTokenFilter, strip_control_tokens
from gaia_core.cognition.reply_scrub import scrub_reply, scrub_stream
from gaia_core.utils.output_router import _strip_think_tags_robust

LIVE = "A TCP handshake establishes a<image|>connection between two hosts."
FIXED = "A TCP handshake establishes a connection between two hosts."

STRIPPED = [
    (LIVE, FIXED),
    ("a <image|>connection", "a connection"),
    ("a<image|> connection", "a connection"),
    ("Done.<image|>", "Done."),
    ("<|image|>Hello", "Hello"),
    ("one<|image><|image|><image|>two", "one two"),
    ("x<|audio|>y <audio|>z <|audio>w", "x y z w"),
    ("see<|video|>this", "see this"),
    ("old <start_of_image>style<end_of_image> marks", "old style marks"),
    ("soft<image_soft_token>token", "soft token"),
    ("qwen<|vision_start|><|image_pad|><|vision_end|>vision", "qwen vision"),
    ("end.<|endoftext|>", "end."),
    ("comma,<image|>then", "comma,then"),
]

UNTOUCHED = [
    "Use <image> tags or <img src='a.png'> in HTML.",
    "fn f(v: Vec<u8>) -> Option<Box<T>> {}",
    "if a<b and c>d then",
    "<|tool_call>call:web{query:<|\"|>x<|\"|>}<tool_call|>",
    "<audio controls><source src='x.mp3'></audio>",
    "<|image  and <image |> are not tokens",
    "x < y | z > w",
]


@pytest.mark.parametrize("raw,want", STRIPPED)
def test_strip_control_tokens(raw, want):
    assert strip_control_tokens(raw) == want


@pytest.mark.parametrize("text", UNTOUCHED)
def test_ordinary_angle_brackets_untouched(text):
    assert strip_control_tokens(text) == text


def test_finalisers_strip_it():
    assert _strip_think_tags_robust(LIVE) == FIXED
    assert scrub_reply(LIVE) == FIXED
    assert _strip_think_tags_robust("<think>hm</think>" + LIVE) == FIXED


def test_finaliser_leaves_code_alone():
    code = "```html\n<image src='x'>\n```\nfn f() -> Vec<u8> {}"
    assert _strip_think_tags_robust(code) == code


def test_chat_format_strip_special_tokens():
    fmt = ChatFormat.__new__(ChatFormat)
    fmt.family = ChatFormat.GEMMA4
    assert fmt.strip_special_tokens(LIVE) == FIXED


def _stream(pieces):
    f = ControlTokenFilter()
    return "".join(f.feed(p) for p in pieces) + f.flush()


@pytest.mark.parametrize("raw,want", STRIPPED)
def test_filter_one_char_at_a_time(raw, want):
    assert _stream(list(raw)) == want


@pytest.mark.parametrize("raw,want", STRIPPED)
def test_filter_as_engine_tokens(raw, want):
    # a control token arrives as one piece, as gaia_cpp emits it
    import re
    from gaia_common.utils.control_tokens import CONTROL_TOKEN_RE
    pieces = [p for p in re.split(f"({CONTROL_TOKEN_RE.pattern})", raw) if p]
    assert _stream(pieces) == want


@pytest.mark.parametrize("text", UNTOUCHED)
def test_filter_untouched(text):
    assert _stream(list(text)) == text
    assert _stream([text]) == text


def test_filter_lets_text_through_promptly():
    f = ControlTokenFilter()
    assert f.feed("A TCP handshake establishes a") == "A TCP handshake establishes a"
    assert f.feed("<image|>") == ""          # held: waits for what follows
    assert f.feed("connection") == " connection"
    assert f.feed(" x <") == " x "           # '<' may start a token
    assert f.feed("b>") == "<b>"
    assert f.flush() == ""


def test_scrub_stream_strips_it():
    pieces = ["[Core]\n\n", "A TCP handshake establishes a", "<image|>", "connection between two hosts."]

    async def source():
        for p in pieces:
            yield json.dumps({"type": "token", "value": p}) + "\n"
        yield json.dumps({"type": "flush"}) + "\n"
        yield json.dumps({"type": "token", "value": "Done.<image|>"}) + "\n"
        yield json.dumps({"type": "done"}) + "\n"

    async def run():
        return [json.loads(x) async for x in scrub_stream(source())]

    events = asyncio.run(run())
    text = "".join(e.get("value", "") for e in events if e["type"] == "token")
    assert text == "[Core]\n\n" + FIXED + "Done."
    assert [e["type"] for e in events if e["type"] != "token"] == ["flush", "done"]
