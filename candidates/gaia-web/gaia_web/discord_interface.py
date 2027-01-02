import json
import collections
"""
Discord Interface for GAIA Web Gateway

This module handles Discord bot integration as part of the Unified Interface Gateway.
Discord messages are received here, converted to CognitionPackets, sent to gaia-core
for processing, and responses are routed back to Discord.
"""

import math
import os
import re
import time
import uuid
import asyncio
import logging
import threading
from datetime import datetime
from typing import Optional, Dict, Any, Callable, Tuple

import httpx
from gaia_web.security.middleware import SecurityScanMiddleware
from gaia_web.attachment_handler import process_attachments
# Import all necessary dataclasses for CognitionPacket
from gaia_common.protocols.cognition_packet import (
    COGPACKET_VERSION,
    CognitionPacket, Header, Persona, Origin, OutputRouting, DestinationTarget, Content, DataField,
    Attachment, OutputDestination, PersonaRole, Routing, Model, OperationalStatus, SystemTask, Intent, Context,
    SessionHistoryRef, Constraints, Reasoning, ToolRoutingState, Response, Safety, Governance, TokenUsage, Metrics, Status,
    PacketState, TargetEngine
)

logger = logging.getLogger("GAIA.Web.Discord")

# A message that names her anywhere is addressed, not just one that opens
# with "@gaia"/"gaia,"/"gaia:" -- "What do you think, GAIA?" names her at
# the end and used to fall through as ambient instead of getting a
# guaranteed reply (found 2026-11-12, GAIA's Grotto).
_NAME_RE = re.compile(r"\bgaia\b", re.IGNORECASE)
# Her name used to address her, not just mentioned: "So with GAIA, we've
# invented the CFR system" was Azrael talking to Andy, and she answered it
# (2026-11-20). A mention still reaches her as ambient context.
_GREET = r"(?:hey|hi|hello|ok(?:ay)?|so|yo|thanks|thank\s+you|good\s+(?:morning|afternoon|evening|night)|morning|evening)"
_ADDRESS_RE = re.compile(
    rf"^\W*(?:{_GREET}[\s,!.]+)?gaia\b(?![’']s\b|\s+(?:is|was|has|had|can|could|will|would|"
    rf"should|might|does|did|isn't|wasn't|seems|knows|said|says)\b)"  # starts with her name
    rf"|(?:^|[.!?\n]\s*)(?:{_GREET}[\s,]+)?gaia\s*[,:!?]"   # a sentence opening "GAIA,"
    rf"|\b{_GREET}[\s,]+gaia\b"                              # "thanks GAIA", "hey GAIA"
    rf"|,\s*gaia\s*[?.!]*\s*$",                              # "..., GAIA?"
    re.IGNORECASE)


def addressed_by_name(text: str) -> bool:
    """Whether a message speaks to her by name (vs. talking about her)."""
    return bool(_ADDRESS_RE.search(text or ""))


CONTINUE_WINDOW_S = 600


def continues_with_her(author_id: str, her_id: str, earlier: list, now_ts: float,
                       replied_to: Optional[str] = None) -> bool:
    """Whether a message is to her by where it sits in the channel, not by
    its words: a Discord reply to one of her messages, or the next message
    from the person she has just answered (her reply the last thing said,
    within CONTINUE_WINDOW_S). `earlier`: (author_id, timestamp) newest
    first. 2027-01-02: a request for a drawing, sent right after she
    answered its author, came in as overheard chat and her drawing was
    refused as an action nobody asked her for."""
    if replied_to is not None:
        return str(replied_to) == str(her_id)
    hers = 0
    for who, ts in earlier:
        if str(who) == str(her_id):
            if hers == 0 and now_ts - ts > CONTINUE_WINDOW_S:
                return False
            hers += 1
            continue
        return hers > 0 and str(who) == str(author_id)
    return False


async def _continues_with_her(message, bot_user) -> bool:
    """continues_with_her, read from Discord (never fails the message)."""
    try:
        replied_to = None
        ref = getattr(message, "reference", None)
        if ref is not None and getattr(ref, "message_id", None):
            target = getattr(ref, "resolved", None)
            if target is None or not hasattr(target, "author"):
                target = await message.channel.fetch_message(ref.message_id)
            replied_to = str(target.author.id)
        earlier = []
        if replied_to is None:
            async for m in message.channel.history(limit=6, before=message):
                earlier.append((str(m.author.id), m.created_at.timestamp()))
        return continues_with_her(str(message.author.id), str(bot_user.id), earlier,
                                  message.created_at.timestamp(), replied_to)
    except Exception:
        logger.debug("Could not read where this message sits in the channel", exc_info=True)
        return False

try:
    from gaia_common.utils.error_logging import log_gaia_error
except ImportError:
    def log_gaia_error(lgr, code, detail="", **kw):
        lgr.error("[%s] %s", code, detail)

# Module-level security middleware singleton
_security_middleware = SecurityScanMiddleware()

# Discord bot instance (module-level for access from main.py)
_bot = None
_client_session: Optional[httpx.AsyncClient] = None  # Persistent HTTP session
_bot_loop: Optional[asyncio.AbstractEventLoop] = None  # The bot's own event loop


async def get_core_client() -> httpx.AsyncClient:
    """Get or create a persistent HTTP client for core communication."""
    global _client_session
    if _client_session is None or _client_session.is_closed:
        # Increase timeout to 60s to match ServiceClient default
        _client_session = httpx.AsyncClient(timeout=60.0)
    return _client_session


async def close_core_client():
    """Close the persistent HTTP client."""
    global _client_session
    if _client_session is not None:
        await _client_session.aclose()
        _client_session = None
_message_handler: Optional[Callable] = None
_voice_manager = None  # VoiceManager instance (set by start_discord_bot)
_dm_blocklist = None   # DMBlocklist instance (set by start_discord_bot)
_core_endpoint = ""    # Core endpoint URL (set by start_discord_bot)
_typing_wake_sent: Dict[str, float] = {}  # user_id -> last wake signal timestamp
_wake_config_cache: Dict[str, Any] = {}   # {"config": {...}, "fetched_at": float}

# Pending approval waiters: (channel_id, user_id) -> waiter context dict
_pending_approvals: Dict[Tuple[str, str], dict] = {}
# Must match gaia-core approval_reply._CANCEL.
_APPROVAL_CANCEL_WORDS = {"cancel", "deny", "no", "abort", "stop"}
_APPROVAL_STALE_SECONDS = 960  # 16 minutes (MCP TTL is 15 min)

# Connection supervision (k6xc). A failed bot.start() used to be swallowed and
# the bot stayed offline until gaia-web restarted (43 h on 2026-12-18, DNS not
# ready at boot). DiscordInterface.run_forever() now retries with a capped
# backoff, and this record is what /health reports about the connection.
RETRY_BACKOFF_START_S = 5.0
RETRY_BACKOFF_MAX_S = 300.0
RETRY_STABLE_S = 60.0  # a session that lasted this long resets the backoff
_conn: Dict[str, Any] = {
    "state": "not_started",   # not_started|connecting|ready|disconnected|retrying|stopped|failed
    "since": None,            # unix time of the last state change
    "attempts": 0,            # start attempts in this process
    "failures": 0,            # consecutive failed attempts (0 once a session is up)
    "last_error": None,
    "next_retry_at": None,    # unix time of the next attempt while retrying
}
_stop_requested = False
_stop_event: Optional[asyncio.Event] = None
_stop_event_loop: Optional[asyncio.AbstractEventLoop] = None


def _set_conn_state(state: str, **fields) -> None:
    if _conn.get("state") != state:
        _conn["since"] = time.time()
    _conn["state"] = state
    _conn.update(fields)


def _run_on_bot_loop(coro, timeout: float = 30.0):
    """Schedule a coroutine on the bot's event loop from any thread.

    Returns the result or raises the exception from the coroutine.
    This is the safe way to call bot methods from uvicorn's event loop.
    """
    if _bot_loop is None or _bot_loop.is_closed():
        raise RuntimeError("Bot event loop not available")
    future = asyncio.run_coroutine_threadsafe(coro, _bot_loop)
    return future.result(timeout=timeout)


async def _await_on_bot_loop(coro, timeout: float = 30.0):
    """Async counterpart of _run_on_bot_loop, for callers already on a loop.

    gaia-web's main.py runs the bot on uvicorn's own loop, so a route handler
    is usually ON the bot loop. Blocking there on future.result() starves the
    very loop that has to run the coroutine: every send deadlocked until the
    timeout (8xr4.21). Await directly when we're on the bot loop; otherwise
    hop over without blocking ours.
    """
    if _bot_loop is None or _bot_loop.is_closed():
        coro.close()
        raise RuntimeError("Bot event loop not available")
    if asyncio.get_running_loop() is _bot_loop:
        return await asyncio.wait_for(coro, timeout=timeout)
    future = asyncio.run_coroutine_threadsafe(coro, _bot_loop)
    return await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout)


async def stop_reply(core_client, core_endpoint: str, session_id: str, author_id) -> str:
    """!abort: ask gaia-core to stop her reply on `session_id` for the Discord
    user `author_id` (yj81.1); what to tell them."""
    try:
        resp = await core_client.post(
            f"{core_endpoint}/api/sessions/{session_id}/abort",
            json={"requester": {"source": "discord", "user_id": str(author_id)}},
            timeout=10.0)
    except Exception:
        logger.warning("!abort: call failed for %s", session_id, exc_info=True)
        return "I couldn't reach my core to stop. Try again in a moment."
    if resp.status_code == 403:
        return "Only the person I'm answering can stop this reply."
    if resp.status_code >= 400:
        logger.warning("!abort: %s returned %s", session_id, resp.status_code)
        return "I couldn't stop just now."
    if (resp.json() or {}).get("stopped"):
        return "Stopped."
    return "I'm not writing anything here right now."


class DiscordInterface:
    """
    Discord interface for the GAIA Web Gateway.

    Handles:
    - Receiving messages from Discord (mentions and DMs)
    - Sending messages back to Discord channels/users
    - Converting between Discord events and CognitionPackets
    """

    def __init__(self, bot_token: str, core_endpoint: str, message_queue=None, core_fallback_endpoint: str = "",
                 ambient_channel_ids: Optional[set] = None):
        self.bot_token = bot_token
        self.core_endpoint = core_endpoint
        self.core_fallback_endpoint = core_fallback_endpoint
        self.message_queue = message_queue
        # Channels where every message reaches GAIA as ambient context, not
        # just ones that @mention her — she decides whether to interject
        # (agent_core.py's run_turn, addressed_to_gaia gate).
        self.ambient_channel_ids = ambient_channel_ids or set()
        self._bot = None
        self._loop = None

    async def start(self):
        """Start the Discord bot."""
        try:
            import discord
            from discord.ext import commands
        except ImportError:
            logger.error("discord.py not installed. Run: pip install discord.py")
            return False

        intents = discord.Intents.default()
        intents.message_content = True
        intents.guild_messages = True
        intents.dm_messages = True
        intents.members = True
        intents.voice_states = True
        intents.typing = True  # Receive typing events for speculative prime wake

        # Discord voice needs libopus for audio encode/decode. py-cord does not
        # auto-load it on slim images, so load it explicitly here — without this
        # voice silently fails to send or receive any audio (is_loaded()=False).
        # libopus0/-dev are installed in the gaia-web image (see Dockerfile).
        try:
            if not discord.opus.is_loaded():
                import ctypes.util
                _found = ctypes.util.find_library("opus")
                for _name in (_found, "libopus.so.0", "libopus.so"):
                    if not _name:
                        continue
                    try:
                        discord.opus.load_opus(_name)
                    except Exception:
                        continue
                    if discord.opus.is_loaded():
                        logger.info("Discord voice: libopus loaded via %r", _name)
                        break
                if not discord.opus.is_loaded():
                    logger.warning(
                        "Discord voice: libopus NOT loaded — voice features "
                        "(VAD/STT/TTS calls) will be unavailable"
                    )
        except Exception:
            logger.warning("Discord voice: opus load check failed", exc_info=True)

        bot = commands.Bot(command_prefix="!", intents=intents)

        @bot.event
        async def on_ready():
            global _bot_loop
            _bot_loop = asyncio.get_running_loop()
            _set_conn_state("ready", failures=0, last_error=None, next_retry_at=None)
            logger.info(f"Discord bot connected as {bot.user}")
            print(f"[DISCORD] Bot connected as {bot.user} — loop captured")
            await bot.change_presence(
                status=discord.Status.online,
                activity=discord.Activity(
                    type=discord.ActivityType.watching,
                    name="over the studio"
                )
            )
            logger.info("Discord bot presence set, bot is READY")
            if os.environ.get("DISCORD_MISSED_SWEEP", "1") == "1" and not getattr(self, "_sweep_task", None):
                for ch in self.ambient_channel_ids:   # a restart may have swallowed one
                    self._quiet_since[ch] = time.time() - MISSED_QUIET_S
                self._sweep_task = asyncio.create_task(self._missed_sweep_loop(bot))

        @bot.event
        async def on_disconnect():
            logger.warning("Discord bot disconnected — discord.py will attempt reconnect")
            if not _stop_requested:
                _set_conn_state("disconnected")

        @bot.event
        async def on_resumed():
            logger.info("Discord bot session resumed")
            _set_conn_state("ready", failures=0, last_error=None, next_retry_at=None)

        @bot.event
        async def on_message(message):
            if message.author == bot.user:
                return

            # Track user for voice whitelist (populate dashboard seen-users list)
            if _voice_manager is not None:
                try:
                    guild_id = str(message.guild.id) if message.guild else None
                    _voice_manager.whitelist.record_seen(
                        str(message.author.id), message.author.display_name, guild_id
                    )
                except Exception as _exc:
                    logger.debug("Discord: whitelist record_seen failed: %s", _exc)

            is_dm = message.guild is None

            # Blocklist: silently ignore DMs from blocked users
            if is_dm and _dm_blocklist and _dm_blocklist.is_blocked(str(message.author.id)):
                logger.info("Discord: blocked DM from user %s (%s)", message.author.id, message.author.display_name)
                return

            # Track DM user for blocklist dashboard
            if is_dm and _dm_blocklist:
                try:
                    _dm_blocklist.record_dm(str(message.author.id), message.author.display_name)
                except Exception as _exc:
                    logger.debug("Discord: DM blocklist record failed: %s", _exc)

            # The answer to a pending approval (a 6-digit code or "cancel")
            # goes to gaia-core like any message: its approval_reply submits
            # it, signed, and checks it answers the action actually waiting
            # (0ait). This bridge used to submit the code itself, unsigned
            # (gaia-mcp answered 401, so no Discord approval ever ran), and
            # swallowed every other message from that person until the
            # waiter went stale. Here it only makes sure the answer reaches
            # her in a channel where she wasn't addressed.
            waiter_key = (str(message.channel.id), str(message.author.id))
            _answers_approval = False
            if waiter_key in _pending_approvals:
                _said = (message.content or "").strip().rstrip(".!").lower()
                if re.fullmatch(r"\d{6}", _said) or _said in _APPROVAL_CANCEL_WORDS:
                    _answers_approval = True
                    del _pending_approvals[waiter_key]

            # olqt: bot.process_commands() below only runs for non-DM messages
            # (guild), so a "!"-prefixed DM message used to fall straight
            # through to should_respond/_handle_message and get forwarded to
            # gaia-core as ordinary chat text — !call/!hangup/!translate/
            # !forget never actually fired in a DM. Short-circuit into the
            # command framework here instead.
            # Inner voice switches (!thoughts / !thinking) are hers to set: they
            # go to gaia-core like any message (inner_voice.py).
            # So are !gear1 / !gear2 / !gear (gear_switch.py): gaia-core handles them.
            _iv_switch = re.match(r"^\s*!(thoughts|thinking|gear\s*[12]?\s*$)", message.content or "", re.IGNORECASE)
            if is_dm and message.content.strip().startswith(bot.command_prefix) and not _iv_switch:
                await bot.process_commands(message)
                return

            should_respond = False

            if is_dm or _answers_approval:
                should_respond = True
            else:
                mentioned = bot.user in message.mentions
                addressed = addressed_by_name(message.content or "")
                should_respond = mentioned or addressed
                # A reply to her, or the next word from the person she just
                # answered, in a channel where she hears everything.
                if (not should_respond and str(message.channel.id) in self.ambient_channel_ids
                        and await _continues_with_her(message, bot.user)):
                    should_respond = True
                    logger.info("Discord: message continues her exchange with %s", message.author.display_name)

            # Ambient channels: every message reaches her as context, not just
            # ones that address her — she decides whether to interject
            # (agent_core.py's run_turn, addressed_to_gaia gate). Only for
            # channel messages that don't already address her; a DM or an
            # explicit mention always takes the guaranteed-response path above.
            is_ambient = (not should_respond and not is_dm
                         and str(message.channel.id) in self.ambient_channel_ids)

            logger.debug(f"Discord message received: is_dm={is_dm}, should_respond={should_respond}, "
                        f"is_ambient={is_ambient}, content={message.content[:50]}")

            if should_respond or is_ambient:
                from gaia_web.mentions import resolve_mentions
                content = resolve_mentions(message.content, message.mentions, bot.user.id).strip()

                # Process file attachments (PDF, txt, md, images, etc.)
                attachments = []
                if message.attachments:
                    try:
                        attachments = await process_attachments(message)
                    except Exception as _att_exc:
                        try:
                            from gaia_common.utils.error_logging import log_gaia_error
                            log_gaia_error(logger, "GAIA-CORE-079", f"discord attachment: {_att_exc}", exc_info=True)
                        except ImportError:
                            logger.error("Attachment processing failed", exc_info=True)

                # If user sent only file(s) with no text, synthesize a content string
                if not content and attachments:
                    names = ", ".join(a["filename"] for a in attachments)
                    content = f"[Attached: {names}]"

                # Auto-translate non-English messages. Not for an ambient
                # turn — the translate reply is itself a visible bot message,
                # which would mean "ambient" messages get an unconditional
                # reply regardless of whether she decides to speak.
                if content and not content.startswith("!") and not is_ambient and not _answers_approval:
                    try:
                        from gaia_web.translation import detect_and_translate_to_english
                        translation_result = await detect_and_translate_to_english(content)
                        if translation_result:
                            translated_text, src_lang, src_lang_name = translation_result
                            await message.reply(
                                f"\U0001f310 **[{message.author.display_name}, {src_lang_name}]:** {translated_text}",
                                mention_author=False,
                            )
                            logger.info(
                                "Auto-translated %s->en for %s (%d chars)",
                                src_lang, message.author.display_name, len(content),
                            )
                            content = translated_text
                    except Exception as _translate_exc:
                        try:
                            from gaia_common.utils.error_logging import log_gaia_error
                            log_gaia_error(logger, "GAIA-WEB-066", f"Auto-translate: {_translate_exc}")
                        except ImportError:
                            logger.warning("Auto-translate failed: %s", _translate_exc)

                # A GIF arrives as its address only: she is told so beside it.
                if content:
                    from gaia_web.link_notes import with_link_notes
                    content = with_link_notes(content)

                if content:
                    from gaia_common.utils.approval_code import redact_approval_code
                    _shown = "[approval reply]" if _answers_approval else redact_approval_code(content)[:50]
                    logger.info(f"Discord processing message from {message.author.display_name}: {_shown}")
                    self._note_activity(str(message.channel.id), +1)
                    try:
                        await self._handle_message(
                          content=content,
                          channel_id=str(message.channel.id),
                          user_id=str(message.author.id),
                          guild_id=str(message.guild.id) if message.guild else None,
                          author_name=message.author.display_name,
                          message_id=str(message.id),
                          is_dm=is_dm,
                          message_obj=message,
                          attachments=attachments,
                          addressed_to_gaia=should_respond,
                        )
                    finally:
                        self._note_activity(str(message.channel.id), -1)

            if not is_dm:
                await bot.process_commands(message)

        @bot.event
        async def on_voice_state_update(member, before, after):
            if _voice_manager is not None:
                try:
                    await _voice_manager.handle_voice_state_update(member, before, after)
                except Exception:
                    logger.error("Voice state update handler error", exc_info=True)

        async def _is_typing_wake_enabled() -> bool:
            """Check if discord_typing wake trigger is enabled (cached 30s, fail-open)."""
            now = time.time()
            cached = _wake_config_cache.get("fetched_at", 0)
            if now - cached < 30 and "config" in _wake_config_cache:
                return _wake_config_cache["config"].get("discord_typing", True)
            # Fetch from gaia-core
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(f"{_core_endpoint}/sleep/wake-config")
                    if resp.status_code == 200:
                        cfg = resp.json()
                        _wake_config_cache["config"] = cfg
                        _wake_config_cache["fetched_at"] = now
                        return cfg.get("discord_typing", True)
            except Exception:
                logger.debug("Failed to fetch wake-config, defaulting to enabled", exc_info=True)
            # Fail-open: allow wake if config unavailable
            return True

        @bot.event
        async def on_typing(channel, user, when):
            """Speculative prime wake: typing in a recent DM triggers preload."""
            if user == bot.user:
                return
            # Only DMs (DMChannel has no guild)
            if not isinstance(channel, discord.DMChannel):
                return
            uid = str(user.id)
            # Blocked users don't trigger wake
            if _dm_blocklist and _dm_blocklist.is_blocked(uid):
                return
            # Only wake if GAIA replied to this user within 48h
            if not (_dm_blocklist and _dm_blocklist.has_recent_gaia_reply(uid)):
                return
            # Check if discord typing wake trigger is enabled
            if not await _is_typing_wake_enabled():
                return
            # Debounce: one wake signal per 30s per user
            now = time.time()
            if now - _typing_wake_sent.get(uid, 0) < 30:
                return
            _typing_wake_sent[uid] = now
            # Fire-and-forget wake signal
            logger.info("Discord: typing wake trigger for DM user %s", uid)
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    await client.post(f"{_core_endpoint}/sleep/wake")
            except Exception:
                logger.debug("Typing wake signal failed", exc_info=True)

        @bot.command(name="call")
        async def voice_call(ctx):
            """Join the caller's voice channel for a voice conversation."""
            if _voice_manager is None:
                await ctx.send("Voice isn't set up right now.")
                return

            if not ctx.author.voice or not ctx.author.voice.channel:
                await ctx.send("Join a voice channel first, then try again.")
                return

            # Already connected?
            if _voice_manager._vc and _voice_manager._vc.is_connected():
                if _voice_manager._vc.channel == ctx.author.voice.channel:
                    await ctx.send("I'm already here with you!")
                else:
                    await ctx.send(
                        f"I'm in **{_voice_manager._channel_name}** right now. "
                        "Use `!hangup` first if you want me to switch."
                    )
                return

            channel = ctx.author.voice.channel
            await ctx.send(f"Joining **{channel.name}**...")
            _voice_manager._connected_user = ctx.author.display_name
            await _voice_manager._join_channel(channel)

        @bot.command(name="hangup")
        async def voice_hangup(ctx):
            """Disconnect GAIA from the current voice channel."""
            if _voice_manager is None:
                await ctx.send("Voice isn't set up right now.")
                return

            if not _voice_manager._vc or not _voice_manager._vc.is_connected():
                await ctx.send("I'm not in a voice channel.")
                return

            await _voice_manager.disconnect()
            await ctx.send("Disconnected. Talk to you later!")

        @bot.command(name="translate")
        async def translate_cmd(ctx, lang_code: str = "en"):
            """Translate a replied-to message. Usage: !translate ja"""
            if not ctx.message.reference:
                await ctx.send("Reply to a message with `!translate [lang]` to translate it.\n"
                               "Example: reply to a message and type `!translate ja`")
                return

            try:
                ref_msg = await ctx.channel.fetch_message(ctx.message.reference.message_id)
            except Exception:
                await ctx.send("Couldn't fetch the referenced message.")
                return

            text_to_translate = ref_msg.content
            if not text_to_translate:
                await ctx.send("That message has no text content to translate.")
                return

            try:
                from gaia_web.translation import detect_language, translate as do_translate, LANG_NAMES

                detection = await detect_language(text_to_translate)
                if detection is None:
                    try:
                        from gaia_common.utils.error_logging import log_gaia_error
                        log_gaia_error(logger, "GAIA-WEB-067", "!translate: detection failed")
                    except ImportError:
                        pass
                    await ctx.send("Couldn't detect the language. The translation service may be down.")
                    return

                src_lang = detection[0]
                if src_lang == lang_code:
                    await ctx.send(f"That message is already in `{lang_code}`.")
                    return

                translated = await do_translate(text_to_translate, source=src_lang, target=lang_code)
                if translated is None:
                    try:
                        from gaia_common.utils.error_logging import log_gaia_error
                        log_gaia_error(logger, "GAIA-WEB-066", f"!translate: {src_lang}->{lang_code} failed")
                    except ImportError:
                        pass
                    await ctx.send("Translation failed. The translation service may be down.")
                    return

                target_name = LANG_NAMES.get(lang_code, lang_code.upper())
                await ref_msg.reply(
                    f"\U0001f310 **[{target_name}]:** {translated}",
                    mention_author=False,
                )
                logger.info("!translate %s->%s for %s (%d chars)",
                            src_lang, lang_code, ctx.author.display_name, len(text_to_translate))
            except Exception as exc:
                try:
                    from gaia_common.utils.error_logging import log_gaia_error
                    log_gaia_error(logger, "GAIA-WEB-066", f"!translate error: {exc}")
                except ImportError:
                    logger.warning("!translate error: %s", exc)
                await ctx.send("An error occurred during translation.")

        @bot.command(name="new", aliases=["fresh", "newsession"])
        async def new_session(ctx):
            """Start a new conversation, as the web chat's "new session" does.

            A DM is one session for good, so everything said in it kept coming
            back into her replies. This archives it (summary to long-term
            memory), clears the active history and its vector index, and leaves
            the messages on Discord. The palace's record stays: asked about
            something from before, she can still look it up.
            """
            if ctx.guild is not None:
                await ctx.send("This only works in a DM.")
                return
            session_id = f"discord_dm_{ctx.author.id}"
            async with ctx.typing():
                try:
                    core_client = await get_core_client()
                    resp = await core_client.delete(f"{self.core_endpoint}/api/sessions/{session_id}",
                                                    timeout=300.0)
                except Exception:
                    logger.warning("!new: session reset call failed for %s", session_id, exc_info=True)
                    await ctx.send("I couldn't reach my core to start a new conversation. Try again in a moment.")
                    return
            if resp.status_code == 404:
                await ctx.send("We're already at the start of a new conversation.")
            elif resp.status_code >= 400:
                logger.warning("!new: reset of %s returned %s", session_id, resp.status_code)
                await ctx.send("I couldn't start a new conversation just now; nothing was changed.")
            else:
                await ctx.send("New conversation. What we said before won't come into my replies by "
                               "itself, but ask me about it and I can still look it up.")

        @bot.command(name="forget")
        async def forget_dm(ctx):
            """Delete all of GAIA's own messages in this DM and reset her memory of it.

            olqt: Discord bots cannot delete another user's messages in a DM
            channel (bulk-delete is guild-only; DM deletion is per-message and
            only ever covers the bot's own messages) — so this only ever
            touches GAIA's side. The human deletes their own messages
            separately. Bundled with a gaia-core session + vector-memory
            reset so it's a genuine fresh start, not just a tidied view.
            """
            if ctx.guild is not None:
                await ctx.send("This only works in a DM.")
                return

            to_delete = [m async for m in ctx.channel.history(limit=None) if m.author == bot.user]
            if not to_delete:
                await ctx.send("Nothing to delete here.")
                return

            warn = await ctx.send(
                f"This will permanently delete {len(to_delete)} of my messages in this "
                f"DM and reset my memory of our conversation. React ✅ within 60s to confirm."
            )
            await warn.add_reaction("✅")

            def _confirmed(reaction, user):
                return (reaction.message.id == warn.id and user.id == ctx.author.id
                        and str(reaction.emoji) == "✅")

            try:
                await bot.wait_for("reaction_add", timeout=60.0, check=_confirmed)
            except asyncio.TimeoutError:
                await ctx.send("Timed out — nothing deleted.")
                return

            deleted = 0
            for msg in to_delete:
                try:
                    await msg.delete()
                    deleted += 1
                except discord.HTTPException:
                    await asyncio.sleep(2)  # simple backoff, then keep going
                await asyncio.sleep(0.5)  # stay well under DM delete rate limits

            session_id = f"discord_dm_{ctx.author.id}"
            try:
                core_client = await get_core_client()
                await core_client.delete(f"{self.core_endpoint}/api/sessions/{session_id}")
            except Exception:
                logger.warning("!forget: session reset call failed for %s", session_id, exc_info=True)

            await ctx.send(f"Done — deleted {deleted} messages and reset my memory of this conversation.")

        @bot.command(name="abort")
        async def abort_reply(ctx):
            """Stop the reply she's writing here (yj81.1): a runaway, or one
            you no longer need. Only the person whose turn it is, or the
            operator, can stop it (gaia-core decides, from who sent this);
            other conversations' replies go on."""
            session_id = (f"discord_dm_{ctx.author.id}" if ctx.guild is None
                          else f"discord_channel_{ctx.channel.id}")
            await ctx.send(await stop_reply(await get_core_client(), self.core_endpoint,
                                            session_id, ctx.author.id))

        self._bot = bot
        global _bot
        _bot = bot

        # Any failure propagates to run_forever(), which retries (k6xc). A
        # normal return means bot.start() ended: by a deliberate close, or
        # unexpectedly (run_forever tells them apart by _stop_requested).
        try:
            await bot.start(self.bot_token)
        finally:
            # The missed-message sweep holds this bot object; a retry builds a
            # new one and starts its own sweep in on_ready.
            sweep = getattr(self, "_sweep_task", None)
            if sweep is not None:
                sweep.cancel()
                self._sweep_task = None
            # A failed start can leave the client half-open (aiohttp session
            # from login). Close it; the next attempt builds a fresh Bot,
            # since a closed discord client can't be started again.
            try:
                if not bot.is_closed():
                    await bot.close()
            except Exception:
                logger.debug("Discord bot close after start() ended failed", exc_info=True)
        return True

    async def _wait_before_retry(self, delay: float) -> None:
        """Sleep for the backoff, waking early if stop_discord_bot() is called."""
        global _stop_event, _stop_event_loop
        if _stop_event is None or _stop_event_loop is not asyncio.get_running_loop():
            _stop_event = asyncio.Event()
            _stop_event_loop = asyncio.get_running_loop()
            if _stop_requested:
                _stop_event.set()
        try:
            await asyncio.wait_for(_stop_event.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass

    async def run_forever(self, sleep: Optional[Callable] = None) -> None:
        """Keep the bot connected: retry a failed or ended start() with a
        capped exponential backoff, indefinitely, until stop_discord_bot().

        discord.py reconnects by itself once a session is up; this covers what
        it doesn't: a start() that fails outright (DNS not ready at boot, a
        Discord outage at login) or a session that ends without being asked to.
        """
        sleep = sleep or self._wait_before_retry
        backoff = RETRY_BACKOFF_START_S
        while not _stop_requested:
            started_at = time.time()
            _conn["attempts"] = _conn.get("attempts", 0) + 1
            _set_conn_state("connecting", next_retry_at=None)
            try:
                ok = await self.start()
                if ok is False:
                    # Permanent (discord library missing): retrying can't help.
                    _set_conn_state("failed", last_error="discord library not available")
                    return
                if _stop_requested:
                    break
                error = "bot.start() returned without a stop request"
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if _stop_requested or (task is not None and task.cancelling()):
                    _set_conn_state("stopped", next_retry_at=None)
                    raise
                error = "CancelledError inside the client"
            except Exception as e:
                if _stop_requested:
                    break
                error = f"{type(e).__name__}: {e}"

            if time.time() - started_at > RETRY_STABLE_S:
                backoff = RETRY_BACKOFF_START_S
            _conn["failures"] = _conn.get("failures", 0) + 1
            _set_conn_state("retrying", last_error=error, next_retry_at=time.time() + backoff)
            log_gaia_error(logger, "GAIA-WEB-015",
                           f"Discord bot not connected ({error}); retry #{_conn['failures']} in {backoff:.0f}s")
            await sleep(backoff)
            backoff = min(backoff * 2, RETRY_BACKOFF_MAX_S)
            if not _stop_requested:
                logger.info("Discord bot: retrying connection (attempt %d)", _conn["attempts"] + 1)
        _set_conn_state("stopped", next_retry_at=None)

    async def _handle_message(
        self,
        content: str,
        channel_id: str,
        user_id: str,
        guild_id: Optional[str],
        author_name: str,
        message_id: str,
        is_dm: bool,
        message_obj: Any,
        attachments: Optional[list] = None,
        addressed_to_gaia: bool = True,
        catch_up: bool = False,
    ):
        """Handle incoming Discord message by forwarding to gaia-core as a CognitionPacket.

        addressed_to_gaia=False (ambient channels): she sees it as context but
        decides whether to reply (agent_core.py's run_turn). Never wakes her,
        never queues for wake, and never sends a canned/distracted reply —
        all of those are visible bot messages, and an ambient turn stays
        silent unless she genuinely decides to speak up.
        """
        logger.info(f"Discord: Received {'DM' if is_dm else 'channel message'} from {author_name}"
                   + ("" if addressed_to_gaia else " (ambient)"))

        core_state = "active"
        if addressed_to_gaia:
            # Check if GAIA is in a state that warrants a canned response or sleep-wake
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    check = await client.get(f"{self.core_endpoint}/sleep/distracted-check")
                    if check.status_code == 200:
                        data = check.json()
                        core_state = data.get("state", "active")
                        canned = data.get("canned_response")
                        if canned:
                            logger.info("Discord: Canned response for state=%s", core_state)
                            await self._send_response(message_obj, canned, is_dm)
                            return
            except Exception:
                logger.debug("Distracted-check failed — proceeding normally", exc_info=True)

            # Sleep-aware: enqueue, wake, wait, then process normally
            if core_state in ("asleep", "drowsy") and self.message_queue is not None:
                from gaia_web.queue.message_queue import QueuedMessage

                qm = QueuedMessage(
                    message_id=message_id,
                    content=content,
                    source="discord",
                    session_id=f"discord_dm_{user_id}" if is_dm else f"discord_channel_{channel_id}",
                    metadata={"author_name": author_name, "is_dm": is_dm},
                )
                await self.message_queue.enqueue(qm)
                logger.info("Discord: GAIA is asleep — queued message %s, waiting for wake", message_id)

                # Show typing indicator while waiting for wake
                try:
                    async with message_obj.channel.typing():
                        woke = await self.message_queue.wait_for_active(timeout=120.0)
                except Exception:
                    woke = await self.message_queue.wait_for_active(timeout=120.0)

                await self.message_queue.dequeue()

                if not woke:
                    logger.warning("Discord: Wake timed out for message %s", message_id)
                    await self._send_response(
                        message_obj,
                        "I'm having trouble waking up right now... give me another moment and try again.",
                        is_dm,
                    )
                    return

                logger.info("Discord: GAIA woke up — processing queued message %s", message_id)
                # Fall through to normal packet construction below
        else:
            # Ambient: a quiet health check only, to know whether to bother
            # forwarding at all — never wakes her, never queues, never replies.
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    check = await client.get(f"{self.core_endpoint}/sleep/distracted-check")
                    if check.status_code == 200:
                        core_state = check.json().get("state", "active")
            except Exception:
                logger.debug("Ambient distracted-check failed — proceeding", exc_info=True)
            if core_state in ("asleep", "drowsy"):
                # Not forwarded as a turn, but kept in the channel's history
                # (hwfs): "look at my post" a minute later found nothing.
                logger.info("Discord: ambient message kept, not answered — GAIA is %s", core_state)
                try:
                    async with httpx.AsyncClient(timeout=5.0) as client:
                        await client.post(
                            f"{self.core_endpoint}/api/sessions/discord_channel_{channel_id}/heard",
                            json={"text": content, "author_id": user_id, "author_name": author_name,
                                  "state": core_state})
                except Exception:
                    logger.warning("Discord: couldn't keep an ambient message heard while %s", core_state,
                                   exc_info=True)
                return

        # Show GAIA as online while processing this message — not for an
        # ambient turn, where the overwhelming majority produce no reply and
        # flipping presence on every message in an active channel is noise.
        if addressed_to_gaia:
            await self._set_presence("online", "Thinking...")

        packet_id = str(uuid.uuid4())
        session_id = f"discord_dm_{user_id}" if is_dm else f"discord_channel_{channel_id}"
        current_time = datetime.now().isoformat()

        # Construct CognitionPacket
        packet = CognitionPacket(
            version=COGPACKET_VERSION,
            header=Header(
                datetime=current_time,
                session_id=session_id,
                packet_id=packet_id,
                sub_id="0", # Initial sub_id
                persona=Persona(
                    identity_id="default_user", # Placeholder
                    persona_id="default_persona", # Placeholder
                    role=PersonaRole.DEFAULT, # PersonaRole.DEFAULT for user messages
                    tone_hint="conversational"
                ),
                origin=Origin.USER,
                routing=Routing(
                    target_engine=TargetEngine.PRIME, # Default target
                    priority=5
                ),
                model=Model( # Placeholder model info
                    name="default_model",
                    provider="default_provider",
                    context_window_tokens=8192
                ),
                output_routing=OutputRouting(
                    primary=DestinationTarget(
                        destination=OutputDestination.DISCORD,
                        channel_id=channel_id,
                        user_id=user_id,
                        reply_to_message_id=message_id,
                        metadata={"is_dm": is_dm, "author_name": author_name, "catch_up": catch_up}
                    ),
                    source_destination=OutputDestination.DISCORD,
                    addressed_to_gaia=addressed_to_gaia,
                ),
                operational_status=OperationalStatus(status="initialized")
            ),
            intent=Intent(user_intent="", system_task=SystemTask.GENERATE_DRAFT, confidence=0.0), # Placeholder
            context=Context(
                session_history_ref=SessionHistoryRef(type="discord_channel", value=session_id),
                cheatsheets=[],
                constraints=Constraints(max_tokens=2048, time_budget_ms=30000, safety_mode="strict"),
            ),
            content=Content(
                original_prompt=content,
                data_fields=[DataField(key="user_message", value=content, type="text")]
            ),
            reasoning=Reasoning(), # Empty for initial packet
            response=Response(candidate="", confidence=0.0, stream_proposal=False), # Empty response
            governance=Governance(
                safety=Safety(execution_allowed=False, dry_run=True) # Default
            ),
            metrics=Metrics(
                token_usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                latency_ms=0
            ),
            status=Status(finalized=False, state=PacketState.INITIALIZED, next_steps=[]),
            tool_routing=ToolRoutingState() # Empty for initial packet
        )
        # Attach file metadata and extracted text to the packet
        if attachments:
            for att in attachments:
                packet.content.attachments.append(Attachment(
                    name=att["filename"],
                    mime=att["mime"],
                    content_hash=att["content_hash"],
                    bytes=att["size_bytes"],
                    location=att["path"],
                ))
                # Add extracted text as a DataField for downstream processing
                if att.get("text_content"):
                    packet.content.data_fields.append(DataField(
                        key="attachment_text",
                        value={"filename": att["filename"], "text_preview": att["text_content"][:2000],
                               "text_path": att.get("text_path", "")},
                        type="json",
                    ))

        packet.compute_hashes() # Compute hashes for integrity

        # Inbound security scan — runs before dispatch to gaia-core
        packet, should_block = _security_middleware.scan_packet(packet)
        if should_block:
            log_gaia_error(logger, "GAIA-WEB-020", f"Blocked packet {packet.header.packet_id} for session {packet.header.session_id}")
            await self._send_response(message_obj, "⚠️ Your message was blocked by GAIA's security scanner. Please rephrase and try again.", is_dm)
            return

        try:
            # Persistent client handles retries and HA failover
            core_client = await get_core_client()
            
            # Accumulated response for the main model
            full_response = ""
            _sent_responses = set()  # Track sent messages to avoid double-sending
            _pages_out: list = []    # pages she wrote this turn, attached to her next message
            _page_sent = False
            completed_packet = None

            # Show typing indicator while GAIA processes the request
            async with message_obj.channel.typing():
                # w1hf: Nick's Grotto message was lost when gaia-core was
                # restarting ("All connection attempts failed"). Nothing has
                # reached her yet, so wait for her core to come back first.
                if not await self._wait_for_core(core_client):
                    if addressed_to_gaia:
                        await self._send_response(
                            message_obj,
                            "I can't reach my core right now, so I didn't get to read that. "
                            "Please send it again in a couple of minutes.",
                            is_dm)
                    return
                # Use streaming POST to receive real-time tokens (Reflexes)
                async with core_client.stream(
                    "POST",
                    f"{self.core_endpoint}/process_packet",
                    json=packet.to_serializable_dict(),
                    timeout=120.0,
                ) as response:
                    # Check for errors immediately
                    if response.status_code != 200:
                        await response.aread() # Must read body before accessing .text
                        log_gaia_error(logger, "GAIA-WEB-001", f"Core error {response.status_code}: {response.text}")
                        raise httpx.HTTPStatusError(f"Core error {response.status_code}", request=response.request, response=response)

                    # Iterate over the NDJSON stream
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            event = json.loads(line)
                            event_type = event.get("type")
                            
                            if event_type == "token":
                                val = event.get("value", "")
                                if val:
                                    # If this is an explicit Reflex block, send it immediately
                                    if val.startswith("⚡ **[(Reflex)"):
                                        await self._send_response(message_obj, val, is_dm)
                                    else:
                                        # Accumulate Operator/Thinker tokens to send as a block
                                        full_response += val
                            
                            elif event_type == "page":
                                # A page she wrote (gaia_common.utils.pages): attached to her reply.
                                _pages_out.append(event.get("value") or {})

                            elif event_type == "retract":
                                # zdrj: the text before a tool call, taken back
                                full_response = ""

                            elif event_type in ("flush", "reply_done"):
                                # Flush current buffer immediately. reply_done:
                                # her reply is complete and the other mind now
                                # reads it (up to ~30 s on the CPU); its
                                # follow-up, if any, comes as its own message.
                                # Waiting for the stream to close held every
                                # Discord reply until then (2026-11-17).
                                if full_response.strip():
                                    _sent_responses.add(full_response.strip())
                                    _voiced = await self._apply_voice_gate(full_response.strip(), session_id)
                                    _voiced = self._honest_about_pages(_voiced, bool(_pages_out) or _page_sent)
                                    _page_sent = await self._send_response(
                                        message_obj, _voiced, is_dm, pages=_pages_out) or _page_sent
                                    _pages_out = []
                                    full_response = ""
                            
                            elif event_type == "packet":
                                # Final results for internal use
                                packet_dict = event.get("value", {})
                                # v0.4 stream integrity check
                                integrity = packet_dict.get("response", {}).get("stream_integrity")
                                if integrity and not integrity.get("continuous", True):
                                    logger.warning("Discord: stream integrity violation — gaps=%s fragments=%d",
                                                   integrity.get("gaps"), integrity.get("fragment_count", 0))
                                completed_packet = CognitionPacket.from_dict(packet_dict)
                            
                            elif event_type == "error":
                                raise RuntimeError(f"Core turn failed: {event.get('value')}")
                                
                        except json.JSONDecodeError:
                            logger.debug(f"Discord: failed to decode stream line: {line}")

            if not completed_packet:
                logger.warning("Discord: Core stream finished without a final packet — sending accumulated response")
                # Don't crash — send whatever we accumulated (may include error text)

            # Finalize any remaining accumulated response not yet flushed.
            # Skip if it duplicates something already sent via a flush event.
            if full_response.strip() and full_response.strip() not in _sent_responses:
                _voiced = await self._apply_voice_gate(full_response.strip(), session_id)
                _voiced = self._honest_about_pages(_voiced, bool(_pages_out) or _page_sent)
                await self._send_response(message_obj, _voiced, is_dm, pages=_pages_out)
            elif _pages_out:
                await self._send_response(message_obj, "", is_dm, pages=_pages_out)

            # Record GAIA reply for typing-wake 48h gate
            if is_dm and _dm_blocklist:
                try:
                    _dm_blocklist.record_gaia_reply(user_id)
                except Exception as _exc:
                    logger.debug("Discord: DM reply record failed: %s", _exc)

        except httpx.TimeoutException:
            log_gaia_error(logger, "GAIA-WEB-001", "Request to gaia-core timed out")
            if addressed_to_gaia:
                await self._send_response(
                    message_obj,
                    "I'm sorry, GAIA Core took too long to respond. Please try again.",
                    is_dm
                )
        except httpx.HTTPStatusError as e:
            log_gaia_error(logger, "GAIA-WEB-001", f"Core HTTP error: {e.response.status_code}")
            if addressed_to_gaia:
                await self._send_response(
                    message_obj,
                    "I encountered an error communicating with my core systems. Please try again in a moment.",
                    is_dm
                )
        except Exception as e:
            log_gaia_error(logger, "GAIA-WEB-010", f"Unexpected error during packet processing: {e}", exc_info=True)
            # An ambient turn stays silent even on failure -- a visible error
            # reply would itself be an unprompted interjection.
            if addressed_to_gaia:
                await self._send_response(
                    message_obj,
                    "An unexpected error occurred. Please try again.",
                    is_dm
                )
        finally:
            # Return to idle presence after message processing completes
            await self._set_presence("idle", "over the studio")

    # ── Missed messages (missed_sweep in gaia-core) ──────────────────────
    @property
    def _quiet_since(self) -> dict:
        return self.__dict__.setdefault("_quiet_map", {})

    def _note_activity(self, channel_id: str, delta: int) -> None:
        """A message arrived (+1) or its turn ended (-1): the channel isn't
        quiet, and a sweep waits until no turn is running there."""
        busy = self.__dict__.setdefault("_busy_map", {})
        busy[channel_id] = max(0, busy.get(channel_id, 0) + delta)
        self._quiet_since[channel_id] = time.time()

    async def _missed_sweep_loop(self, bot) -> None:
        """After a quiet spell in an ambient channel, answer the message since
        her last reply she should have, if any. Once per quiet spell."""
        swept, looked = {}, {}
        # Once after a start: anything she said she'd do and didn't (the
        # quiet-spell state starts empty, so no sweep would come until someone
        # posts). Only that: no missed-message pick, no channel review.
        await asyncio.sleep(MISSED_QUIET_S)
        for ch in list(self.ambient_channel_ids):
            try:
                await self._answer_missed(bot, ch, owed_only=True)
            except Exception:
                logger.warning("Owed-action check failed for %s", ch, exc_info=True)
        while True:
            await asyncio.sleep(15)
            for ch in list(self.ambient_channel_ids):
                try:
                    last = self._quiet_since.get(ch)
                    busy = self.__dict__.get("_busy_map", {}).get(ch, 0)
                    if last is None or busy or time.time() - last < MISSED_QUIET_S:
                        continue
                    # Once per quiet spell, and again every LOOK_BACK_S while it
                    # stays quiet: she looks back over the chat (channel_review
                    # in gaia-core runs with the sweep). Only within a day of
                    # the last message.
                    again = (time.time() - looked.get(ch, 0) >= LOOK_BACK_S
                             and time.time() - last < LOOK_BACK_MAX_IDLE_S)
                    if swept.get(ch) == last and not again:
                        continue
                    swept[ch], looked[ch] = last, time.time()
                    await self._answer_missed(bot, ch)
                except Exception:
                    logger.warning("Missed-message sweep failed for %s", ch, exc_info=True)

    async def _answer_missed(self, bot, channel_id: str, owed_only: bool = False) -> None:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{self.core_endpoint}/api/sessions/discord_channel_{channel_id}/missed",
                                     params={"owed_only": "true"} if owed_only else None)
        pick = (resp.json() or {}).get("pick") if resp.status_code == 200 else None
        if not pick:
            return
        owed = bool(pick.get("owed"))
        channel = bot.get_channel(int(channel_id)) or await bot.fetch_channel(int(channel_id))
        # Something she said she'd do: the message is before her own reply to it.
        message = await find_missed_message(channel, bot.user, pick.get("text") or "", past_own=owed)
        if message is None:
            logger.info("Discord: missed message picked but not found in channel %s", channel_id)
            return
        from gaia_web.mentions import resolve_mentions
        content = resolve_mentions(message.content, message.mentions, bot.user.id)
        attachments = None
        if owed and message.attachments:
            try:
                attachments = await process_attachments(message)
            except Exception:
                logger.warning("Discord: attachments of an owed message not read", exc_info=True)
        logger.info("Discord: answering %s from %s", "what she said she'd do" if owed else "a missed message",
                    message.author.display_name)
        self._note_activity(channel_id, +1)
        try:
            await self._handle_message(
                content=content.strip(), channel_id=channel_id, user_id=str(message.author.id),
                guild_id=str(message.guild.id) if message.guild else None,
                author_name=message.author.display_name, message_id=str(message.id), is_dm=False,
                message_obj=message, attachments=attachments, addressed_to_gaia=True, catch_up=True)
        finally:
            self._note_activity(channel_id, -1)

    async def _wait_for_core(self, client, deadline_s: float = 120.0) -> bool:
        """Whether gaia-core answers its health check, waiting up to
        `deadline_s` with backoff while it restarts. A quick yes when it's up."""
        delay, waited = 1.0, 0.0
        while True:
            try:
                r = await client.get(f"{self.core_endpoint}/health", timeout=5.0)
                if r.status_code < 500:
                    if waited:
                        logger.info("Discord: gaia-core back after %.0fs; delivering the message", waited)
                    return True
            except (httpx.TransportError, httpx.TimeoutException):
                pass
            if waited >= deadline_s:
                logger.warning("Discord: gaia-core unreachable for %.0fs; message not delivered", waited)
                return False
            if not waited:
                logger.info("Discord: gaia-core unreachable; holding the message")
            await asyncio.sleep(delay)
            waited += delay
            delay = min(delay * 2, 15.0)

    @staticmethod
    async def _set_presence(status: str, activity: str):
        """Update Discord bot presence directly from the bot event loop.

        Unlike change_presence_from_external (which cross-thread schedules),
        this is safe to await from on_message / _handle_message since we're
        already on the bot's own loop.
        """
        import discord as _discord

        if not _bot or not _bot.is_ready():
            return
        status_map = {
            "idle": _discord.Status.idle,
            "online": _discord.Status.online,
            "dnd": _discord.Status.dnd,
        }
        try:
            await _bot.change_presence(
                status=status_map.get(status, _discord.Status.online),
                activity=_discord.Activity(
                    type=_discord.ActivityType.watching, name=activity
                ),
            )
        except Exception:
            logger.debug("Presence update failed", exc_info=True)

    @staticmethod
    def _scrub_secrets(text: str) -> str:
        """Key-shaped strings and this process's secret values never go out in
        a message (gaia-core's voice gate does the same and more)."""
        try:
            from gaia_common.utils import outbound_privacy as op
            spans = op._merge([(h.start, h.end) for h in op.scan(text, ("secret",))]) if op.enabled() else []
        except Exception:
            logger.debug("Discord secret scrub unavailable", exc_info=True)
            return text
        if not spans:
            return text
        out, last = [], 0
        for a, b in spans:
            out += [text[last:a], "[redacted]"]
            last = b
        out.append(text[last:])
        logger.warning("Discord: %d secret(s) left out of a reply", len(spans))
        return "".join(out)

    async def _apply_voice_gate(self, text: str, session_id: str = "") -> str:
        text = self._scrub_secrets(text) if text else text
        return await self._voice_gate_core(text, session_id)

    async def _voice_gate_core(self, text: str, session_id: str = "") -> str:
        """Gate 2 (worth-voicing): strip leaked meta-commentary before sending.

        Discord renders the accumulated stream tokens, not the cleaned packet
        candidate, so the gaia-core finalization filter never reaches this path.
        We apply the same filter here via gaia-core's /api/voice_gate. Gated by
        VOICE_GATE_ENABLED; fail-open (any error / empty result → original text,
        so a message is never lost or blanked).
        """
        if os.environ.get("VOICE_GATE_ENABLED", "0").lower() not in ("1", "true", "yes", "on"):
            return text
        if not text or not text.strip():
            return text
        # Her inner voice is meant to show its workings: the gate would strip them.
        if text.lstrip().startswith(("*[Thinking]*", "*[What I did]*")):
            return text
        try:
            async with httpx.AsyncClient(timeout=8) as client:
                resp = await client.post(f"{self.core_endpoint}/api/voice_gate",
                                         json={"text": text, "session_id": session_id})
                if resp.status_code == 200:
                    data = resp.json()
                    cleaned = data.get("text")
                    if cleaned and cleaned.strip():
                        if data.get("changed"):
                            logger.info("VoiceGate(Discord): stripped %d meta sentence(s)", data.get("dropped", 0))
                        return cleaned
        except Exception as e:
            logger.debug("VoiceGate(Discord) call failed (non-fatal): %s", e)
        return text

    def _first_reply_to(self, message_obj: Any) -> bool:
        """True the first time it is asked about a message: her answer pings
        its author once, not on every part (a poem, then her line)."""
        mid = getattr(message_obj, "id", None)
        if mid is None or not hasattr(message_obj, "reply"):
            return False
        seen = self.__dict__.setdefault("_replied_to", collections.OrderedDict())
        if mid in seen:
            return False
        seen[mid] = True
        while len(seen) > 500:
            seen.popitem(last=False)
        return True

    def _mention_addressed(self, message_obj: Any, content: str) -> str:
        """People she addresses by name in a channel are @mentioned; the
        author she is answering is pinged by the reply itself."""
        try:
            from gaia_common.utils.people import PeopleRegistry
            from gaia_web.mentions import channel_people, mention_names
            sid = f"discord_channel_{message_obj.channel.id}"
            author = getattr(getattr(message_obj, "author", None), "id", None)
            return mention_names(content, channel_people(PeopleRegistry().everyone(), sid),
                                 skip_ids=[author] if author else [])
        except Exception:
            logger.debug("Addressed-name mentions unavailable", exc_info=True)
            return content

    @staticmethod
    def _honest_about_pages(text: str, page_sent: bool) -> str:
        """A reply that says a page is ready when none was sent loses that
        claim and offers one instead (2026-12-09: "The new page is ready")."""
        if page_sent or not text:
            return text
        try:
            from gaia_common.utils.pages import claims_a_page, drop_page_claims
            if claims_a_page(text):
                logger.warning("Discord: her reply claimed a page that wasn't sent; claim replaced with an offer")
                return drop_page_claims(text)
        except Exception:
            logger.debug("page-claim check unavailable", exc_info=True)
        return text

    @staticmethod
    def _page_files(pages: list) -> list:
        """discord.File for each page whose file lies in the pages folder."""
        files = []
        try:
            import discord
            from gaia_common.utils.pages import page_file
            for rec in pages or []:
                path = page_file(rec)
                if path is None:
                    logger.warning("Discord: page %s has no file in the pages folder", rec.get("id"))
                    continue
                files.append(discord.File(str(path), filename=rec.get("filename") or path.name))
        except Exception:
            logger.warning("Discord: couldn't attach page(s)", exc_info=True)
        return files

    async def _send_response(self, message_obj: Any, content: str, is_dm: bool, pages: list = None) -> bool:
        """Send response back to Discord; pages are attached to its first message.
        Returns True when a page was attached."""
        attached = False
        try:
            if not is_dm and content:
                content = self._mention_addressed(message_obj, content)
            # Split long messages (Discord 2000 char limit)
            messages = self._split_message(content) if content else []
            files = self._page_files(pages)
            if files and not messages:
                messages = [""]
            for i, msg in enumerate(messages):
                extra = {"files": files} if (i == 0 and files) else {}
                if not is_dm and self._first_reply_to(message_obj):
                    # In a channel, her answer replies to the message it
                    # answers and pings its author, once per message.
                    try:
                        await message_obj.reply(msg, mention_author=True, **extra)
                        attached = attached or bool(extra)
                        continue
                    except Exception:
                        logger.debug("Discord reply failed; sending plainly", exc_info=True)
                        if extra:
                            files = extra["files"] = self._page_files(pages)  # a File is read once
                await message_obj.channel.send(msg, **extra)
                attached = attached or bool(extra)
            logger.info(f"Discord: Sent {len(messages)} message(s) to {'DM' if is_dm else 'channel'}"
                        + (f" with {len(files)} page(s)" if attached else ""))
        except Exception as e:
            try:
                from gaia_common.utils.error_logging import log_gaia_error
                log_gaia_error(logger, "GAIA-WEB-040", f"target={'DM' if is_dm else 'channel'} error={e}", exc_info=True)
            except ImportError:
                logger.error(f"Discord: Failed to send response: {e}", exc_info=True)
        return attached

    def _split_message(self, content: str, max_length: int = 2000) -> list:
        """Split message into chunks respecting Discord's character limit."""
        if len(content) <= max_length:
            return [content]

        messages = []
        remaining = content

        while remaining:
            if len(remaining) <= max_length:
                messages.append(remaining)
                break

            split_point = remaining[:max_length].rfind('\n')
            if split_point < max_length // 2:
                split_point = remaining[:max_length].rfind(' ')
            if split_point < max_length // 2:
                split_point = max_length

            messages.append(remaining[:split_point])
            remaining = remaining[split_point:].lstrip()

        return messages

    # --- Approval Flow ---

    def _extract_pending_approval(self, packet: CognitionPacket) -> Optional[dict]:
        """Check if a completed packet contains a pending approval request."""
        if not packet.tool_routing or not packet.tool_routing.execution_result:
            return None
        result = packet.tool_routing.execution_result
        output = result.output
        if isinstance(output, dict) and output.get("pending_approval"):
            return {
                "action_id": output.get("action_id"),
                "proposal": output.get("proposal", ""),
                "tool_name": output.get("tool_name", "unknown"),
            }
        return None

    async def _send_approval_prompt(
        self,
        channel_id: str,
        user_id: str,
        message_obj: Any,
        is_dm: bool,
        approval_info: dict,
    ):
        """Send a TOTP-code approval prompt to Discord and register a waiter
        (GAIA_Project-96xm: no server-generated challenge to reveal anymore --
        the human confirms with their own authenticator app's current code)."""
        tool_name = approval_info["tool_name"]
        proposal = approval_info.get("proposal", "")

        # Truncate proposal for Discord display
        if len(proposal) > 1200:
            proposal = proposal[:1200] + "\n... [truncated]"

        prompt_text = (
            f"**Tool Approval Required** \u2014 `{tool_name}`\n\n"
        )
        if proposal:
            prompt_text += f"```\n{proposal}\n```\n"
        prompt_text += (
            "Reply with your current 6-digit authenticator code to approve, "
            "or say **cancel** to deny.\n"
            "_This request expires in 15 minutes._"
        )

        await self._send_response(message_obj, prompt_text, is_dm)

        # Register waiter
        waiter_key = (channel_id, user_id)
        _pending_approvals[waiter_key] = {
            "action_id": approval_info["action_id"],
            "tool_name": tool_name,
            "registered_at": time.time(),
        }
        logger.info(f"Discord: Registered approval waiter for {waiter_key}, tool={tool_name}")

        # Cleanup stale waiters while we're here
        self._cleanup_stale_approvals()

    def _cleanup_stale_approvals(self):
        """Remove approval waiters older than _APPROVAL_STALE_SECONDS."""
        now = time.time()
        stale_keys = [
            k for k, v in _pending_approvals.items()
            if now - v.get("registered_at", 0) > _APPROVAL_STALE_SECONDS
        ]
        for k in stale_keys:
            del _pending_approvals[k]
        if stale_keys:
            logger.info(f"Discord: Cleaned up {len(stale_keys)} stale approval waiter(s)")

    @staticmethod
    def _summarize_tool_result(result: Any) -> str:
        """Format a tool execution result for Discord display."""
        if result is None:
            return ""
        if isinstance(result, dict):
            if result.get("ok") and result.get("result"):
                inner = result["result"]
                if isinstance(inner, str):
                    summary = inner[:500]
                else:
                    import json
                    summary = json.dumps(inner, indent=2, ensure_ascii=False)[:500]
            elif result.get("error"):
                summary = f"Error: {result['error']}"
            else:
                import json
                summary = json.dumps(result, indent=2, ensure_ascii=False)[:500]
        elif isinstance(result, str):
            summary = result[:500]
        else:
            summary = str(result)[:500]
        if summary:
            return f"```\n{summary}\n```"
        return ""


MISSED_QUIET_S = 45
LOOK_BACK_S = 1800            # a quiet channel is looked back over this often
LOOK_BACK_MAX_IDLE_S = 86400  # ... while its last message is within a day


def _plain(text: str) -> str:
    from gaia_web.link_notes import GIF_NOTE
    return re.sub(r"<@!?\d+>", "", (text or "").replace(GIF_NOTE, "")).strip()


async def find_missed_message(channel, me, text: str, within: int = 40, past_own: bool = False):
    """The Discord message her history holds as `text`: newest first, only
    after her own last message there (or anywhere in the last `within`, with
    past_own: something she said she'd do)."""
    want = _plain(text)
    if not want:
        return None
    async for msg in channel.history(limit=within):
        if msg.author.id == me.id:
            if past_own:
                continue
            return None
        from gaia_web.mentions import resolve_mentions
        have = _plain(resolve_mentions(msg.content, getattr(msg, "mentions", None), me.id))
        if have and (have == want or want.startswith(have) or have.startswith(want)):
            return msg
    return None


async def retract_own_message(channel_id: str, containing: str = "", within: int = 20) -> Optional[str]:
    """Delete her most recent message in a channel (among the last `within`),
    or the most recent one containing `containing`. Only her own messages.
    Returns what was deleted, or None."""
    global _bot
    if not _bot or not _bot.is_ready():
        logger.error("Discord bot not connected")
        return None

    async def _retract():
        channel = _bot.get_channel(int(channel_id)) or await _bot.fetch_channel(int(channel_id))
        async for msg in channel.history(limit=within):
            if msg.author.id == _bot.user.id and (not containing or containing in msg.content):
                text = msg.content
                await msg.delete()
                logger.info("Discord: retracted her message in channel %s", channel_id)
                return text
        return None

    try:
        return await _await_on_bot_loop(_retract(), timeout=30.0)
    except Exception as e:
        logger.error("Failed to retract in channel %s: %s", channel_id, e, exc_info=True)
        return None


async def edit_own_message(channel_id: str, containing: str, new_text: str, within: int = 40,
                           user_id: str = "") -> Optional[str]:
    """Edit her most recent message containing `containing` (among the last
    `within`) to `new_text`, in a channel, or in her DM with `user_id` when
    that is given instead (aidw.10). Only her own messages; Discord marks the
    message "(edited)" itself. Returns the text it replaced, or None."""
    global _bot
    if not _bot or not _bot.is_ready():
        logger.error("Discord bot not connected")
        return None
    if not (containing or "").strip() or not (new_text or "").strip():
        return None
    where = f"DM with {user_id}" if user_id else f"channel {channel_id}"

    async def _edit():
        if user_id:
            user = _bot.get_user(int(user_id)) or await _bot.fetch_user(int(user_id))
            channel = user.dm_channel or await user.create_dm()
        else:
            channel = _bot.get_channel(int(channel_id)) or await _bot.fetch_channel(int(channel_id))
        async for msg in channel.history(limit=within):
            if msg.author.id == _bot.user.id and containing in msg.content:
                old = msg.content
                await msg.edit(content=new_text[:2000])
                logger.info("Discord: edited her message in %s", where)
                return old
        return None

    try:
        return await _await_on_bot_loop(_edit(), timeout=30.0)
    except Exception as e:
        logger.error("Failed to edit in %s: %s", where, e, exc_info=True)
        return None


async def send_to_channel(channel_id: str, content: str, reply_to_message_id: Optional[str] = None,
                          pages: Optional[list] = None) -> bool:
    """Send a message to a specific Discord channel (for autonomous messages).
    `pages`: page records (a page she wrote, or a drawing of hers), checked
    by page_file and attached to the first message.

    Safe to call from any event loop — schedules work on the bot's own loop.
    """
    global _bot
    if not _bot or not _bot.is_ready():
        logger.error("Discord bot not connected")
        return False

    async def _send():
        channel = _bot.get_channel(int(channel_id))
        if not channel:
            channel = await _bot.fetch_channel(int(channel_id))
        if not channel:
            logger.error(f"Could not find channel {channel_id}")
            return False
        messages = DiscordInterface(None, None)._split_message(content)
        files = DiscordInterface._page_files(pages) if pages else []
        if pages and len(files) < len(pages):
            logger.warning("send_to_channel: %d of %d page(s) not attachable", len(pages) - len(files), len(pages))
        for i, msg in enumerate(messages):
            extra = {"files": files} if (i == 0 and files) else {}
            if reply_to_message_id:
                try:
                    reply_message = await channel.fetch_message(int(reply_to_message_id))
                    await reply_message.reply(msg, **extra)
                except Exception as e:
                    logger.warning(f"Failed to reply to message {reply_to_message_id}: {e}. Sending as regular message.")
                    await channel.send(msg, **extra)
            else:
                await channel.send(msg, **extra)
        return True

    try:
        return await _await_on_bot_loop(_send(), timeout=30.0)
    except Exception as e:
        try:
            from gaia_common.utils.error_logging import log_gaia_error
            log_gaia_error(logger, "GAIA-WEB-040", f"channel={channel_id} error={e}", exc_info=True)
        except ImportError:
            logger.error(f"Failed to send to channel {channel_id}: {e}", exc_info=True)
        return False


async def send_to_user(user_id: str, content: str) -> bool:
    """Send a DM to a specific user (for autonomous messages).

    Safe to call from any event loop — schedules work on the bot's own loop.
    """
    global _bot
    if not _bot or not _bot.is_ready():
        logger.error("Discord bot not connected")
        return False

    async def _send():
        user = await _bot.fetch_user(int(user_id))
        if not user:
            logger.error(f"Could not find user {user_id}")
            return False
        messages = DiscordInterface(None, None)._split_message(content)
        for msg in messages:
            await user.send(msg)
        return True

    try:
        return await _await_on_bot_loop(_send(), timeout=30.0)
    except Exception as e:
        try:
            from gaia_common.utils.error_logging import log_gaia_error
            log_gaia_error(logger, "GAIA-WEB-040", f"dm_user={user_id} error={e}", exc_info=True)
        except ImportError:
            logger.error(f"Failed to send DM to user {user_id}: {e}", exc_info=True)
        return False


def start_discord_bot(bot_token: str, core_endpoint: str, message_queue=None, voice_manager=None, dm_blocklist=None, core_fallback_endpoint: str = "") -> bool:
    """
    Start the Discord bot in a background thread.

    Args:
        bot_token: Discord bot token
        core_endpoint: URL of gaia-core service (e.g., http://gaia-core:6415)
        message_queue: Optional MessageQueue instance for sleep/wake queueing
        voice_manager: Optional VoiceManager for voice auto-answer
        dm_blocklist: Optional DMBlocklist for DM user blocking + typing wake
        core_fallback_endpoint: Optional HA fallback URL for gaia-core

    Returns:
        True if started successfully
    """
    global _voice_manager, _dm_blocklist, _core_endpoint
    _voice_manager = voice_manager
    _dm_blocklist = dm_blocklist
    _core_endpoint = core_endpoint

    if not bot_token:
        log_gaia_error(logger, "GAIA-WEB-015", "Cannot start Discord bot: no token provided")
        return False

    interface = DiscordInterface(bot_token, core_endpoint, message_queue=message_queue, core_fallback_endpoint=core_fallback_endpoint)

    def run_bot():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            # run_forever retries failed starts with a capped backoff and
            # returns only after stop_discord_bot() (k6xc).
            loop.run_until_complete(interface.run_forever())
        except Exception as e:
            log_gaia_error(logger, "GAIA-WEB-015", f"Discord bot supervisor ended: {e}")
        finally:
            loop.close()

    thread = threading.Thread(target=run_bot, daemon=True, name="discord-bot")
    thread.start()

    logger.info("Discord bot started in background thread (with watchdog)")
    return True


def stop_discord_bot():
    """Stop the Discord bot deliberately: run_forever() stops retrying."""
    global _bot, _bot_loop, _stop_requested
    _stop_requested = True
    _set_conn_state("stopped", next_retry_at=None)
    if _stop_event is not None and _stop_event_loop is not None and not _stop_event_loop.is_closed():
        _stop_event_loop.call_soon_threadsafe(_stop_event.set)  # wake a backoff wait
    if _bot and _bot_loop and not _bot_loop.is_closed():
        try:
            on_bot_loop = asyncio.get_running_loop() is _bot_loop
        except RuntimeError:
            on_bot_loop = False
        if on_bot_loop:
            # Blocking on future.result() here would starve the loop that has
            # to run close() (main.py's lifespan runs on the bot loop).
            _bot_loop.create_task(_bot.close())
        else:
            future = asyncio.run_coroutine_threadsafe(_bot.close(), _bot_loop)
            try:
                future.result(timeout=10.0)  # Wait for clean close
            except Exception as e:
                logger.warning(f"Error during bot close: {e}")
    _bot = None
    _bot_loop = None


def is_bot_ready() -> bool:
    """Check if the Discord bot is connected and ready."""
    global _bot
    return _bot is not None and _bot.is_ready()


def get_discord_status() -> Dict[str, Any]:
    """Return Discord bot connectivity status for the dashboard."""
    global _bot, _bot_loop
    now = time.time()
    conn = {
        "attempts": _conn.get("attempts", 0),
        "failures": _conn.get("failures", 0),
        "last_error": _conn.get("last_error"),
        "state_age_s": round(now - _conn["since"], 1) if _conn.get("since") else None,
        "next_retry_in_s": (round(max(0.0, _conn["next_retry_at"] - now), 1)
                            if _conn.get("next_retry_at") else None),
    }
    connected = _bot is not None and _bot.is_ready()
    if not connected:
        state = _conn.get("state", "not_started")
        if state == "ready":  # gateway dropped and on_disconnect hasn't fired yet
            state = "disconnected"
        return {"connected": False, "status": state, "user": None, "guilds": 0, **conn}
    return {
        "connected": True,
        "status": "ready",
        "user": str(_bot.user) if _bot.user else None,
        "guilds": len(_bot.guilds) if _bot.guilds else 0,
        "latency_ms": round(_bot.latency * 1000, 1) if _bot.latency and math.isfinite(_bot.latency) else None,
        **conn,
    }


def change_presence_from_external(activity_name: str, status_str: str | None = None):
    """Change bot presence from an external event loop (e.g. uvicorn).

    This is the safe way to call change_presence from the /presence endpoint.
    """
    global _bot, _bot_loop
    if not _bot or not _bot.is_ready():
        raise RuntimeError("Bot not connected")

    import discord as _discord

    status_map = {
        "idle": _discord.Status.idle,
        "online": _discord.Status.online,
        "dnd": _discord.Status.dnd,
        "invisible": _discord.Status.invisible,
    }
    effective_status = status_map.get(status_str, _discord.Status.online)

    async def _change():
        if effective_status == _discord.Status.invisible:
            await _bot.change_presence(status=effective_status, activity=None)
        else:
            await _bot.change_presence(
                status=effective_status,
                activity=_discord.Activity(type=_discord.ActivityType.watching, name=activity_name),
            )

    _run_on_bot_loop(_change(), timeout=10.0)
