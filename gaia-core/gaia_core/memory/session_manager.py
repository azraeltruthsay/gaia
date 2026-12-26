import os
import glob
import json
import re
import logging
import threading
import uuid
from typing import Any, List, Dict, Optional
from datetime import datetime, timedelta, timezone
from gaia_core.config import Config

# Import the specialist tools the manager will orchestrate
from gaia_core.memory.conversation.summarizer import ConversationSummarizer
from gaia_core.memory.conversation.keywords import ConversationKeywordExtractor
from gaia_core.memory.conversation.archiver import ConversationArchiver
from gaia_core.utils.output_router import _strip_think_tags_robust

# 8xr4.19: the "[Core]" / "[Prime]" mind tag is UI decoration on the streamed
# reply. Persisted into history it becomes something the models imitate — a
# Prime reply came back as "[Prime]\n[Core]\nYes — ...".
_MIND_TAG_RE = re.compile(r"^\s*(?:\[(?:Core|Prime|Groq|Oracle|Nano|Lite)\]\s*)+")


def _strip_mind_tag(content: str) -> str:
    return _MIND_TAG_RE.sub("", content or "", count=1)


logger = logging.getLogger("GAIA.SessionManager")

_lock = threading.Lock()  # Prevents file corruption from simultaneous writes

class Session:
    """
    A dedicated data class to hold the state for a single conversation session.
    Using a class instead of a raw dictionary improves code clarity and robustness.
    """

    def __init__(self, session_id: str, persona: str = "default"):
        self.session_id: str = session_id
        self.persona: str = persona
        self.history: List[Dict] = []
        self.meta: Dict = {}
        self.created_at: datetime = datetime.now(timezone.utc)

    def to_dict(self) -> Dict:
        """Serializes the session object to a dictionary for JSON storage."""
        return {
            "session_id": self.session_id,
            "persona": self.persona,
            "history": self.history,
            "meta": self.meta,
            "created_at": self.created_at.isoformat()
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'Session':
        """Deserializes a dictionary from the state file back into a Session object."""
        session = cls(session_id=data["session_id"], persona=data.get("persona", "default"))
        session.history = data.get("history", [])
        session.meta = data.get("meta", {})
        try:
            # Handle ISO format strings for datetime objects
            session.created_at = datetime.fromisoformat(data.get("created_at", datetime.now(timezone.utc).isoformat()))
        except (TypeError, ValueError):
            logger.warning(f"Could not parse 'created_at' for session {session.session_id}, using current time.")
            session.created_at = datetime.now(timezone.utc)
        return session

    def last_message_timestamp(self):
        """Return the timestamp of the most recent message, or None."""
        for msg in reversed(self.history):
            ts_str = msg.get("timestamp")
            if ts_str:
                try:
                    return datetime.fromisoformat(ts_str)
                except (TypeError, ValueError):
                    pass
        return None


def _since_last_reply(history: list) -> list:
    """The people's turns after her last reply, oldest first (tool results
    and other non-conversational turns left out)."""
    out = []
    for t in reversed(history):
        if t.get("role") == "assistant":
            break
        if t.get("role") == "user" and not (t.get("meta") or {}).get("tool") and (t.get("content") or "").strip():
            out.append(t)
    return list(reversed(out))


def _keep_after_archive(max_active: int, default: int = 8) -> int:
    try:
        n = int(os.getenv("SESSION_KEEP_AFTER_ARCHIVE", str(default)))
    except ValueError:
        return default
    return max(2, min(n, max_active - 2))


class SessionManager:
    """
    Manages loading, saving, and accessing all persistent conversation sessions.
    This is the single source of truth for conversation state, designed to be
    process-safe and to orchestrate long-term memory functions.
    """

    def __init__(self, config: Config, llm=None, embed_model=None):
        self.config = config
        
        # Authoritative paths from centralized config
        shared_dir = getattr(config, "SHARED_DIR", "/shared")
        self.state_file = os.path.join(shared_dir, "sessions.json")
        self.last_activity_file = os.path.join(shared_dir, "last_activity.timestamp")
        self.chat_log_dir = os.path.join(getattr(config, "LOGS_DIR", "/logs"), "chat_history")
        
        self.sessions: Dict[str, Session] = self._load_state()

        # Initialize the specialist tools the manager will use
        self.summarizer = ConversationSummarizer(llm=llm, embed_model=embed_model)
        self.keyword_extractor = ConversationKeywordExtractor()
        self.archiver = ConversationArchiver(config)

        # Define the threshold for when to trigger long-term memory processing
        self.max_active_messages = 20
        # The messages kept on screen after archiving. Every finished exchange
        # is already in the conversation record (ConversationMemory) the moment
        # she replies, so what the trim cuts stays searchable (jqjb). 8 = the
        # last 4 exchanges; SESSION_KEEP_AFTER_ARCHIVE changes it (2..max-2).
        self.keep_after_archive = _keep_after_archive(self.max_active_messages)
        logger.info(f"SessionManager initialized. Found {len(self.sessions)} existing sessions at {self.state_file}")

    def _load_state(self) -> Dict[str, Session]:
        """Loads all sessions from the central state file in a thread-safe manner."""
        with _lock:
            try:
                if os.path.exists(self.state_file):
                    with open(self.state_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        logger.info(f"💾 Loading {len(data)} sessions from {self.state_file}")
                        return {sid: Session.from_dict(sdata) for sid, sdata in data.items()}
            except (json.JSONDecodeError, IOError) as e:
                logger.error(f"❌ Could not load state file {self.state_file}. Starting fresh. Error: {e}")
        return {}

    @staticmethod
    def _sanitize_for_json(obj):
        """Recursively convert non-serializable objects to strings."""
        if isinstance(obj, dict):
            return {k: SessionManager._sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [SessionManager._sanitize_for_json(v) for v in obj]
        if isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        # Generators, objects, etc. — force to string
        return str(obj)

    def _save_state(self):
        """Saves the current state of all sessions to the file in a thread-safe manner."""
        with _lock:
            try:
                # Ensure the directory exists before writing
                os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
                with open(self.state_file, 'w', encoding='utf-8') as f:
                    # Serialize all session objects into a dictionary before saving
                    data_to_save = {sid: session.to_dict() for sid, session in self.sessions.items()}
                    data_to_save = self._sanitize_for_json(data_to_save)
                    json.dump(data_to_save, f, indent=2)
                    logger.debug(f"💾 Session state saved to {self.state_file}")
            except IOError as e:
                logger.error(f"❌ Could not save state file {self.state_file}. Error: {e}")

    def get_or_create_session(self, session_id: str, persona: str = "default") -> Session:
        """Retrieves a session by ID or creates a new one if it doesn't exist."""
        if session_id not in self.sessions:
            logger.info(f"✨ Creating new persistent session: {session_id} with persona '{persona}'")
            self.sessions[session_id] = Session(session_id, persona)
            self._save_state()  # Save immediately after creation
        return self.sessions[session_id]

    def add_message(self, session_id: str, role: str, content: str, meta: Dict = None,
                    speaker: Optional[str] = None):
        """Adds a message and checks if it's time to create a long-term memory.

        Every turn gets a stable ``id`` (Phase 0): without one, CFR's blurred-turn
        breadcrumb + expand_context paging cannot recover a turn (conversation_cfr
        omits id-less turns). ``meta`` carries optional structured provenance for
        non-conversational turns (e.g. tool results: tool/action/title/url).
        ``speaker`` names who said a channel message when it isn't the one
        being handled now (a message heard while she was asleep).
        """
        if role == "assistant":
            content = _strip_mind_tag(_strip_think_tags_robust(content))
            # A note to herself ("THOUGHT_SEED: ...") is cut from the stream but
            # several reply paths keep the raw text; kept, she copies it into
            # every following reply (2026-11-19, three in a row on Discord).
            try:
                from gaia_core.cognition.reply_scrub import SeedLineFilter
                _seeds = SeedLineFilter()
                content = (_seeds.feed(content) + _seeds.flush()).lstrip("\n")
            except Exception:
                logger.debug("seed-line scrub failed", exc_info=True)
            # 0ait: an approval card is kept as one line; whole, she copies it.
            try:
                from gaia_core.cognition.approval_reply import compact
                content = compact(content)
            except Exception:
                logger.debug("approval card compaction failed", exc_info=True)
            try:   # un85: a stopped (!abort) turn is kept as stopped, not as a failure
                from gaia_core.models.turn_context import aborted
                if aborted(session_id):
                    from gaia_core.cognition.stop_turn import stopped_record
                    content = stopped_record(content)
            except Exception:
                logger.debug("stopped-turn record failed", exc_info=True)
            if not content.strip():
                logger.warning(f"Skipping empty assistant message for session '{session_id}' (was only think tags)")
                return
        if role == "user":
            # Kept as words: chat-template and tool markup in what someone
            # said (a message heard in a channel included) is made inert.
            try:
                from gaia_common.utils.untrusted import defuse
                content = defuse(content or "")
            except Exception:
                logger.debug("defuse unavailable", exc_info=True)
            # kkij: in a group channel, each line says who said it.
            try:
                from gaia_common.utils.people import channel_speaker, is_channel
                who = speaker or (channel_speaker(session_id) if is_channel(session_id) else "")
                if is_channel(session_id) and who and not content.startswith(who + ": "):
                    content = f"{who}: {content}"
            except Exception:
                logger.debug("channel speaker unavailable", exc_info=True)
        session = self.get_or_create_session(session_id)
        turn: Dict[str, Any] = {
            "id": f"m{uuid.uuid4().hex[:8]}",
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if meta:
            turn["meta"] = meta
        session.history.append(turn)
        logger.debug(f"💬 Added '{role}' message to session '{session_id}'. History length: {len(session.history)}")

        # Update Markdown chat log for human/AI readability
        self._update_markdown_log(session_id, role, content)

        # Everything people said since her last reply, in order: in a channel
        # she follows, most messages aren't answered one by one, and keeping
        # only the last one lost the rest (#gamedev, 2026-12-08).
        # Each earlier one is kept as heard; the latest pairs with her reply.
        _pending = _since_last_reply(session.history[:-1]) if role == "assistant" else []
        _said = _pending[-1]["content"] if _pending else ""
        if _pending[:-1]:
            try:
                self._keep_heard(session_id, _pending[:-1])
            except Exception:
                logger.debug("Keeping heard messages failed (non-fatal)", exc_info=True)

        # Index completed exchanges for session RAG retrieval
        if role == "assistant" and _said:
            try:
                from gaia_core.memory.session_history_indexer import SessionHistoryIndexer
                indexer = SessionHistoryIndexer.instance(session_id)
                turn_idx = len(session.history) // 2 - 1
                indexer.index_turn(turn_idx, _said, session.history[-1].get("content", ""))
            except Exception as e:
                logger.warning(f"Session indexing failed (non-fatal): {e}")

        # 6qzb: the palace's read-only record of the conversation. Written
        # here, by code, and nowhere else (no tool writes it). The user turn
        # is the latest one, past any tool-result turns in between.
        if role == "assistant" and not (meta or {}).get("unprompted"):
            _user = _said
            if _user:
                try:
                    from gaia_common.utils.conversation_memory import ConversationMemory
                    ConversationMemory().record_exchange(session_id, _user, content, ts=turn["timestamp"])
                    from gaia_common.utils.conversation_memory import recorded
                    from gaia_common.utils.people import PeopleRegistry
                    if recorded(session_id):
                        PeopleRegistry().note_claim(session_id, _user)   # 751u
                except Exception:
                    logger.debug("Conversation record failed (non-fatal)", exc_info=True)

        # Check if the conversation is long enough to be archived
        if len(session.history) >= self.max_active_messages:
            # wj5b: after the reply, not inside it. The summary is a model call
            # (15 s of 503s from a standby Prime held a reply on 2026-11-11).
            self._archive_soon(session_id)
            self._save_state()
        else:
            # If not archiving, just save the new message to the state file
            self._save_state()

    def drop_raw_tool_call_reply(self, session_id: str) -> bool:
        """vdaj: the slim path keeps its reply before the stream path sees the
        tool call in it; the stream path then keeps the reply after the tool.
        Both stayed, so one exchange took two assistant turns, one of them raw
        call markup, and CFR's last-N window reached back less far. Drop the
        raw one (the latest turn, an assistant turn holding call markup)."""
        session = self.sessions.get(session_id)
        if not session or not session.history:
            return False
        last = session.history[-1]
        text = last.get("content") or ""
        if last.get("role") != "assistant" or not any(
                m in text for m in ("<tool_call>", "<|tool>", "<|tool|>", "<tool_calling:")):
            return False
        session.history.pop()
        return True

    # ── Tool-result ledger (231 Phase 1) ───────────────────────────────────
    # Tool/fetch results are emitted to the user but never become durable turns,
    # so a later "what's its name / the link?" has nothing to ground on and GAIA
    # confabulates. The ledger keeps a small, always-in-context record of what was
    # recently surfaced via tools (provenance + gist), independent of the CFR
    # working set — so meta/reference follow-ups resolve even when CFR blurs the
    # content turn. (First-class tool TURNS folded into CFR are Phase 2.)
    TOOL_LEDGER_MAX = 5

    TOOL_BODY_MAX = 6000  # pageable full-ish body kept per ledger entry (Phase 2)

    def record_tool_result(self, session_id: str, tool: str, action: str = "",
                           title: str = "", url: str = "", source: str = "",
                           gist: str = "", body: str = "") -> Dict:
        """Record a tool result's provenance + gist in the session's tool ledger.

        ``gist`` is the short always-in-context summary; ``body`` is the fuller
        text kept for on-demand recall via expand_context(id=<entry id>) — it is
        NOT injected into every prompt (Phase 2 pageable backing store).
        """
        session = self.get_or_create_session(session_id)
        ledger = session.meta.setdefault("tool_ledger", [])
        _body = " ".join((body or "").split())[: self.TOOL_BODY_MAX]
        if not gist and _body:
            gist = _body  # derive the short summary from the body when not given
        entry = {
            "id": f"tl{uuid.uuid4().hex[:8]}",
            "tool": tool,
            "action": action,
            "title": (title or "").strip()[:200],
            "url": (url or "").strip()[:500],
            "source": (source or "").strip()[:120],
            "gist": " ".join((gist or "").split())[:300],
            "body": _body,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        ledger.append(entry)
        # Keep only the most recent TOOL_LEDGER_MAX entries.
        if len(ledger) > self.TOOL_LEDGER_MAX:
            del ledger[: len(ledger) - self.TOOL_LEDGER_MAX]
        self._save_state()
        logger.debug(f"🔧 Recorded tool result in ledger for '{session_id}': {tool}/{action} title={entry['title'][:40]!r}")
        return entry

    def get_tool_ledger(self, session_id: str, n: int = TOOL_LEDGER_MAX) -> List[Dict]:
        """Return the most recent tool-result ledger entries (newest last)."""
        session = self.sessions.get(session_id)
        if not session:
            return []
        return list(session.meta.get("tool_ledger", []))[-n:]

    def get_tool_ledger_entry(self, session_id: str, entry_id: str) -> Dict:
        """Look up one tool-ledger entry by its id (for expand_context recall)."""
        session = self.sessions.get(session_id)
        if not session or not entry_id:
            return None
        for e in session.meta.get("tool_ledger", []):
            if str(e.get("id")) == str(entry_id):
                return e
        return None

    def _update_markdown_log(self, session_id: str, role: str, content: str):
        """Append a message to the session's Markdown chat log."""
        try:
            # Use centralized log path
            log_path = os.path.join(self.chat_log_dir, f"{session_id}.md")
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            header = f"### {role.upper()} ({ts})"
            
            with open(log_path, 'a', encoding='utf-8') as f:
                # If file is empty, add a header
                if os.path.getsize(log_path) == 0:
                    f.write(f"# Session History: {session_id}\n\n")
                
                f.write(f"{header}\n\n{content}\n\n---\n\n")
        except Exception as e:
            logger.warning(f"Could not update Markdown log for {session_id}: {e}")

    def _keep_heard(self, session_id: str, turns: list) -> int:
        """Messages she heard and didn't answer: each into her conversation
        memory and her session index, as heard."""
        from gaia_common.utils.conversation_memory import ConversationMemory, HEARD_REPLY
        from gaia_core.memory.session_history_indexer import SessionHistoryIndexer
        memory, index = ConversationMemory(), SessionHistoryIndexer.instance(session_id)
        # A heard message is kept when she next replies and again when it's
        # trimmed from the window: the same record twice (15 in one channel,
        # 2026-12-11). Same message and time = same id, so it's kept once.
        known = memory._ids(memory._path(session_id))
        kept = 0
        for t in turns:
            if memory.record_exchange(session_id, t["content"], HEARD_REPLY, ts=t.get("timestamp"),
                                      _known=known):
                index.index_turn(-1, t["content"], HEARD_REPLY)
                kept += 1
        return kept

    def _keep_unanswered(self, session_id: str, cut: list) -> int:
        """People's messages in `cut` after her last reply there: once trimmed,
        no reply of hers will carry them into memory, so they're kept now."""
        return self._keep_heard(session_id, _since_last_reply(cut))

    def _archive_soon(self, session_id: str) -> None:
        """Archive in the background, one at a time per session."""
        busy = self.__dict__.setdefault("_archiving", set())
        if session_id in busy:
            return
        busy.add(session_id)

        def _run():
            try:
                self.summarize_and_archive(session_id)
            finally:
                busy.discard(session_id)

        threading.Thread(target=_run, daemon=True, name=f"archive-{session_id[:24]}").start()

    def summarize_and_archive(self, session_id: str):
        """
        Orchestrates the specialists to process a session's history,
        create a long-term memory, and then clear the active history.
        """
        session = self.get_or_create_session(session_id)
        if not session.history:
            logger.warning(f"Attempted to archive session '{session_id}', but history is empty.")
            return

        try:
            logger.info(f"🗃️ Session '{session_id}' reached message limit. Creating long-term memory.")

            # 1. Delegate to the Summarizer; build a compact packet snapshot to ground the summary
            try:
                from gaia_core.utils.packet_builder import build_packet_snapshot
                packet_snapshot = build_packet_snapshot(session_id=session.session_id, persona_id=session.persona, original_prompt=session.history[-1]['content'] if session.history else '')
            except Exception:
                packet_snapshot = None
            summary = self.summarizer.generate_summary(session.history, packet=packet_snapshot)

            # 2. Delegate to the Keyword Extractor
            keywords = self.keyword_extractor.extract_keywords(session.history)

            # 3. Delegate to the Archiver
            self.archiver.archive_conversation(
                session_id=session.session_id,
                persona=session.persona,
                messages=session.history,
                summary=summary,
                keywords=keywords
            )

            # 3.5 Keep what people said that she didn't answer and that the
            # trim below would cut: her memory and her index get it as heard.
            try:
                self._keep_unanswered(session_id, session.history[:-self.keep_after_archive])
            except Exception:
                logger.debug("Keeping unanswered messages failed (non-fatal)", exc_info=True)
            # The session index carries on across the trim (it was wiped here,
            # so nothing older than ~20 messages could come back by relevance);
            # a dated copy is kept.
            try:
                from gaia_core.memory.session_history_indexer import SessionHistoryIndexer
                SessionHistoryIndexer.instance(session_id).snapshot()
            except Exception:
                logger.debug("Session vector index snapshot failed (non-fatal)", exc_info=True)

            # 3.6 Curate notable conversations for knowledge examples
            try:
                from gaia_core.cognition.conversation_curator import ConversationCurator
                curator = ConversationCurator()
                curator.curate(session.session_id, session.history)
            except Exception:
                logger.debug("Conversation curation failed (non-fatal)", exc_info=True)

            # 4. Trim to the recent turns. This used to clear all of it: every 20 messages she
            # forgot the conversation mid-sentence ("who was his true love?" right after King
            # Arthur's sword had no Arthur left to refer to, 2026-11-05).
            session.history = session.history[-self.keep_after_archive:]
            logger.info(f"✅ Active history for session '{session_id}' trimmed to recent turns after archiving.")

        except Exception as e:
            logger.error(f"❌ Failed to archive session '{session_id}': {e}", exc_info=True)
        finally:
            # Always save the state. This persists the trimmed history.
            self._save_state()

    def get_session_meta(self, session_id: str, key: str, default=None):
        """Retrieve a metadata value from a session's meta dict."""
        session = self.get_or_create_session(session_id)
        return session.meta.get(key, default)

    def set_session_meta(self, session_id: str, key: str, value):
        """Store a metadata value in a session's meta dict and persist."""
        session = self.get_or_create_session(session_id)
        session.meta[key] = value
        self._save_state()

    def get_history(self, session_id: str) -> List[Dict]:
        """Returns the full message history for a given session."""
        session = self.get_or_create_session(session_id)
        return session.history

    def reset_session(self, session_id: str):
        """Deletes a session from the state, effectively resetting it."""
        if session_id in self.sessions:
            logger.info(f"🔄 Resetting session: {session_id}")
            del self.sessions[session_id]
            self._save_state()
        else:
            logger.warning(f"Attempted to reset non-existent session: {session_id}")

    def sanitize_sessions(
        self,
        vector_dir: str = "data/shared/session_vectors",
        max_age_days: int = 7,
        max_active_messages: int = 0,
    ) -> Dict[str, int]:
        """
        Clean up stale, orphaned, and test session artifacts.
        """
        counts = {"sessions_purged": 0, "vectors_purged": 0, "smoke_purged": 0}
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)

        # ── Step 1: Purge test/smoke sessions from in-memory state ──
        to_remove = []
        for sid in list(self.sessions.keys()):
            if sid.startswith("smoke-test-") or sid.startswith("test-"):
                to_remove.append(sid)
            elif self.sessions[sid].created_at < cutoff and not self.sessions[sid].history:
                to_remove.append(sid)

        for sid in to_remove:
            del self.sessions[sid]
            counts["sessions_purged"] += 1
            logger.info(f"Sanitize: removed session '{sid}'")

        # ── Step 2: Clean vector files ──
        if os.path.isdir(vector_dir):
            active_sids = set(self.sessions.keys())
            for vec_file in glob.glob(os.path.join(vector_dir, "*.json")):
                basename = os.path.basename(vec_file)
                vec_sid = basename.replace(".json", "")

                is_smoke = vec_sid.startswith("smoke-test-")
                is_test = vec_sid.startswith("test-")
                is_orphan = vec_sid not in active_sids

                if is_smoke or is_test:
                    try:
                        os.remove(vec_file)
                        counts["smoke_purged"] += 1
                        logger.info(f"Sanitize: deleted smoke/test vector {basename}")
                    except OSError as e:
                        logger.warning(f"Sanitize: could not delete {basename}: {e}")
                elif is_orphan:
                    try:
                        os.remove(vec_file)
                        counts["vectors_purged"] += 1
                        logger.info(f"Sanitize: deleted orphaned vector {basename}")
                    except OSError as e:
                        logger.warning(f"Sanitize: could not delete {basename}: {e}")

        # ── Step 3: Persist cleaned state ──
        if counts["sessions_purged"] > 0:
            self._save_state()

        logger.info(
            f"Session sanitization complete: "
            f"{counts['sessions_purged']} sessions purged, "
            f"{counts['vectors_purged']} orphaned vectors removed, "
            f"{counts['smoke_purged']} smoke/test vectors removed"
        )
        return counts

    def record_last_activity(self):
        """
        Updates a timestamp file with the current time.
        This serves as a signal to the GIL that the system is not idle.
        """
        with _lock:  # Use the same lock to prevent race conditions
            try:
                os.makedirs(os.path.dirname(self.last_activity_file), exist_ok=True)
                with open(self.last_activity_file, 'w', encoding='utf-8') as f:
                    f.write(datetime.now(timezone.utc).isoformat())
                logger.debug(f"Timestamp updated in {self.last_activity_file}")
            except IOError as e:
                logger.error(f"❌ Could not write to last activity file {self.last_activity_file}: {e}")
