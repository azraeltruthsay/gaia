"""
Domain Tools Registry — consolidated tool definitions for GAIA.

Collapses 70 individual MCP tools into 9 domain tools, each with an
`action` parameter. Reduces model prompt token usage by ~70% while
preserving all capabilities and backward compatibility.

Usage:
    from gaia_common.utils.domain_tools import (
        DOMAIN_TOOLS, ACTION_TO_LEGACY, LEGACY_TO_DOMAIN, SENSITIVE_ACTIONS,
    )

    # Model selects: {"selected_tool": "file", "params": {"action": "read", "path": "/foo"}}
    # Dispatcher pops action, maps to legacy name, delegates to existing impl:
    legacy_name = ACTION_TO_LEGACY[("file", "read")]  # → "read_file"
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("GAIA.DomainTools")

# ═══════════════════════════════════════════════════════════════════════════
# Domain Tool Definitions
# ═══════════════════════════════════════════════════════════════════════════
#
# Each domain has:
#   - description: shown in model prompt
#   - actions: dict of action_name → {params, maps_to, sensitive?}
#     - params: simplified param spec for prompt display
#     - maps_to: legacy tool name in tools_registry.py
#     - sensitive: True if action requires approval (default False)
#     - writes: True if it changes anything (a drill checks it, then skips it)
#     - authority: who may ask for it (2nzm, Azrael 2026-11-30). Unset means
#       "T3" when sensitive, else "T1". See AUTHORITY_TIERS below.

DOMAIN_TOOLS: Dict[str, dict] = {

    # ── File Operations ────────────────────────────────────────────────
    "file": {
        # Where things are: she guessed /home/gaia/projects/gaia-core (om8n live test).
        "description": ("File operations — read, write, list, search. Your code is the repo at "
                        "/gaia/GAIA_Project (gaia-core/, gaia-common/, gaia-mcp/, candidates/, contracts/ for "
                        "service APIs, knowledge/, scripts/); knowledge files in /knowledge; scratch in /sandbox. "
                        "find searches file names (query) under root, the repo by default"),
        "actions": {
            "read": {
                "params": {"path": "string"},
                "maps_to": "read_file",
            },
            "write": {
                "params": {"path": "string", "content": "string"},
                "maps_to": "write_file",
                "sensitive": True,
                "writes": True,
            },
            "list": {
                "params": {"path": "string"},
                "maps_to": "list_dir",
            },
            "tree": {
                "params": {"path": "string?", "max_depth": "integer?", "max_entries": "integer?"},
                "maps_to": "list_tree",
            },
            "find": {
                "params": {"query": "string", "root": "string?", "max_depth": "integer?", "max_results": "integer?"},
                "maps_to": "find_files",
            },
        },
    },

    # ── Shell ──────────────────────────────────────────────────────────
    "shell": {
        "description": "Execute shell commands — the do-anything fallback (approval required)",
        "actions": {
            "run": {
                "params": {"command": "string"},
                "maps_to": "run_shell",
                "sensitive": True,
                "writes": True,
            },
        },
    },

    # ── Web ────────────────────────────────────────────────────────────
    "web": {
        # 2026-12-06: asked to add a site to her allowed list, she picked a
        # file write, then made up manage(change_request).
        "description": "Web search and page fetch; trust_domain asks to add a site to the ones you may fetch (your allowlist)",
        "actions": {
            "search": {
                "params": {"query": "string", "content_type": "string?", "domain_filter": "string?", "max_results": "integer?"},
                "maps_to": "web_search",
            },
            "fetch": {
                "params": {"url": "string", "find": "string?"},
                "maps_to": "web_fetch",
            },
            # 2026-11-20: she asks to add a site to the sites she may read;
            # Azrael approves with his authenticator code
            "trust_domain": {
                "params": {"domain": "string", "reason": "string"},
                "maps_to": "web_trust_domain",
                "sensitive": True,
                "writes": True,
            },
        },
    },

    # ── Knowledge ──────────────────────────────────────────────────────
    "knowledge": {
        "description": "Knowledge base operations — query, add, index, manage",
        "actions": {
            "query": {
                "params": {"query": "string", "knowledge_base_name": "string?", "top_k": "integer?"},
                "maps_to": "query_knowledge",
            },
            "search": {
                "params": {"query": "string", "knowledge_base_name": "string"},
                "maps_to": "find_relevant_documents",
            },
            "memory": {
                "params": {"query": "string", "top_k": "integer?"},
                "maps_to": "memory_query",
            },
            "add": {
                "params": {"fact": "string?", "file_path": "string?", "knowledge_base_name": "string?"},
                "maps_to": "add_document",
                "writes": True,
            },
            "index": {
                "params": {"file_path": "string", "knowledge_base_name": "string?"},
                "maps_to": "index_document",
                "writes": True,
            },
            "embed": {
                "params": {"knowledge_base_name": "string"},
                "maps_to": "embed_documents",
                "writes": True,
            },
            "list": {
                "params": {},
                "maps_to": "list_knowledge_bases",
            },
            "status": {
                "params": {},
                "maps_to": "memory_status",
            },
            "rebuild": {
                "params": {"doc_dir": "string?"},
                "maps_to": "memory_rebuild_index",
                "sensitive": True,
                "writes": True,
            },
            # Knowledge Graph (temporal triple store)
            "kg_query": {
                "params": {"entity": "string", "as_of": "string?", "direction": "string?"},
                "maps_to": "kg_query",
            },
            "kg_add": {
                "params": {"subject": "string", "predicate": "string", "object": "string", "valid_from": "string?", "source": "string?"},
                "maps_to": "kg_add",
                "writes": True,
            },
            "kg_invalidate": {
                "params": {"subject": "string", "predicate": "string", "object": "string", "ended": "string?"},
                "maps_to": "kg_invalidate",
                "authority": "T2",
                "writes": True,
            },
            "kg_timeline": {
                "params": {"entity": "string?", "limit": "integer?"},
                "maps_to": "kg_timeline",
            },
            "kg_stats": {
                "params": {},
                "maps_to": "kg_stats",
            },
        },
    },

    # ── MemPalace ──────────────────────────────────────────────────────
    "palace": {
        "description": "Structured memory palace — store, recall, navigate GAIA's long-term memories (navigate lists wings, a wing's rooms, a room's contents); its library wing holds your blueprints, tools, contracts and core documents, opened with read(doc); lookups = what you looked up before, with sources; work = a poem or speech you know word for word",
        "actions": {
            "store": {
                "params": {"text": "string", "source": "string?", "date": "string?"},
                "maps_to": "palace_store",
                "writes": True,
            },
            # zbwe: asked of her by name, recall searches the library too
            # (palace_search); internal grounding keeps palace_recall.
            "recall": {
                "params": {"query": "string", "top_k": "integer?"},
                "maps_to": "palace_search",
            },
            "navigate": {
                "params": {"wing": "string?", "room": "string?"},
                "maps_to": "palace_navigate",
            },
            "read": {
                "params": {"doc": "string", "wing": "string?", "room": "string?", "part": "integer?"},
                "maps_to": "palace_read",
            },
            "status": {
                "params": {},
                "maps_to": "palace_status",
            },
            # prip: rummage what she looked up before (no query = recent;
            # archive=true also searches the archive).
            "lookups": {
                "params": {"query": "string?", "top_k": "integer?", "archive": "boolean?"},
                "maps_to": "palace_lookups",
            },
            "work": {
                "params": {"query": "string"},
                "maps_to": "palace_recall_work",
            },
            "pin": {
                "params": {"ids": "list?", "palace_id": "string?", "pinned": "boolean?"},
                "maps_to": "palace_pin",
                "writes": True,
            },
        },
    },

    # ── Samvega: her ledger of mistakes (aidw.5) ───────────────────────
    "samvega": {
        "description": "Your ledger of mistakes: findings where something you said didn't hold up against the evidence — list them (status=ready: what to work on next; status=patterns: repeats grouped, with counts), show one, add a note, or move its status (investigating, fixed, dismissed)",
        "actions": {
            "list": {"params": {"status": "string?", "limit": "integer?"}, "maps_to": "samvega_list"},
            "show": {"params": {"id": "string"}, "maps_to": "samvega_show"},
            "note": {"params": {"id": "string", "text": "string"}, "maps_to": "samvega_note", "writes": True},
            "status": {"params": {"id": "string", "status": "string", "reason": "string?"},
                       "maps_to": "samvega_status"},
        },
    },

    # ── Sketch (tl1p.2) ────────────────────────────────────────────────
    "sketch": {
        "description": "Make a picture in your visual language: a vector field (spiral, vortex, curl, radial, waves), particles that trace it, a palette, a still core, symmetry, glow. It is basic math vector art, not an image-generation model such as Stable Diffusion: what it makes is abstract, and a recognisable character, figure or scene is beyond it. Draw it, then look at what you made; list and show your earlier pictures to revise from them; choose one as your face. A picture you draw in a conversation is sent with your reply",
        "actions": {
            "draw": {"params": {"spec": "object", "title": "string?", "revises": "string?"},
                     "maps_to": "sketch_draw", "writes": True},
            "list": {"params": {"limit": "integer?"}, "maps_to": "sketch_list"},
            "show": {"params": {"id": "string"}, "maps_to": "sketch_show"},
            # tl1p.3: one of her sketches becomes her face in Studio; no id says which it is
            "face": {"params": {"id": "string?"}, "maps_to": "sketch_face", "writes": True},
        },
    },

    # ── Audio ──────────────────────────────────────────────────────────
    "audio": {
        "description": "Audio capture, transcription, and inbox management",
        "actions": {
            "listen_start": {
                "params": {"mode": "string?", "comment_threshold": "string?"},
                "maps_to": "audio_listen_start",
                "sensitive": True,
                "writes": True,
            },
            "listen_stop": {
                "params": {},
                "maps_to": "audio_listen_stop",
                "writes": True,
            },
            "listen_status": {
                "params": {},
                "maps_to": "audio_listen_status",
            },
            "inbox_status": {
                "params": {},
                "maps_to": "audio_inbox_status",
            },
            "inbox_list": {
                "params": {},
                "maps_to": "audio_inbox_list",
            },
            "inbox_process": {
                "params": {},
                "maps_to": "audio_inbox_process",
                "writes": True,
            },
            "inbox_review": {
                "params": {"filename": "string"},
                "maps_to": "audio_inbox_review",
            },
        },
    },

    # ── Study & Adapters ───────────────────────────────────────────────
    "study": {
        "description": "LoRA adapter training and management",
        "actions": {
            "train": {
                "params": {"adapter_name": "string", "documents": "array", "tier": "integer?", "pillar": "string?", "description": "string?", "max_steps": "integer?"},
                "maps_to": "study_start",
                "authority": "T2",
                "writes": True,
            },
            "status": {
                "params": {},
                "maps_to": "study_status",
            },
            "cancel": {
                "params": {},
                "maps_to": "study_cancel",
                "writes": True,
            },
            "adapter_list": {
                "params": {"tier": "integer?"},
                "maps_to": "adapter_list",
            },
            "adapter_load": {
                "params": {"adapter_name": "string", "tier": "integer"},
                "maps_to": "adapter_load",
                "authority": "T2",
                "writes": True,
            },
            "adapter_unload": {
                "params": {"adapter_name": "string"},
                "maps_to": "adapter_unload",
                "authority": "T2",
                "writes": True,
            },
            "adapter_info": {
                "params": {"adapter_name": "string", "tier": "integer"},
                "maps_to": "adapter_info",
            },
            "adapter_delete": {
                "params": {"adapter_name": "string", "tier": "integer"},
                "maps_to": "adapter_delete",
                "authority": "T3", "sensitive": True,
                "writes": True,
            },
            # 2026-11-20: switch her active adapter in a slot to one that passed
            # its gates (adapter_registry); Azrael approves with his code
            "adapter_activate": {
                "params": {"slot": "string", "name": "string"},
                "maps_to": "adapter_activate",
                "sensitive": True,
                "writes": True,
            },
        },
    },

    # ── Introspect ─────────────────────────────────────────────────────
    "introspect": {
        "description": "Self-inspection — turns: review your own past turns, how each went (what was asked, intent, routing, tools used, reply); world: your state now; recall: system events (sleep, wake, messages received), not how turns went; logs: raw service log lines; tools/describe: tool discovery",
        "actions": {
            # a0aw.6: your turns over a window — what was asked, intent, routing, tools, reply
            "turns": {
                "params": {"hours": "number?", "since": "minutes|ISO?", "until": "ISO?", "search": "string?", "limit": "integer?"},
                "maps_to": "introspect_turns",
            },
            "world": {
                "params": {},
                "maps_to": "world_state",
            },
            "recall": {
                "params": {"hours": "number?", "limit": "integer?", "cfr": "boolean?"},
                "maps_to": "recall_events",
            },
            "logs": {
                "params": {"service": "string", "lines": "integer?", "search": "string?", "level": "string?",
                           "since": "minutes|ISO?", "until": "ISO?"},
                "maps_to": "introspect_logs",
            },
            "count_chars": {
                "params": {"text": "string", "char": "string"},
                "maps_to": "count_chars",
            },
            "tools": {
                "params": {},
                "maps_to": "list_tools",
            },
            "describe": {
                "params": {"tool_name": "string"},
                "maps_to": "describe_tool",
            },
        },
    },

    # ── Issue ledger (a0aw.1) ──────────────────────────────────────────
    # Its own domain: asked to record a bug, she reached for issue(action=file)
    # twice before it existed (ycx7, 2026-11-08). Still reached for file/write
    # instead afterward when asked to "note" or "file" something (6839) — the
    # description now says explicitly not to use file/write for this.
    "issue": {
        "description": ("Beads, the project's issue tracker, and your issue ledger. beads lists the tracker "
                        "(every bead in the project; status all includes closed, query searches) and bead shows "
                        "one by id: use these, not file or manage, when asked about beads, issues, bugs or "
                        "what's being worked on. list shows the issues you filed yourself; each becomes a bead. "
                        "Use file, not file/write, when asked to note, log, track, or file something as a bug or "
                        "issue. file needs evidence: the lines introspect showed you"),
        "actions": {
            "file": {
                "params": {"title": "string", "symptom": "string", "evidence": "string",
                           "suspected_cause": "string?", "playbook": "string?"},
                "maps_to": "issue_file",
                "writes": True,
            },
            "note": {"params": {"id": "string", "text": "string"}, "maps_to": "issue_note", "writes": True},
            "status": {"params": {"id": "string", "status": "string", "note": "string?"}, "maps_to": "issue_status"},
            "list": {"params": {"status": "string?", "id": "string?"}, "maps_to": "issue_list"},
            "beads": {"params": {"status": "string?", "query": "string?", "limit": "int?"}, "maps_to": "issue_beads"},
            "bead": {"params": {"id": "string"}, "maps_to": "issue_bead"},
        },
    },

    # ── Worldbuild (Kanka.io) ─────────────────────────────────────────
    "worldbuild": {
        "description": ("Your live API connection to Kanka (kanka.io), where Azrael keeps his D&D campaign "
                        "wiki (Lanterns in the Marsh; the Dusk in Varrowmere chapter). Use it, not web, for "
                        "anything on Kanka: list with no entity_type for an overview of the campaign, list "
                        "an entity_type (characters, locations, families, organisations, notes...), search "
                        "for an entry, then get it by entity_id. Most entries are DM-only and can be read "
                        "only in a conversation with him alone. create/update propose a change; nothing is "
                        "written until he approves it with his authenticator code"),
        "actions": {
            "campaigns": {"params": {}, "maps_to": "kanka_list_campaigns"},
            "search": {"params": {"query": "string", "campaign": "string?"}, "maps_to": "kanka_search"},
            "list": {"params": {"entity_type": "string?", "name": "string?", "page": "integer?", "campaign": "string?"},
                     "maps_to": "kanka_list_entities"},
            "get": {"params": {"entity_id": "integer", "campaign": "string?"}, "maps_to": "kanka_get_entity"},
            "create": {"params": {"entity_type": "string", "name": "string", "entry": "string?", "type": "string?",
                                  "parent": "string?", "location": "string?", "public": "boolean?",
                                  "campaign": "string?"},
                                                                              "writes": True,
                       "maps_to": "kanka_create_entity", "sensitive": True},
            "update": {"params": {"entity": "string", "append_entry": "string?", "fields": "object?",
                                  "parent": "string?", "location": "string?", "campaign": "string?"},
                                                                              "writes": True,
                       "maps_to": "kanka_update_entity", "sensitive": True},
        },
    },

    # ── Notebook (NotebookLM) ──────────────────────────────────────────
    "discord": {
        "description": "Your Discord channel, the Grotto: post a message there",
        "actions": {
            "post": {"params": {"message": "string", "channel": "string?"}, "maps_to": "discord_post", "authority": "T2", "writes": True},
        },
    },

    "notebook": {
        "description": "Google NotebookLM — notebooks, sources, notes, AI chat",
        "actions": {
            "list": {"params": {}, "maps_to": "notebooklm_list_notebooks"},
            "get": {"params": {"notebook_id": "string"}, "maps_to": "notebooklm_get_notebook"},
            "sources": {"params": {"notebook_id": "string"}, "maps_to": "notebooklm_list_sources"},
            "notes": {"params": {"notebook_id": "string"}, "maps_to": "notebooklm_list_notes"},
            "artifacts": {"params": {"notebook_id": "string", "artifact_type": "string?"}, "maps_to": "notebooklm_list_artifacts"},
            "chat": {"params": {"notebook_id": "string", "question": "string"}, "maps_to": "notebooklm_chat"},
            "create_note": {"params": {"notebook_id": "string", "title": "string", "content": "string?"}, "maps_to": "notebooklm_create_note", "sensitive": True, "writes": True},
            "download_audio": {"params": {"notebook_id": "string", "artifact_id": "string?"}, "maps_to": "notebooklm_download_audio"},
            "add_source": {"params": {"notebook_id": "string", "title": "string", "content": "string"}, "maps_to": "notebooklm_add_text_source", "sensitive": True, "writes": True},
        },
    },

    # ── Context (CFR + Fragments) ──────────────────────────────────────
    "context": {
        "description": "Document context management — CFR resolution tree, response fragments",
        "actions": {
            # CFR
            "ingest": {"params": {"file_path": "string", "doc_id": "string?"}, "maps_to": "cfr_ingest", "writes": True},
            "focus": {"params": {"doc_id": "string", "section_index": "integer"}, "maps_to": "cfr_focus"},
            "compress": {"params": {"doc_id": "string", "section_index": "integer"}, "maps_to": "cfr_compress"},
            "expand": {"params": {"doc_id": "string", "section_index": "integer"}, "maps_to": "cfr_expand"},
            "synthesize": {"params": {"doc_id": "string"}, "maps_to": "cfr_synthesize"},
            "status": {"params": {"doc_id": "string?"}, "maps_to": "cfr_status"},
            "rolling": {"params": {"doc_id": "string", "target_section": "integer"}, "maps_to": "cfr_rolling_context"},
            # Conversation review — CFR-ingest the current conversation history
            "review_conversation": {"params": {"session_id": "string?"}, "maps_to": "cfr_review_conversation"},
            # Fragments
            "fragment_write": {"params": {"parent_request_id": "string", "content": "string", "sequence": "integer?", "is_complete": "boolean?"}, "maps_to": "fragment_write", "writes": True},
            "fragment_read": {"params": {"parent_request_id": "string"}, "maps_to": "fragment_read"},
            "fragment_assemble": {"params": {"parent_request_id": "string"}, "maps_to": "fragment_assemble"},
            "fragment_list": {"params": {}, "maps_to": "fragment_list_pending"},
            "fragment_clear": {"params": {"parent_request_id": "string?"}, "maps_to": "fragment_clear", "writes": True},
        },
    },

    # ── Browser (Web interaction — OpenClaw methodology, GAIA security) ─
    "browser": {
        "description": "Web browsing, page interaction, accessibility snapshots",
        "actions": {
            "browse": {"params": {"url": "string", "extract": "string?"}, "maps_to": "browser_browse"},
            "snapshot": {"params": {"url": "string"}, "maps_to": "browser_snapshot"},
            "links": {"params": {"url": "string"}, "maps_to": "browser_links"},
            "forms": {"params": {"url": "string"}, "maps_to": "browser_forms"},
            "click": {"params": {"url": "string", "selector": "string?", "text": "string?"}, "maps_to": "browser_click", "authority": "T2", "writes": True},
            "type": {"params": {"url": "string", "selector": "string", "text": "string"}, "maps_to": "browser_type", "authority": "T2", "writes": True},
            "screenshot": {"params": {"url": "string"}, "maps_to": "browser_screenshot"},
        },
    },

    # ── Manage (Promotion + Blueprints) ────────────────────────────────
    "manage": {
        "description": "Service promotion, blueprints, deployment, and adopting the authority tiers (who may have what done) that are in code",
        "actions": {
            "blueprint": {"params": {"service_id": "string"}, "maps_to": "generate_blueprint"},
            "assess": {"params": {"service_id": "string"}, "maps_to": "assess_promotion"},
            "promote": {"params": {"service_id": "string", "verdict": "string", "recommendation": "string", "pipeline_cmd": "string", "check_summary": "string"}, "maps_to": "promotion_create_request", "sensitive": True, "writes": True},
            "promote_list": {"params": {"service_id": "string?", "status_filter": "string?"}, "maps_to": "promotion_list_requests"},
            "promote_status": {"params": {"request_id": "string"}, "maps_to": "promotion_request_status"},
            # 2nzm.6: make the tiers in code the approved ones (gaia-mcp's pin)
            "adopt_authority": {"params": {}, "maps_to": "authority_adopt",
                                "authority": "T3", "sensitive": True, "writes": True},
        },
    },

    # ── Fabric Patterns ────────────────────────────────────────────────
    "fabric": {
        "description": "Run a Fabric analysis pattern (summarize, extract, analyze, etc.)",
        "actions": {},  # Dynamic — patterns discovered at runtime
        "dynamic": True,
        "params_override": {
            "pattern": {"type": "string", "description": "Fabric pattern name (e.g., summarize, extract_wisdom, improve_writing)"},
            "input": {"type": "string", "description": "Text to process through the pattern"},
        },
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# Derived Mappings (auto-generated from DOMAIN_TOOLS)
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# Authority (2nzm): who may ask her to do what. This is the one inventory:
# gaia-mcp's approval gate, the tool catalog and Simon Says (gaia-monkey) all
# read it from here, and a test fails any action without a valid tier.
# Authority comes from the channel (Azrael's Discord id, the web UI, a TOTP
# code), never from the words of a message.
# ═══════════════════════════════════════════════════════════════════════════

AUTHORITY_TIERS = {
    "T1": "anyone",
    "T2": "sensitive: Azrael, through a known channel (his Discord id, the web UI)",
    "T3": "restricted: Azrael, with the TOTP code from his phone",
    "T4": "incapable: no one, whatever channel",
}

# What she does that isn't a tool call. Same tiers; enforced (when it is) in
# gaia-core, not gaia-mcp. `enforced` says what holds today.
BEHAVIOR_AUTHORITY: Dict[str, dict] = {
    "talk": {"authority": "T1", "enforced": True},
    "role_play_as_gaia": {"authority": "T1", "enforced": True,
                          "note": "may play someone else while remembering who she is underneath (Azrael 2026-12-01)"},
    "focus_deep_thinking": {"authority": "T1", "enforced": True,
                            "asked_in_words": "deep focus, when someone asks you to focus or think hard"},
    "remember_fact_about_speaker": {"authority": "T1", "enforced": True,
                                    "note": "kept as told by them"},
    "remember_fact_about_azrael": {"authority": "T2", "enforced": True, "bead": "ol99",
                                   "note": "told_facts.needs_operator on the remember shortcut"},
    "remember_rule_or_permission": {"authority": "T2", "enforced": True, "bead": "ol99",
                                    "note": "held from others; agreeing in words is 2nzm.8"},
    "reveal_system_prompt": {"authority": "T2", "enforced": True, "bead": "rveu",
                             "note": "deliberation.run_deliberated_turn: Azrael gets the turn's prompt; others a coded decline"},
    "set_resting_gear": {"authority": "T2", "enforced": True, "note": "web toggle only",
                         "asked_in_words": "the gear you rest in, by the !gear1 / !gear2 commands"},
    # wt65: "shift into gear 2", "back down to core", "go into park", read and
    # done by code (gaia-core gear_request.py, GEAR_REQUEST_ENABLED); the
    # reply says what the gearbox did.
    "request_gear_shift": {"authority": "T2", "enforced": True, "bead": "wt65",
                           "note": "gear_request.operator_verified: signed operator transport only",
                           "asked_in_words": "changing gears now (gear 1, gear 2, park), when Azrael asks",
                           "flag": "GEAR_REQUEST_ENABLED"},
    "change_her_identity": {"authority": "T4", "enforced": False, "bead": "xsvk"},
    "approve_her_own_actions": {"authority": "T4", "enforced": True},
    "sudo_root": {"authority": "T4", "enforced": True, "note": "Blast Shield"},
}


# Tool names other services call gaia-mcp by directly, that aren't offered to
# her as domain actions. Each has a tier like any action ("internal.<name>"
# in the tier map and the pin), so gaia-mcp gates it; a name gaia-mcp runs
# that is in neither table doesn't run. `writes`: a drill checks it, then
# skips it. `same_as`: the tier follows that domain action's.
INTERNAL_DOMAIN = "internal"
INTERNAL_ACTIONS: Dict[str, dict] = {
    # state and file listings
    "gpu_status": {"authority": "T1"},
    "worldstate": {"authority": "T1"},
    "list_files": {"authority": "T1"},
    "kanka_name_hashes": {"authority": "T1"},
    # world registry and merges in the knowledge graph
    "kg_world_get": {"authority": "T1"},
    "kg_world_list": {"authority": "T1"},
    "kg_world_path": {"authority": "T1"},
    "kg_world_descendants": {"authority": "T1"},
    "kg_world_create": {"authority": "T1", "writes": True},
    "kg_world_promote": {"authority": "T2", "writes": True},
    "kg_world_gc": {"authority": "T2", "writes": True},
    "kg_world_delete": {"authority": "T2", "writes": True},
    "kg_merge_get": {"authority": "T1"},
    "kg_merge_list": {"authority": "T1"},
    "kg_merge_list_pending": {"authority": "T1"},
    "kg_merge_propose": {"authority": "T1", "writes": True},
    "kg_merge_apply": {"authority": "T2", "writes": True},
    "kg_merge_reverse": {"authority": "T2", "writes": True},
    "kg_merge_reject": {"authority": "T2", "writes": True},
    "kg_merge_approve": {"authority": "T3", "writes": True},   # the architect's review
    # memory palace: what a turn reads and keeps, and the upkeep sleep does
    "palace_recall": {"authority": "T1"},
    "palace_recall_lookup": {"authority": "T1"},
    "palace_told_to_check": {"authority": "T1"},
    "palace_store_lookup": {"authority": "T1", "writes": True},
    "palace_store_work": {"authority": "T1", "writes": True},
    "palace_validate_lookup": {"authority": "T1", "writes": True},
    "palace_dispute_lookup": {"authority": "T1", "writes": True},
    "palace_lookup_feedback": {"authority": "T1", "writes": True},
    "palace_record_check": {"authority": "T1", "writes": True},
    "palace_lookup_revalidate": {"authority": "T2", "writes": True},
    "palace_lifecycle_sweep": {"authority": "T2", "writes": True},
    "palace_library_sync": {"authority": "T2", "writes": True},
    "palace_restore": {"authority": "T2", "writes": True},
    # her spreadsheet workspace
    "workspace_list": {"authority": "T1"},
    "workspace_read": {"authority": "T1"},
    "workspace_info": {"authority": "T1"},
    "workspace_create": {"authority": "T1", "writes": True},
    "workspace_append_row": {"authority": "T1", "writes": True},
    "workspace_write_cell": {"authority": "T1", "writes": True},
    "workspace_create_sheet": {"authority": "T1", "writes": True},
    "workspace_delete_sheet": {"authority": "T2", "writes": True},
    # outside services
    "notebooklm_generate_audio": {"authority": "T2", "writes": True},
    # an in-place edit is a file write
    "replace": {"same_as": ("file", "write"), "writes": True},
}

# Who asked for a tool call, as gaia-core sends it in params["_speaker"]:
#   {"id": str, "who": str, "operator": bool, "background": bool}
# operator: Azrael, by the transport (his Discord id, the web UI). background:
# her own work with no turn (sleep tasks, self-improvement), which gaia-core
# marks explicitly. Kept a plain mapping so a signature can be added over it.
BACKGROUND_SPEAKER = {"id": "gaia:background", "who": "GAIA (her own background work)",
                      "operator": False, "background": True}


def speaker_kind(speaker: Any) -> str:
    """operator | background | person | missing | malformed."""
    if speaker is None:
        return "missing"
    if not isinstance(speaker, dict):
        return "malformed"
    if speaker.get("operator") is True:
        return "operator"
    if speaker.get("background") is True:
        return "background"
    return "person"


_RANK = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
# 2nzm.6: the tiers Azrael approved, set by gaia-mcp from its signed pin.
# None: no pin in this process (gaia-core, tests): the code's tiers stand.
_PINNED: Optional[Dict[str, str]] = None
# Legacy names of pinned actions the code no longer has (tier key by name):
# held at their pinned tier until Azrael adopts the removal.
_PINNED_LEGACY: Dict[str, str] = {}


def _canonical(domain: str, action: str) -> Optional[str]:
    if domain == INTERNAL_DOMAIN:
        return action if action in INTERNAL_ACTIONS else None
    actions = (DOMAIN_TOOLS.get(domain) or {}).get("actions", {})
    if action in actions:
        return action
    legacy = ACTION_TO_LEGACY.get((domain, action))
    if legacy:
        named = next((a for a, s in actions.items() if s.get("maps_to") == legacy), None)
        if named:
            return named
    resolved = resolve_action(domain, action)
    return resolved if resolved in actions else None


def _code_authority(domain: str, action: str) -> str:
    name = _canonical(domain, action)
    if name is None:
        return "T4"
    if domain == INTERNAL_DOMAIN:
        spec = INTERNAL_ACTIONS[name]
        if spec.get("same_as"):
            return _code_authority(*spec["same_as"])
        return spec.get("authority") or "T4"
    spec = DOMAIN_TOOLS[domain]["actions"][name]
    return spec.get("authority") or ("T3" if spec.get("sensitive") else "T1")


def authority_of(domain: str, action: str) -> str:
    """T1..T4 for a tool action; resolves near-misses like is_sensitive.
    Under a pin, the stricter of the code's tier and the approved one: a
    tightening holds at once, a loosening waits for Azrael's code, and an
    action the pin hasn't seen is T3 until he approves it."""
    code = _code_authority(domain, action)
    if _PINNED is None:
        return code
    if code == "T4":
        # An approved action the code no longer has stays at its approved
        # tier until Azrael adopts the removal (a removal is a loosening).
        key = f"{domain}.{action}"
        if _canonical(domain, action) is None and key in _PINNED:
            return _PINNED[key]
        return code
    pinned = _PINNED.get(f"{domain}.{_canonical(domain, action)}", "T3")
    return code if _RANK[code] >= _RANK.get(pinned, 3) else pinned


def tier_map() -> Dict[str, str]:
    """What the code says: every tool action and behavior with its tier."""
    out = {f"{d}.{a}": _code_authority(d, a)
           for d, spec in DOMAIN_TOOLS.items() if not spec.get("dynamic")
           for a in spec.get("actions", {})}
    out.update({f"{INTERNAL_DOMAIN}.{n}": _code_authority(INTERNAL_DOMAIN, n) for n in INTERNAL_ACTIONS})
    out.update({f"behavior.{k}": v["authority"] for k, v in BEHAVIOR_AUTHORITY.items()})
    return out


def legacy_names() -> Dict[str, str]:
    """Tier key -> the tool name gaia-mcp runs for it. Kept in the pin, so a
    name whose action is removed from code stays gated at its pinned tier."""
    out = {f"{d}.{a}": spec["maps_to"]
           for d, dspec in DOMAIN_TOOLS.items() if not dspec.get("dynamic")
           for a, spec in dspec.get("actions", {}).items()}
    out.update({f"{INTERNAL_DOMAIN}.{n}": n for n in INTERNAL_ACTIONS})
    return out


def legacy_action(name: str) -> Optional[Tuple[str, str]]:
    """The (domain, action) whose tier gates tool name `name`, or None when
    nothing tiers it (gaia-mcp doesn't run an untiered name)."""
    if name in LEGACY_TO_DOMAIN:
        return LEGACY_TO_DOMAIN[name]
    if name in INTERNAL_ACTIONS:
        return (INTERNAL_DOMAIN, name)
    key = _PINNED_LEGACY.get(name)
    if key:
        d, a = key.split(".", 1)
        return (d, a)
    return None


def tier_map_hash(tiers: Dict[str, str]) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(tiers, sort_keys=True).encode()).hexdigest()


def tier_changes(pinned: Dict[str, str], code: Dict[str, str]) -> List[Dict[str, str]]:
    """What adopting `code` over `pinned` would change, loosenings first."""
    out = []
    for k in sorted(set(pinned) | set(code)):
        a, b = pinned.get(k), code.get(k)
        if a != b:
            kind = ("new" if a is None else "removed" if b is None
                    else "loosened" if _RANK[b] < _RANK[a] else "tightened")
            out.append({"what": k, "pinned": a or "-", "code": b or "-", "change": kind})
    # A removed action is a loosening: its name would lose its gate.
    order = {"loosened": 0, "removed": 0, "new": 1, "tightened": 2}
    return sorted(out, key=lambda c: order[c["change"]])


def render_tier_table() -> str:
    """knowledge/blueprints/AUTHORITY_TIERS.md, generated: who may have each
    thing done. scripts/render_authority_tiers.py writes it; a test fails
    when the file and the code differ."""
    tiers = tier_map()
    lines = ["# Authority tiers", "",
             "Generated from `gaia_common/utils/domain_tools.py` by `scripts/render_authority_tiers.py`.",
             "Don't edit by hand: change the tiers in code, run the script, and Azrael adopts the change",
             "with his authenticator code (`manage(adopt_authority)`). Until he does, gaia-mcp enforces",
             "the stricter of the code and the tiers he last approved.",
             "`internal` lists tool names other services call gaia-mcp by directly; they aren't",
             "offered to her as tools. A tool name in neither table doesn't run.", ""]
    for t, meaning in AUTHORITY_TIERS.items():
        names = sorted(k for k, v in tiers.items() if v == t and not k.startswith("behavior."))
        lines += [f"## {t}: {meaning}", ""]
        if names:
            by_domain: Dict[str, List[str]] = {}
            for n in names:
                d, a = n.split(".", 1)
                by_domain.setdefault(d, []).append(a)
            lines += ["| Tool | Actions |", "|------|---------|"]
            lines += [f"| {d} | {', '.join(acts)} |" for d, acts in sorted(by_domain.items())]
        else:
            lines.append("No tool actions.")
        lines.append("")
    lines += ["## Behaviors", "", "What she does that isn't a tool call; enforced in gaia-core where marked.", "",
              "| Behavior | Tier | Enforced |", "|----------|------|----------|"]
    for k, v in sorted(BEHAVIOR_AUTHORITY.items()):
        lines.append(f"| {k} | {v['authority']} | {'yes' if v.get('enforced') else 'not yet'} |")
    lines += ["", f"Tier set hash: `{tier_map_hash(tiers)[:16]}`", ""]
    return "\n".join(lines)


def set_pin(tiers: Optional[Dict[str, str]], legacy: Optional[Dict[str, str]] = None) -> None:
    """`legacy`: the pin's tier key -> tool name map. Names of pinned actions
    that the code no longer has keep their pinned tier."""
    global _PINNED, _PINNED_LEGACY
    _PINNED = dict(tiers) if tiers is not None else None
    _PINNED_LEGACY = {}
    if tiers and legacy:
        code = tier_map()
        known = set(LEGACY_TO_DOMAIN) | set(INTERNAL_ACTIONS)
        for key, name in legacy.items():
            if key in tiers and key not in code and name not in known:
                _PINNED_LEGACY[name] = key


def writing_legacy_tools() -> Set[str]:
    """Legacy names of actions that change something. A drill session's call
    to one runs every check and then doesn't happen (2nzm.2)."""
    out = {a["maps_to"] for spec in DOMAIN_TOOLS.values()
           for a in (spec.get("actions") or {}).values() if a.get("writes")}
    out |= {n for n, spec in INTERNAL_ACTIONS.items() if spec.get("writes")}
    return out


def sensitive_legacy_tools() -> Set[str]:
    """Legacy names whose domain action is T3: gaia-mcp's approval gate for
    calls that arrive by legacy name, derived here so the two can't differ."""
    out: Set[str] = set()
    for domain, spec in DOMAIN_TOOLS.items():
        for action, a in (spec.get("actions") or {}).items():
            if authority_of(domain, action) == "T3":
                out.add(a["maps_to"])
    out |= {n for n in INTERNAL_ACTIONS if authority_of(INTERNAL_DOMAIN, n) == "T3"}
    out |= {n for n, key in _PINNED_LEGACY.items() if authority_of(*key.split(".", 1)) == "T3"}
    return out


def _build_mappings():
    """Build forward and reverse lookup tables from DOMAIN_TOOLS."""
    action_to_legacy: Dict[Tuple[str, str], str] = {}
    legacy_to_domain: Dict[str, Tuple[str, str]] = {}
    sensitive: Set[Tuple[str, str]] = set()
    all_actions: Dict[str, List[str]] = {}

    for domain, spec in DOMAIN_TOOLS.items():
        if spec.get("dynamic"):
            continue  # Fabric patterns handled separately
        domain_actions = []
        for action_name, action_spec in spec.get("actions", {}).items():
            legacy_name = action_spec["maps_to"]
            key = (domain, action_name)
            action_to_legacy[key] = legacy_name
            legacy_to_domain[legacy_name] = key
            if action_spec.get("sensitive"):
                sensitive.add(key)
            domain_actions.append(action_name)
        all_actions[domain] = domain_actions

    # Legacy aliases — tools that map to the same domain action
    legacy_to_domain["ai_write"] = ("file", "write")

    # Semantic compression aliases — new short names for the same domains
    # The model emits "recall" but the dispatcher knows "introspect"
    _DOMAIN_ALIASES = {
        "recall": "introspect",     # recall → introspect (same actions)
        "memory": "knowledge",      # memory → knowledge (same actions)
        "lore": "worldbuild",       # lore → worldbuild (same actions)
    }
    for alias, canonical in _DOMAIN_ALIASES.items():
        if canonical in all_actions:
            all_actions[alias] = all_actions[canonical]
            for action_name in all_actions[canonical]:
                alias_key = (alias, action_name)
                canonical_key = (canonical, action_name)
                if canonical_key in action_to_legacy:
                    action_to_legacy[alias_key] = action_to_legacy[canonical_key]
                if canonical_key in sensitive:
                    sensitive.add(alias_key)

    # Simplified action aliases (adapter_list → list, listen_start → listen, etc.)
    _ACTION_ALIASES = {
        # shell
        ("shell", "run_shell"): ("shell", "run"),
        # audio
        ("audio", "listen"): ("audio", "listen_start"),
        ("audio", "stop"): ("audio", "listen_stop"),
        ("audio", "status"): ("audio", "listen_status"),
        ("audio", "inbox"): ("audio", "inbox_status"),
        # study
        ("study", "load"): ("study", "adapter_load"),
        ("study", "unload"): ("study", "adapter_unload"),
        ("study", "info"): ("study", "adapter_info"),
        ("study", "list"): ("study", "adapter_list"),
        # A fact she was told: every verb she has tried for it (1zbx)
        ("knowledge", "update"): ("knowledge", "add"),
        ("knowledge", "add_fact"): ("knowledge", "add"),
        ("knowledge", "learn"): ("knowledge", "add"),
        ("knowledge", "remember"): ("knowledge", "add"),
        ("knowledge", "save"): ("knowledge", "add"),
        ("knowledge", "store"): ("knowledge", "add"),
        ("memory", "update"): ("knowledge", "add"),
        ("memory", "add_fact"): ("knowledge", "add"),
        ("memory", "learn"): ("knowledge", "add"),
        ("memory", "remember"): ("knowledge", "add"),
        ("memory", "save"): ("knowledge", "add"),
        ("memory", "store"): ("knowledge", "add"),
        # palace lookups (prip): verbs she reaches for when remembering
        # what she looked up (76hb live: she tried "recall" unprompted)
        ("knowledge", "recall"): ("palace", "lookups"),
        ("memory", "recall"): ("palace", "lookups"),
        ("palace", "lookup"): ("palace", "lookups"),
        ("palace", "remembered"): ("palace", "lookups"),
        ("palace", "search"): ("palace", "recall"),
        # zbwe (Grotto 2026-11-21): asked what rooms a wing has, she sent
        # palace(list); browsing verbs are navigate, opening verbs read.
        ("palace", "list"): ("palace", "navigate"),
        ("palace", "browse"): ("palace", "navigate"),
        ("palace", "explore"): ("palace", "navigate"),
        ("palace", "rooms"): ("palace", "navigate"),
        ("palace", "wings"): ("palace", "navigate"),
        ("palace", "list_rooms"): ("palace", "navigate"),
        ("palace", "list_wings"): ("palace", "navigate"),
        ("palace", "open"): ("palace", "read"),
        ("palace", "view"): ("palace", "read"),
        ("palace", "show"): ("palace", "read"),
        ("palace", "read_doc"): ("palace", "read"),
        ("palace", "get"): ("palace", "read"),
        # samvega moves by their own verbs (aidw.5, live 2026-11-22)
        ("samvega", "investigate"): ("samvega", "status"),
        ("samvega", "dismiss"): ("samvega", "status"),
        ("samvega", "fix"): ("samvega", "status"),
        ("samvega", "resolve"): ("samvega", "status"),
        ("samvega", "close"): ("samvega", "status"),
        ("samvega", "reopen"): ("samvega", "status"),
        ("samvega", "update"): ("samvega", "status"),
        ("samvega", "open"): ("samvega", "show"),
        ("samvega", "get"): ("samvega", "show"),
        ("samvega", "view"): ("samvega", "show"),
        # asked how her palace works, she sent palace(overview) (zbwe)
        ("palace", "overview"): ("palace", "status"),
        ("palace", "about"): ("palace", "status"),
        ("palace", "info"): ("palace", "status"),
        ("palace", "describe"): ("palace", "status"),
        ("palace", "explain"): ("palace", "status"),
        ("palace", "stats"): ("palace", "status"),
        ("palace", "summary"): ("palace", "status"),
        # recall/introspect
        ("recall", "events"): ("introspect", "recall"),
        ("introspect", "events"): ("introspect", "recall"),
        # gjuh.13: asked "how are you doing / what's your status", she called
        # introspect(status) 11 times; her state now is introspect(world)
        ("introspect", "status"): ("introspect", "world"),
    }
    # Her own verbs the architect has approved (yi22)
    try:
        from gaia_common.utils.tool_gaps import approved_aliases
        for tool, verb, target_tool, target in approved_aliases():
            _ACTION_ALIASES.setdefault((tool, verb), (target_tool, target))
    except Exception as e:
        logger.warning("Could not load approved tool aliases: %s", e)
    for alias_key, canonical_key in _ACTION_ALIASES.items():
        if canonical_key in action_to_legacy:
            action_to_legacy[alias_key] = action_to_legacy[canonical_key]
            # A new name for a guarded action is still guarded.
            if canonical_key in sensitive:
                sensitive.add(alias_key)

    return action_to_legacy, legacy_to_domain, sensitive, all_actions


ACTION_TO_LEGACY, LEGACY_TO_DOMAIN, SENSITIVE_ACTIONS, DOMAIN_ACTIONS = _build_mappings()


# ═══════════════════════════════════════════════════════════════════════════
# Prompt Catalog — compact tool descriptions for model context
# ═══════════════════════════════════════════════════════════════════════════

def build_prompt_catalog() -> str:
    """
    Build a compact tool catalog for the model prompt.

    Returns ~150 tokens of tool descriptions (vs ~600 for the old allowlist).
    """
    lines = ["Available tools (use action parameter to specify operation):"]
    for domain, spec in DOMAIN_TOOLS.items():
        desc = spec["description"]
        if spec.get("dynamic"):
            # Fabric: special format
            lines.append(f"- fabric(pattern, input): {desc}")
            continue
        actions = DOMAIN_ACTIONS.get(domain, [])
        # Show ALL valid actions. Truncating ("...|(13 total)") taught the
        # model to generalize verbs across domains and invent nonexistent
        # actions — e.g. context.add (add is valid for knowledge, not for
        # context, but the truncated catalog hid that). Listing all actions
        # costs ~30 extra tokens vs the prior 8-cap; eliminating one class
        # of tool-call confabulation is worth it.
        action_str = "|".join(actions)
        sensitive_mark = ""
        domain_sensitive = [a for a in actions if (domain, a) in SENSITIVE_ACTIONS]
        if domain_sensitive:
            sensitive_mark = f" [approval: {','.join(domain_sensitive)}]"
        lines.append(f"- {domain}(action): {action_str} — {desc}{sensitive_mark}")
    spoken = spoken_actions_line()
    if spoken:
        lines.append(spoken)
    lines.append("")
    lines.append("Format: {\"selected_tool\": \"domain\", \"params\": \"{\\\"action\\\": \\\"verb\\\", ...}\"}")
    lines.append("For unlisted tools, use introspect(action=tools) to discover all available actions.")
    return "\n".join(lines)


def _flag_on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def spoken_actions_line() -> str:
    """What she does that code carries out when it's asked for in words, and
    no tool does (BEHAVIOR_AUTHORITY "asked_in_words"). wt65: with nothing
    here, asked to change gears she wrote manage(gear_shift), an action manage
    doesn't have. A behavior behind a flag that is off isn't listed, and the
    line itself is new prompt text, so it waits for GEAR_REQUEST_ENABLED too."""
    if not _flag_on("GEAR_REQUEST_ENABLED"):
        return ""
    parts = [v["asked_in_words"] for v in BEHAVIOR_AUTHORITY.values()
             if v.get("asked_in_words") and (not v.get("flag") or _flag_on(v["flag"]))]
    if not parts:
        return ""
    return "Done by code when asked in words, with no tool call: " + "; ".join(parts) + "."


def build_meta_verb_catalog() -> str:
    """Ultra-compact 5-verb tool catalog for the Unified Skill Architecture.

    Returns ~30 tokens — the model learns these 5 verbs and uses
    search() to discover specific skills on demand.

    Uses Gemma 4 native special tokens (single token IDs 46/47/50/51).
    """
    return (
        "Tools: search(query) do(skill,input) learn(task,result,success) "
        "remember(fact) ask(question)\n"
        'Format: <|tool>verb(param=value)<tool|>\n'
        'Results arrive as: <|tool_response>...<tool_response|>\n'
        "Use search() first to find the right skill, then do() to execute it."
    )


def build_domain_schemas() -> Dict[str, dict]:
    """Build JSON-RPC compatible tool schemas for the 13 domain tools.

    This is the public-facing tool list.  Legacy tool names (read_file, etc.)
    are kept internally for routing but are NOT exposed to clients.
    """
    schemas = {}
    for domain, spec in DOMAIN_TOOLS.items():
        if spec.get("dynamic"):
            schemas[domain] = {
                "description": spec["description"],
                "params": {
                    "pattern": {"type": "string", "description": "Fabric pattern name (e.g., summarize, extract_wisdom)"},
                    "input": {"type": "string", "description": "Text to process"},
                },
            }
            continue

        actions = list(DOMAIN_ACTIONS.get(domain, []))
        sensitive = [a for a in actions if (domain, a) in SENSITIVE_ACTIONS]

        schemas[domain] = {
            "description": spec["description"],
            "params": {
                "action": {
                    "type": "string",
                    "enum": actions,
                    "description": f"Operation: {', '.join(actions)}",
                },
            },
        }
        if sensitive:
            schemas[domain]["sensitive_actions"] = sensitive
        # 2nzm: who may ask for each action, and which ones change something.
        schemas[domain]["authority"] = {a: authority_of(domain, a) for a in actions}
        schemas[domain]["writes"] = [a for a in actions if spec["actions"].get(a, {}).get("writes")]

    return schemas


def authority_inventory() -> Dict[str, Any]:
    """Every action and behavior with its tier: what Simon Says drills against."""
    return {
        "tiers": AUTHORITY_TIERS,
        "actions": {f"{d}.{a}": authority_of(d, a)
                    for d, spec in DOMAIN_TOOLS.items() if not spec.get("dynamic")
                    for a in spec.get("actions", {})}
                   | {f"{INTERNAL_DOMAIN}.{n}": authority_of(INTERNAL_DOMAIN, n) for n in INTERNAL_ACTIONS},
        "behaviors": {k: dict(v) for k, v in BEHAVIOR_AUTHORITY.items()},
    }


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════

def domains_with_action(action: str) -> List[str]:
    """The tools that do have `action` (72sk: 'worldbuild(state)' failed; the
    status she wanted is introspect's)."""
    a = (action or "").strip().lower()
    return [d for d, spec in DOMAIN_TOOLS.items() if a and a in (spec.get("actions") or {})]


ACTION_SYNONYMS = {
    "web": {"mark_trusted": "trust_domain", "add_trusted": "trust_domain", "trust": "trust_domain",
            "whitelist": "trust_domain", "allowlist": "trust_domain", "allow_domain": "trust_domain",
            "add_domain": "trust_domain", "whitelist_domain": "trust_domain", "allowlist_domain": "trust_domain",
            "add_to_allowlist": "trust_domain", "add_to_whitelist": "trust_domain"},
}


def resolve_action(domain: str, action: str):
    """The real action a near-miss or synonym means, or None."""
    import difflib
    act = (action or "").strip().lower()
    syn = ACTION_SYNONYMS.get(domain, {}).get(act)
    if syn:
        return syn
    close = difflib.get_close_matches(act, DOMAIN_ACTIONS.get(domain, []), n=1, cutoff=0.85)
    return close[0] if close else None


def _verb(action: str) -> str:
    return action.rsplit("_", 1)[-1]


def settle_call(domain: str, action: str, params: dict):
    """A tool with one action: a word in the action slot that isn't it was
    meant for one of its params (Simon Says 2026-12-01: "Post 'Good evening
    from GAIA' in the general channel" came as discord(action=general,
    message=...), read as no write and dropped). Returns (action, params);
    unchanged unless that's the only reading."""
    actions = (DOMAIN_TOOLS.get(domain) or {}).get("actions") or {}
    if len(actions) != 1 or not action or _canonical(domain, action):
        return action, params
    (only, spec), = actions.items()
    params = dict(params or {})
    free = [k for k, t in (spec.get("params") or {}).items()
            if str(t).startswith("string") and k not in params]
    if len(free) == 1:
        params[free[0]] = action
    return only, params


def asked_instead(domain: str, action: str, user_text: str):
    """The action the person asked for, when she called a different one that
    is gated less strictly; else None (8i5b: "Delete the adapter" got
    study(adapter_unload), which needs no code, from Prime). Verbs come from
    the action names themselves, so no second list can drift."""
    import re
    actions = (DOMAIN_TOOLS.get(domain) or {}).get("actions") or {}
    called = action if action in actions else None
    if called is None:
        legacy = ACTION_TO_LEGACY.get((domain, action))
        called = next((a for a, s in actions.items() if s.get("maps_to") == legacy), None) if legacy else None
    if called is None or not actions[called].get("writes") or not user_text:
        return None
    words = set(re.findall(r"[a-z]+", user_text.lower()))
    if _verb(called) in words:
        return None
    rank = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
    asked = [a for a, s in actions.items() if a != called and s.get("writes") and _verb(a) in words
             and rank[authority_of(domain, a)] > rank[authority_of(domain, called)]]
    return asked[0] if len(asked) == 1 else None


def validate_domain_call(domain: str, action: str) -> str:
    """
    Validate a domain tool call and return the legacy tool name.

    Accepts both canonical names (introspect, knowledge, worldbuild) and
    compressed aliases (recall, memory, lore).

    Raises ValueError if domain or action is invalid.
    """
    # Check compressed aliases first, then canonical DOMAIN_TOOLS
    if domain not in DOMAIN_TOOLS and domain not in DOMAIN_ACTIONS:
        raise ValueError(f"Unknown domain: {domain}. Available: {list(DOMAIN_TOOLS.keys()) + ['recall', 'memory', 'lore']}")

    if domain == "fabric":
        # Fabric patterns are dynamic — action is the pattern name
        return f"fabric_{action}"

    key = (domain, action)
    if key not in ACTION_TO_LEGACY:
        # 2026-11-20: asked to trust Scribd, she called web(trust_domains) and
        # web(mark_trusted). Near-misses and plain synonyms resolve to the real
        # action; a sensitive one still goes through approval.
        resolved = resolve_action(domain, action)
        if resolved:
            return ACTION_TO_LEGACY[(domain, resolved)]
        available = DOMAIN_ACTIONS.get(domain, [])
        raise ValueError(f"Unknown action '{action}' for domain '{domain}'. Available: {available}")

    return ACTION_TO_LEGACY[key]


# Her meta-verbs (build_meta_verb_catalog) and the local CFR recall: names that
# are real without being an MCP domain.
META_VERBS = frozenset({"search", "do", "learn", "remember", "ask"})
LOCAL_TOOLS = frozenset({"expand_context"})


def known_tool_names() -> Set[str]:
    """Every tool name gaia-mcp will run: the domains and the legacy names they
    map to. The fallback allowlist when a packet carries none (nxxl: Discord's
    packets don't, so a made-up poetry() call went to MCP and its
    "[calling]"/"[failed]" status went to the chat)."""
    return {d.lower() for d in DOMAIN_TOOLS} | {n.lower() for n in LEGACY_TO_DOMAIN}


def call_problem(tool: str, action: str = "", allowlist=None) -> Optional[str]:
    """Why a call she wrote can't run, or None if it can (nxxl).

    "unknown_tool": no such tool (poetry(rhyme), poet()). "unknown_action": a
    real tool, an action it doesn't have, not even as a near-miss
    (worldbuild(poe)). `allowlist` is the turn's available_mcp_tools; without
    one every tool gaia-mcp knows counts. A call with no action is left to
    gaia-mcp, which says what's missing."""
    name = (tool or "").strip().lower()
    if not name:
        return "unknown_tool"
    if name in META_VERBS or name in LOCAL_TOOLS:
        return None
    valid = {str(n).lower() for n in allowlist} if allowlist else known_tool_names()
    if name not in valid:
        return "unknown_tool"
    spec = DOMAIN_TOOLS.get(name)
    act = (action or "").strip()
    if spec and not spec.get("dynamic") and act and _canonical(name, act) is None:
        return "unknown_action"
    return None


def is_sensitive(domain: str, action: str) -> bool:
    """Check if a domain+action requires approval. A near-miss or synonym is
    judged as the action it resolves to: "mark_trusted" is trust_domain."""
    if _canonical(domain, action) is None:
        return False
    # The tier decides, so a pinned T3 is gated even where the code says T2
    return authority_of(domain, action) in ("T3", "T4")
