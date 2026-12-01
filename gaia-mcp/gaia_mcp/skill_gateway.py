"""
Skill Gateway — routes the 5 meta-verbs to existing GAIA infrastructure.

Meta-verbs:
  search(query)              → Knowledge Router + skill discovery
  do(skill, input)           → KNOWLEDGE or PLAYBOOK skill execution
  learn(task, result, success) → Utility scoring + skill creation trigger
  remember(fact)             → MemPalace storage
  ask(question)              → Human input request

This is the single entry point for all skill operations, inspired by
Memento-Skills' SkillGateway pattern. It wraps the existing SkillManager,
execute_limb, and MemPalace systems behind a clean 5-verb interface.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("GAIA.SkillGateway")

# Lazy imports to avoid circular dependencies at module level
_gateway_instance: Optional["SkillGateway"] = None


def get_gateway() -> "SkillGateway":
    """Get or create the singleton SkillGateway."""
    global _gateway_instance
    if _gateway_instance is None:
        _gateway_instance = SkillGateway()
    return _gateway_instance


class SkillGateway:
    """Routes meta-verb calls to existing GAIA infrastructure."""

    META_VERBS = {"search", "do", "learn", "remember", "ask"}

    # Embedder is lazy-loaded — first search() call pays the cost (~2s),
    # subsequent calls reuse the cached model. None means we tried and
    # failed, so don't keep retrying.
    _UNSET = object()

    def __init__(self, skills_dir: Optional[Path] = None):
        from gaia_mcp.skill_package import load_all_packages

        self._skills_dir = skills_dir or Path("/knowledge/skills")
        self._packages = load_all_packages(self._skills_dir)
        self._files_seen = self._skill_files()
        self._checked_at = time.monotonic()
        # (skill_name → 384-dim numpy vector). Built on first search().
        self._skill_embeddings: Dict[str, Any] = {}
        # Sentinel: not-yet-loaded vs known-unavailable.
        self._embedder = self._UNSET
        logger.info("SkillGateway initialized with %d skill packages", len(self._packages))

    RESCAN_SECONDS = 60

    def _skill_files(self) -> frozenset:
        try:
            return frozenset((str(p), p.stat().st_mtime) for p in self._skills_dir.rglob("*.skill.md"))
        except OSError:
            return frozenset()

    def _refresh_if_changed(self) -> None:
        """Pick up skills drafted or edited on disk (at most one scan a minute).
        The sleep-time skill creator used to POST /admin/skills/reload, a route
        gaia-mcp never had, so new skills waited for a restart (rdq1.5)."""
        now = time.monotonic()
        if now - self._checked_at < self.RESCAN_SECONDS:
            return
        self._checked_at = now
        seen = self._skill_files()
        if seen != self._files_seen:
            self.reload_packages()

    def reload_packages(self):
        """Reload all skill packages from disk and invalidate the embedding cache."""
        from gaia_mcp.skill_package import load_all_packages
        self._packages = load_all_packages(self._skills_dir)
        self._files_seen = self._skill_files()
        self._checked_at = time.monotonic()
        self._skill_embeddings = {}
        logger.info("SkillGateway reloaded: %d packages", len(self._packages))

        # GAIA_Project-a3i: mirror each loaded skill into MemPalace so
        # cross-session recall ("how did we handle X?") can surface it.
        # Best-effort — gracefully no-ops if MemPalace isn't available.
        try:
            from gaia_common.utils.skill_palace import record_skill_loaded
            for pkg_name, pkg in self._packages.items():
                record_skill_loaded(
                    pkg.name,
                    pkg.description,
                    version=getattr(pkg, "version", 1),
                    source_path=str(getattr(pkg, "source_path", "") or ""),
                )
        except Exception as e:
            logger.debug("SkillGateway: palace mirror on reload failed: %s", e)

    def _get_embedder(self):
        """Lazy-load sentence-transformers. Returns None if unavailable."""
        if self._embedder is self._UNSET:
            try:
                from sentence_transformers import SentenceTransformer
                # Container path first, host path as fallback.
                import os as _os
                for path in ("/models/all-MiniLM-L6-v2",
                             "/gaia/gaia-instance/gaia-models/all-MiniLM-L6-v2"):
                    if _os.path.isdir(path):
                        self._embedder = SentenceTransformer(path)
                        logger.info("SkillGateway: embedder loaded from %s", path)
                        break
                else:
                    logger.warning("SkillGateway: embedder model not found, falling back to keyword matching")
                    self._embedder = None
            except Exception as e:
                logger.warning("SkillGateway: embedder load failed (%s), falling back to keyword matching", e)
                self._embedder = None
        return self._embedder

    def _get_skill_utility(self, skill_name: str) -> float:
        """Per-skill utility score in [0, 1]. 0.5 = neutral / no history.

        Reads the same persistent store knowledge_router.record_outcome
        writes to. Keyed under domain 'skill' so it doesn't collide with
        knowledge-source utility scores.
        """
        try:
            import json as _json
            import os as _os
            path = "/shared/knowledge_router/utility_scores.json"
            if not _os.path.exists(path):
                return 0.5
            with open(path) as f:
                data = _json.load(f)
            return float(data.get(f"skill:{skill_name}", 0.5))
        except Exception:
            return 0.5

    def _build_skill_embeddings(self) -> None:
        """Compute one embedding per skill using 'name + description' as text."""
        embedder = self._get_embedder()
        if embedder is None or not self._packages:
            return
        # 9ar0: draft/disabled skills (e.g. unpromoted CodeMind drafts) must
        # not be surfaced as discovery suggestions either.
        names = [n for n, pkg in self._packages.items() if pkg.is_routable]
        if not names:
            return
        texts = [
            f"{name.replace('-', ' ').replace('_', ' ')}: {self._packages[name].description}"
            for name in names
        ]
        try:
            vecs = embedder.encode(texts, normalize_embeddings=True)
            self._skill_embeddings = {n: v for n, v in zip(names, vecs)}
            logger.info("SkillGateway: built embeddings for %d skills", len(names))
        except Exception as e:
            logger.warning("SkillGateway: embedding build failed: %s", e)
            self._skill_embeddings = {}

    async def route(self, verb: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Route a meta-verb call to the appropriate handler.

        Args:
            verb: One of search, do, learn, remember, ask
            params: Verb-specific parameters

        Returns:
            Result dict with at least {"ok": bool}
        """
        handlers = {
            "search": self._handle_search,
            "do": self._handle_do,
            "learn": self._handle_learn,
            "remember": self._handle_remember,
            "ask": self._handle_ask,
        }
        handler = handlers.get(verb)
        if not handler:
            return {"ok": False, "error": f"Unknown verb: {verb}"}

        t0 = time.time()
        try:
            result = await handler(params)
            elapsed = (time.time() - t0) * 1000
            logger.info("SkillGateway: %s completed in %.0fms", verb, elapsed)
            return result
        except Exception as e:
            logger.exception("SkillGateway: %s failed", verb)
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── search(query) ────────────────────────────────────────────────

    async def _handle_search(self, params: Dict) -> Dict:
        """Unified retrieval: system sensors + MemPalace + KG + skills + web.

        Uses the Knowledge Router for knowledge retrieval and adds
        skill discovery on top.
        """
        query = params.get("query", "")
        if not query:
            return {"ok": False, "error": "search requires a 'query' parameter"}

        results = []

        # 1. Knowledge Router (system sensors, MemPalace, KG, web)
        try:
            from gaia_core.cognition.knowledge_router import ground_query
            ctx = ground_query(query=query, intent="other", max_total_ms=2000)
            for r in ctx.results:
                results.append({
                    "source": r.source,
                    "trust": r.trust_tier,
                    "content": r.content,
                    "url": r.url,
                    "type": "knowledge",
                })
        except ImportError:
            # gaia-core not available in MCP context — try MCP calls
            try:
                from gaia_mcp.tools import execute_limb
                from gaia_mcp.approval import ApprovalStore
                _store = ApprovalStore()

                # System clock check
                q = query.lower()
                if any(s in q for s in ["time", "clock", "date", "day"]):
                    import os
                    from datetime import datetime, timezone, timedelta
                    try:
                        from gaia_common.utils.locality import local_now
                        now = local_now()
                        display = now.strftime("%-I:%M %p %Z, %A %B %d, %Y")
                        results.append({
                            "source": "system_clock",
                            "trust": "observed",
                            "content": f"The current time is {display}.",
                            "type": "knowledge",
                        })
                    except Exception:
                        pass

                # MemPalace recall
                try:
                    palace_result = await execute_limb("palace_recall", {"query": query, "top_k": 2, "include_lookups": False}, _store, pre_approved=True)
                    if isinstance(palace_result, dict):
                        for mem in palace_result.get("results", []):
                            content = mem.get("content", "") if isinstance(mem, dict) else str(mem)
                            if content:
                                results.append({
                                    "source": "mempalace",
                                    "trust": "own_record",
                                    "content": content[:300],
                                    "type": "knowledge",
                                })
                except Exception:
                    pass
            except Exception:
                logger.debug("Knowledge retrieval failed in MCP context", exc_info=True)

        # 2. Skill discovery — find matching skills by name/description
        matching_skills = self._find_matching_skills(query)
        for name, score in matching_skills[:3]:
            pkg = self._packages[name]
            results.append({
                "source": f"skill:{name}",
                "trust": "skill",
                "content": f"Skill '{name}': {pkg.description}",
                "match_score": score,
                "type": "skill",
                "execution_mode": pkg.execution_mode,
            })

        return {
            "ok": True,
            "query": query,
            "results": results,
            "result_count": len(results),
        }

    # Cosine similarity below this is too weak to be a real match — at
    # this threshold all-MiniLM-L6-v2 still surfaces structurally
    # related skills but stops returning everything for unrelated queries.
    _MIN_SKILL_SIMILARITY = 0.30

    def _find_matching_skills(self, query: str, top_k: int = 5) -> list:
        """Skill discovery via sentence-transformer embedding similarity.

        Falls back to keyword overlap when the embedder is unavailable
        (e.g. the model directory isn't mounted). Returns
        list of (skill_name, score) tuples sorted by descending score.
        """
        self._refresh_if_changed()
        if not self._packages:
            return []

        # Build the embedding cache lazily on first call.
        if not self._skill_embeddings:
            self._build_skill_embeddings()

        embedder = self._get_embedder()
        if embedder is not None and self._skill_embeddings:
            try:
                import numpy as np
                qvec = embedder.encode([query], normalize_embeddings=True)[0]
                scores = []
                for name, svec in self._skill_embeddings.items():
                    sim = float(np.dot(qvec, svec))
                    if sim < self._MIN_SKILL_SIMILARITY:
                        continue
                    # Per-skill utility score blend. Skills that have failed
                    # often get downweighted; skills with no history score
                    # 0.5 (neutral) and so are unaffected. Blend is 80/20:
                    # similarity dominates, utility breaks ties between
                    # equally-relevant skills.
                    utility = self._get_skill_utility(name)
                    blended = (sim * 0.8) + (utility * 0.2)
                    scores.append((name, blended))
                scores.sort(key=lambda x: x[1], reverse=True)
                return scores[:top_k]
            except Exception as e:
                logger.warning("SkillGateway: embedding match failed (%s), falling back to keywords", e)

        # Fallback: keyword overlap.
        query_words = set(query.lower().split())
        scores = []
        for name, pkg in self._packages.items():
            if not pkg.is_routable:
                continue
            name_words = set(name.lower().replace("-", " ").replace("_", " ").split())
            desc_words = set(pkg.description.lower().split())
            all_words = name_words | desc_words
            overlap = len(query_words & all_words)
            if overlap > 0:
                score = overlap / max(len(query_words), 1)
                scores.append((name, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    # ── do(skill, input) ─────────────────────────────────────────────

    async def _handle_do(self, params: Dict) -> Dict:
        """Execute a skill by name.

        KNOWLEDGE skills: inject body as system prompt, send input to LLM.
        PLAYBOOK skills: route to legacy tool or SkillManager.
        """
        skill_name = params.get("skill", "")
        skill_input = params.get("input", "")

        if not skill_name:
            return {"ok": False, "error": "do() requires a 'skill' parameter"}

        # Normalize name
        skill_name = skill_name.lower().replace(" ", "-").replace("_", "-")
        self._refresh_if_changed()
        pkg = self._packages.get(skill_name)

        # Also try underscore variant
        if not pkg:
            pkg = self._packages.get(skill_name.replace("-", "_"))
        if not pkg:
            # Try partial match
            candidates = [n for n in self._packages if skill_name in n]
            if len(candidates) == 1:
                pkg = self._packages[candidates[0]]

        if not pkg:
            available = ", ".join(sorted(self._packages.keys())[:10])
            return {
                "ok": False,
                "error": f"Skill '{skill_name}' not found. Available: {available}...",
            }

        # 9ar0: draft/disabled skills (e.g. CodeMind capability_gap drafts
        # awaiting manual promotion) must never execute, regardless of how
        # they're addressed here — this is the routing-layer half of the
        # draft gate; drafting itself never writes into a live skills dir.
        if not pkg.is_routable:
            return {
                "ok": False,
                "error": f"Skill '{pkg.name}' is not active (status={pkg.status}, enabled={pkg.enabled}).",
            }

        # Approval check
        if pkg.sensitive:
            return {
                "ok": False,
                "error": f"Skill '{pkg.name}' requires approval. Use the approval workflow.",
                "requires_approval": True,
            }

        if pkg.is_knowledge:
            return await self._execute_knowledge_skill(pkg, skill_input)
        else:
            return await self._execute_playbook_skill(pkg, skill_input, params)

    async def _execute_knowledge_skill(self, pkg, input_text: str) -> Dict:
        """Execute a KNOWLEDGE-mode skill (prompt injection)."""
        try:
            import httpx
            import os
            core_url = os.getenv("CORE_ENDPOINT", "http://gaia-core:6415")

            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(f"{core_url}/api/cognitive/query", json={
                    "system_prompt": pkg.body,
                    "user_input": input_text,
                    "target": "core",
                    "max_tokens": 2048,
                    "no_think": True,
                })
                if resp.status_code == 200:
                    data = resp.json()
                    return {
                        "ok": True,
                        "content": data.get("content", data.get("response", str(data))),
                        "skill": pkg.name,
                        "mode": "KNOWLEDGE",
                    }
                return {"ok": False, "error": f"Core returned {resp.status_code}"}
        except Exception as e:
            return {"ok": False, "error": f"KNOWLEDGE skill execution failed: {e}"}

    async def _execute_playbook_skill(self, pkg, input_text: str, full_params: Dict) -> Dict:
        """Execute a PLAYBOOK-mode skill (code execution)."""
        from gaia_mcp.tools import execute_limb
        from gaia_mcp.approval import ApprovalStore

        _store = ApprovalStore()

        # Route through legacy tool if mapped
        if pkg.legacy_maps_to:
            # Build params from skill parameters + input
            tool_params = {}
            if pkg.legacy_action:
                tool_params["action"] = pkg.legacy_action

            # Map the input to the first required parameter
            if pkg.parameters:
                first_param = pkg.parameters[0].name
                tool_params[first_param] = input_text
            else:
                tool_params["input"] = input_text

            # Merge any extra params from the caller
            for k, v in full_params.items():
                if k not in ("skill", "input"):
                    tool_params[k] = v

            logger.info("PLAYBOOK skill '%s' → legacy tool '%s' with params %s",
                        pkg.name, pkg.legacy_maps_to, list(tool_params.keys()))
            result = await execute_limb(pkg.legacy_maps_to, tool_params, _store, pre_approved=True)
            return {
                "ok": True,
                "content": result if isinstance(result, str) else json.dumps(result, default=str)[:2000],
                "skill": pkg.name,
                "mode": "PLAYBOOK",
                "raw": result,
            }

        # Otherwise try SkillManager
        try:
            from gaia_mcp.skill_manager import SkillManager
            sm = SkillManager()
            result = await sm.execute_limb(pkg.name, {"input": input_text, **full_params})
            return {
                "ok": True,
                "content": result if isinstance(result, str) else json.dumps(result, default=str)[:2000],
                "skill": pkg.name,
                "mode": "PLAYBOOK",
                "raw": result,
            }
        except Exception as e:
            return {"ok": False, "error": f"PLAYBOOK skill execution failed: {e}"}

    # ── learn(task, result, success) ─────────────────────────────────

    async def _handle_learn(self, params: Dict) -> Dict:
        """Record outcome for utility scoring and skill learning."""
        task = params.get("task", "")
        result = params.get("result", "")
        success = params.get("success", True)
        skill_name = params.get("skill")  # if a specific skill ran

        if isinstance(success, str):
            success = success.lower() in ("true", "1", "yes")

        # Record utility outcome — both for the source (knowledge-router
        # convention) and for the specific skill if one was named.
        try:
            from gaia_core.cognition.knowledge_router import record_outcome, save_learned_knowledge
            domain = params.get("domain", "general")
            source = params.get("source", "model")
            record_outcome(domain, source, success)
            if skill_name:
                # Skill utility lives under 'skill' domain so it doesn't
                # mingle with source-level scoring.
                record_outcome("skill", skill_name, success)

            if success and result:
                save_learned_knowledge(
                    query=task, answer=result,
                    source=source, success=True, domain=domain,
                )
        except ImportError:
            # MCP isolated from gaia-core — fall back to a direct write so
            # skill utility still accrues across calls.
            if skill_name:
                self._direct_record_skill_outcome(skill_name, success)

        # GAIA_Project-a3i: mirror the outcome into MemPalace so future
        # recall ("how did we solve X last week?") can surface skill events
        # alongside other persistent memories. Best-effort.
        if skill_name:
            try:
                from gaia_common.utils.skill_palace import record_skill_outcome
                record_skill_outcome(
                    skill_name,
                    intent=params.get("domain"),
                    success=success,
                    query=task,
                )
            except Exception as e:
                logger.debug("SkillGateway: palace mirror on learn failed: %s", e)

        # GAIA_Project-5qy Phase 1: when an interaction fails, record it
        # into the failure-pattern log. After threshold (default: 3
        # failures in a 7-day window), the skill_creator can draft a new
        # SKILL.md stub for the pattern. We don't run the creator here on
        # the hot path — that's a separate sleep-cycle hook (Phase 2).
        if not success:
            try:
                from gaia_common.utils.skill_failures import record_failure
                record_failure(
                    intent=params.get("domain"),
                    query=task,
                    skill_name=skill_name or "",
                    source=params.get("source"),
                )
            except Exception as e:
                logger.debug("SkillGateway: failure-log write failed: %s", e)

        return {"ok": True, "recorded": True, "task": task[:80], "success": success,
                "skill": skill_name}

    def _direct_record_skill_outcome(self, skill_name: str, success: bool) -> None:
        """Fallback when knowledge_router isn't importable — write directly."""
        try:
            import json as _json
            import os as _os
            path = "/shared/knowledge_router/utility_scores.json"
            data: Dict[str, float] = {}
            if _os.path.exists(path):
                with open(path) as f:
                    data = _json.load(f)
            key = f"skill:{skill_name}"
            current = float(data.get(key, 0.5))
            data[key] = min(1.0, current + 0.1) if success else max(0.0, current - 0.15)
            _os.makedirs(_os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                _json.dump(data, f, indent=2)
        except Exception as e:
            logger.debug("SkillGateway: direct skill outcome write failed: %s", e)

    # ── remember(fact) ───────────────────────────────────────────────

    async def _handle_remember(self, params: Dict) -> Dict:
        """Persist a fact to MemPalace + KG."""
        fact = params.get("fact", "")
        if not fact:
            return {"ok": False, "error": "remember() requires a 'fact' parameter"}

        try:
            from gaia_mcp.tools import execute_limb
            from gaia_mcp.approval import ApprovalStore
            _store = ApprovalStore()

            result = await execute_limb("palace_store", {
                "text": fact,
                "source": params.get("source", "model"),
            }, _store, pre_approved=True)

            return {
                "ok": True,
                "stored": True,
                "fact": fact[:200],
                "palace_result": result if isinstance(result, dict) else str(result)[:500],
            }
        except Exception as e:
            return {"ok": False, "error": f"MemPalace store failed: {e}"}

    # ── ask(question) ────────────────────────────────────────────────

    async def _handle_ask(self, params: Dict) -> Dict:
        """Request human input. Returns a marker for the conversation system."""
        question = params.get("question", "")
        if not question:
            return {"ok": False, "error": "ask() requires a 'question' parameter"}

        return {
            "ok": True,
            "type": "ask_user",
            "question": question,
            "awaiting_response": True,
        }
