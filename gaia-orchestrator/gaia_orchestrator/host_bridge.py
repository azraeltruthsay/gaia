"""Host bridge: WSL <-> Windows coordination (bead 8xr4.28.2).

Spec: knowledge/blueprints/HOST_BRIDGE.md. The Windows helper is always the
caller; this module only answers. It keeps four things:

- holds: "don't sleep or reboot the machine now", each with a TTL so a crashed
  holder can never pin the host awake, plus system holds derived from the
  orchestrator's own state (training, a gear shift in progress);
- notices from Windows (sleep, suspending, resumed, reboot, ...), answered
  ready / not_yet / ack, and the GPU release + restore they trigger;
- requests from the GAIA side for something only Windows can do (restart WSL,
  reboot). v1 records and shows them; a person acts;
- the helper's heartbeat, so the doctor can tell when the helper is gone.

The orchestrator wiring (what "prepare" and "restore" do, what counts as GPU
free) is injected, so the ledger is testable without a GPU.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("GAIA.Orchestrator.HostBridge")

MAX_HOLD_TTL_S = 3600
HELPER_STALE_S = 90
NOTICE_KINDS = {"sleep", "suspending", "resumed", "reboot", "wsl_shutdown",
                "wslconfig_changed", "update_pending"}
# Notices that mean "the machine (or WSL) is about to go away": GAIA prepares.
GOING_AWAY = {"sleep", "reboot", "wsl_shutdown"}
REQUEST_KINDS = {"wsl_restart", "windows_reboot"}
TOKEN_HEADER = "X-Host-Bridge-Token"


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


async def _noop() -> None:
    return None


class HostBridge:
    def __init__(
        self,
        state_path: Path,
        *,
        now: Callable[[], float] = time.time,
        system_holds: Callable[[], list[dict]] = lambda: [],
        gpu_free: Callable[[], bool] = lambda: False,
        current_gear: Callable[[], str] = lambda: "?",
        prepare: Callable[[], Awaitable[Any]] = _noop,
        restore: Callable[[str], Awaitable[Any]] = lambda gear: _noop(),
    ):
        self.state_path = Path(state_path)
        self.now = now
        self._system_holds = system_holds
        self._gpu_free = gpu_free
        self._current_gear = current_gear
        self._prepare = prepare
        self._restore = restore
        self.holds: dict[str, dict] = {}
        self.requests: dict[str, dict] = {}
        self.preparing: Optional[dict] = None  # {"since", "kind", "prior_gear"}
        self.last_notice: Optional[dict] = None
        self.helper: Optional[dict] = None
        self._tasks: set[asyncio.Task] = set()
        self._load()

    # ── persistence ────────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            data = json.loads(self.state_path.read_text())
        except FileNotFoundError:
            return
        except Exception:
            logger.warning("host bridge state unreadable; starting empty", exc_info=True)
            return
        self.holds = {h["id"]: h for h in data.get("holds", []) if "id" in h}
        self.requests = {r["id"]: r for r in data.get("requests", []) if "id" in r}
        self.preparing = data.get("preparing")
        self.last_notice = data.get("last_notice")
        self.helper = data.get("helper")

    def _save(self) -> None:
        data = {
            "holds": list(self.holds.values()),
            "requests": list(self.requests.values()),
            "preparing": self.preparing,
            "last_notice": self.last_notice,
            "helper": self.helper,
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1))
            tmp.replace(self.state_path)
        except Exception:
            logger.warning("host bridge state not saved", exc_info=True)

    # ── holds ──────────────────────────────────────────────────────────
    def _expire(self) -> None:
        t = self.now()
        dead = [i for i, h in self.holds.items() if h["expires_at"] <= t]
        for i in dead:
            logger.info("host hold expired: %s (%s)", self.holds[i]["holder"], self.holds[i]["reason"])
            del self.holds[i]
        if dead:
            self._save()

    @staticmethod
    def _ttl(ttl_s: float) -> float:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        return min(float(ttl_s), MAX_HOLD_TTL_S)

    def add_hold(self, holder: str, reason: str, ttl_s: float) -> dict:
        hid = "h_" + secrets.token_hex(6)
        hold = {"id": hid, "holder": holder, "reason": reason,
                "created_at": self.now(), "expires_at": self.now() + self._ttl(ttl_s)}
        self.holds[hid] = hold
        self._save()
        return hold

    def renew_hold(self, hid: str, ttl_s: float) -> Optional[dict]:
        self._expire()
        hold = self.holds.get(hid)
        if hold is None:
            return None
        hold["expires_at"] = self.now() + self._ttl(ttl_s)
        self._save()
        return hold

    def release_hold(self, hid: str) -> bool:
        found = self.holds.pop(hid, None) is not None
        if found:
            self._save()
        return found

    def live_holds(self) -> list[dict]:
        self._expire()
        out = [{"id": h["id"], "holder": h["holder"], "reason": h["reason"],
                "expires_at": _iso(h["expires_at"]), "system": False}
               for h in self.holds.values()]
        try:
            for h in self._system_holds() or []:
                out.append({"id": h.get("id", "sys"), "holder": h.get("holder", "orchestrator"),
                            "reason": h.get("reason", ""), "expires_at": None, "system": True})
        except Exception:
            logger.warning("system holds unavailable", exc_info=True)
        return out

    def _eta(self, holds: list[dict]) -> Optional[int]:
        if any(h["system"] for h in holds):
            return None  # ends when the state ends; no honest number
        ends = [self.holds[h["id"]]["expires_at"] for h in holds if h["id"] in self.holds]
        return int(max(ends) - self.now()) if ends else None

    # ── GPU release / restore ──────────────────────────────────────────
    def _spawn(self, coro: Awaitable[Any], what: str) -> None:
        async def run():
            try:
                await coro
            except Exception:
                logger.warning("host bridge %s failed", what, exc_info=True)
        task = asyncio.ensure_future(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _start_preparing(self, kind: str) -> None:
        if self.preparing is None:
            self.preparing = {"since": self.now(), "kind": kind,
                              "prior_gear": self._current_gear()}
            logger.info("host bridge: releasing GPU for %s (prior gear %s)",
                        kind, self.preparing["prior_gear"])
            self._save()
            self._spawn(self._prepare(), "prepare")

    def gpu_free(self) -> bool:
        try:
            return bool(self._gpu_free())
        except Exception:
            return False

    # ── notices ────────────────────────────────────────────────────────
    def notice(self, kind: str, source: str, detail: str = "") -> dict:
        if kind not in NOTICE_KINDS:
            raise ValueError(f"unknown notice kind {kind!r}")
        self.last_notice = {"kind": kind, "source": source, "detail": detail[:300],
                            "at": _iso(self.now())}
        self._save()

        if kind in GOING_AWAY:
            holds = self.live_holds()
            if holds:
                return {"reply": "not_yet",
                        "reason": "; ".join(f"{h['holder']}: {h['reason']}" for h in holds),
                        "eta_s": self._eta(holds), "holds": holds}
            if self.preparing is None and self.gpu_free():
                return {"reply": "ready"}
            self._start_preparing(kind)
            if self.gpu_free():
                return {"reply": "ready"}
            return {"reply": "not_yet", "reason": "releasing the GPU", "eta_s": None, "holds": []}

        if kind == "suspending":
            # No time to wait and no veto: start releasing, whatever the holds say.
            self._start_preparing(kind)
            return {"reply": "ack"}

        if kind == "resumed":
            prior = (self.preparing or {}).get("prior_gear")
            self.preparing = None
            self._save()
            if prior and prior not in ("?", "0"):
                logger.info("host bridge: resumed; restoring gear %s", prior)
                self._spawn(self._restore(prior), "restore")
            return {"reply": "ack", "restoring": prior}

        return {"reply": "ack"}

    def cancel_preparing(self) -> Optional[dict]:
        """The machine did not sleep after all (helper gave up): restore."""
        prior = (self.preparing or {}).get("prior_gear")
        self.preparing = None
        self._save()
        if prior and prior not in ("?", "0"):
            self._spawn(self._restore(prior), "restore")
        return {"restoring": prior}

    # ── requests ───────────────────────────────────────────────────────
    def file_request(self, kind: str, reason: str, evidence: str = "", by: str = "") -> dict:
        if kind not in REQUEST_KINDS:
            raise ValueError(f"unknown request kind {kind!r}")
        for r in self.requests.values():
            if r["kind"] == kind and r["resolved_at"] is None:
                r["count"] += 1
                r["last_at"] = self.now()
                self._save()
                return r
        rid = "r_" + secrets.token_hex(6)
        req = {"id": rid, "kind": kind, "reason": reason[:500], "evidence": evidence[:2000],
               "by": by[:100], "created_at": self.now(), "last_at": self.now(), "count": 1,
               "resolved_at": None, "resolved_by": None, "outcome": None}
        self.requests[rid] = req
        self._save()
        return req

    def resolve_request(self, rid: str, by: str, outcome: str) -> Optional[dict]:
        req = self.requests.get(rid)
        if req is None:
            return None
        req.update(resolved_at=self.now(), resolved_by=by[:100], outcome=outcome[:300])
        self._save()
        return req

    def open_requests(self) -> list[dict]:
        return [self._req_view(r) for r in self.requests.values() if r["resolved_at"] is None]

    @staticmethod
    def _req_view(r: dict) -> dict:
        v = dict(r)
        for k in ("created_at", "last_at", "resolved_at"):
            v[k] = _iso(v[k])
        return v

    # ── heartbeat / status ─────────────────────────────────────────────
    def heartbeat(self, info: dict) -> None:
        self.helper = {**{k: info[k] for k in list(info)[:20]}, "last_seen": self.now()}
        self._save()

    def helper_view(self) -> Optional[dict]:
        if not self.helper:
            return None
        v = dict(self.helper)
        age = self.now() - v["last_seen"]
        v["last_seen"] = _iso(v["last_seen"])
        v["age_s"] = int(age)
        v["stale"] = age > HELPER_STALE_S
        return v

    def status(self) -> dict:
        holds = self.live_holds()
        prep = None
        if self.preparing:
            prep = {**self.preparing, "since": _iso(self.preparing["since"])}
        return {
            "awake_required": bool(holds) or self.preparing is not None,
            "holds": holds,
            "gear": self._current_gear(),
            "gpu_free": self.gpu_free(),
            "preparing": prep,
            "last_notice": self.last_notice,
            "requests": self.open_requests(),
            "helper": self.helper_view(),
        }


# ── HTTP ───────────────────────────────────────────────────────────────

def load_token() -> Optional[str]:
    path = os.environ.get("HOST_BRIDGE_TOKEN_FILE", "/run/secrets/host_bridge_token")
    try:
        tok = Path(path).read_text().strip()
        return tok or None
    except Exception:
        return None


class HoldIn(BaseModel):
    holder: str = Field(..., max_length=100)
    reason: str = Field(..., max_length=300)
    ttl_s: float = Field(..., gt=0)


class RenewIn(BaseModel):
    ttl_s: float = Field(..., gt=0)


class NoticeIn(BaseModel):
    kind: str
    source: str = Field("helper", max_length=100)
    detail: str = Field("", max_length=300)


class RequestIn(BaseModel):
    kind: str
    reason: str = Field(..., max_length=500)
    evidence: str = Field("", max_length=2000)
    by: str = Field("", max_length=100)


class ResolveIn(BaseModel):
    by: str = Field(..., max_length=100)
    outcome: str = Field("", max_length=300)


def make_router(get_bridge: Callable[[], Optional[HostBridge]],
                token: Callable[[], Optional[str]] = load_token) -> APIRouter:
    r = APIRouter(prefix="/host", tags=["host-bridge"])

    def bridge() -> HostBridge:
        b = get_bridge()
        if b is None:
            raise HTTPException(503, "host bridge not initialized")
        return b

    def auth(given: Optional[str]) -> None:
        want = token()
        if not want:
            # Fail closed: without a configured token nothing may change state.
            raise HTTPException(503, "host bridge token not configured")
        if not given or not hmac.compare_digest(given, want):
            raise HTTPException(401, "bad or missing " + TOKEN_HEADER)

    @r.get("/status")
    async def status():
        return bridge().status()

    @r.post("/holds")
    async def add_hold(body: HoldIn, x_host_bridge_token: Optional[str] = Header(None)):
        auth(x_host_bridge_token)
        h = bridge().add_hold(body.holder, body.reason, body.ttl_s)
        return {"id": h["id"], "expires_at": _iso(h["expires_at"])}

    @r.post("/holds/{hid}/renew")
    async def renew(hid: str, body: RenewIn, x_host_bridge_token: Optional[str] = Header(None)):
        auth(x_host_bridge_token)
        h = bridge().renew_hold(hid, body.ttl_s)
        if h is None:
            raise HTTPException(404, "no such hold (expired?)")
        return {"id": hid, "expires_at": _iso(h["expires_at"])}

    @r.delete("/holds/{hid}")
    async def release(hid: str, x_host_bridge_token: Optional[str] = Header(None)):
        auth(x_host_bridge_token)
        return {"released": bridge().release_hold(hid)}

    @r.post("/notice")
    async def notice(body: NoticeIn, x_host_bridge_token: Optional[str] = Header(None)):
        auth(x_host_bridge_token)
        try:
            return bridge().notice(body.kind, body.source, body.detail)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.post("/notice/cancel")
    async def cancel(x_host_bridge_token: Optional[str] = Header(None)):
        auth(x_host_bridge_token)
        return bridge().cancel_preparing()

    @r.get("/requests")
    async def list_requests():
        return {"requests": bridge().open_requests()}

    @r.post("/requests")
    async def file_request(body: RequestIn, x_host_bridge_token: Optional[str] = Header(None)):
        auth(x_host_bridge_token)
        try:
            return HostBridge._req_view(bridge().file_request(body.kind, body.reason, body.evidence, body.by))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.post("/requests/{rid}/resolve")
    async def resolve(rid: str, body: ResolveIn, x_host_bridge_token: Optional[str] = Header(None)):
        auth(x_host_bridge_token)
        req = bridge().resolve_request(rid, body.by, body.outcome)
        if req is None:
            raise HTTPException(404, "no such request")
        return HostBridge._req_view(req)

    @r.post("/heartbeat")
    async def heartbeat(body: dict, x_host_bridge_token: Optional[str] = Header(None)):
        auth(x_host_bridge_token)
        bridge().heartbeat(body)
        return {"ok": True, "awake_required": bridge().status()["awake_required"]}

    return r
