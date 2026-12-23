#!/usr/bin/env python3
"""Mirror GAIA's issue ledger into beads, and bead status back to her (a0aw.1).

She writes /shared/issues/ledger.jsonl from inside gaia-mcp (issue_ledger.py).
The beads database is host-only (embedded Dolt), so this runs on the host:

  - each new `file` event  -> `bd create` (type bug, labels gaia-found,self-improvement),
                              titled as a sentence (her raw title may be snake_case),
                              her cause labelled as suspected; or, when an open bead
                              already has a title like it, a note on that bead
  - each `note` event      -> `bd note <bead> "GAIA: ..."`
  - each `status` event    -> investigating/proposed: bead in_progress + note;
                              fixed: note + label gaia-fixed-unverified (a person or
                              the promote step closes it), except fixed from a Samvega
                              replay (source samvega_replay: the finding the issue came
                              from was asked again and came out right), which closes it;
                              wontfix: note
  - then every mapped bead's current status goes back into beads.json, so she can
    see when an issue she filed was closed;
  - and the whole tracker is exported to tracker.jsonl (identity fields dropped),
    which she reads with issue(beads) / issue(bead).

Events are mirrored in order and the offset only advances past an event once
`bd` accepted it, so a failure retries on the next run. The shared volume is
reached through `docker exec` into the container (no root needed).

Usage: python3 scripts/gaia_issue_bridge.py [--container gaia-mcp] [--dry-run]
Run by the gaia-issue-bridge user timer (scripts/systemd/), or by hand.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time

ISSUES_DIR = "/shared/issues"
LABELS = "gaia-found,self-improvement"
REPLAY_SOURCE = "samvega_replay"      # samvega_review.REPLAY_SOURCE
DUPLICATE_SIMILARITY = 0.6            # issue_ledger.DUPLICATE_SIMILARITY
_TITLE_MAX = 100
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the and or of to in on for is was it she her i my me that this with as at by from be".split())


def _exec(container: str, cmd: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "exec", "-i", container, "sh", "-c", cmd],
                          input=stdin, capture_output=True, text=True, timeout=30)


def read_shared(container: str, name: str) -> str:
    r = _exec(container, f"cat {ISSUES_DIR}/{name} 2>/dev/null || true")
    if r.returncode != 0:
        raise RuntimeError(f"docker exec {container} failed: {r.stderr.strip()}")
    return r.stdout


def write_shared(container: str, name: str, text: str) -> None:
    path = f"{ISSUES_DIR}/{name}"
    r = _exec(container, f"mkdir -p {ISSUES_DIR} && cat > {path}.tmp && mv {path}.tmp {path}", stdin=text)
    if r.returncode != 0:
        raise RuntimeError(f"writing {path} failed: {r.stderr.strip()}")


def bd(*args: str, dry: bool = False) -> str:
    if dry:
        print("  [dry-run] bd", " ".join(a if len(a) < 60 else a[:57] + "..." for a in args))
        return "DRY-" + str(abs(hash(args)) % 10000)
    r = subprocess.run(["bd", *args], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"bd {args[0]} failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout.strip()


def _clip_words(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit - 1].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "…"


def readable_title(title: str, symptom: str = "") -> str:
    """Her title as a sentence (yjng): snake_case and kebab-case become words,
    the first letter capital, no trailing stop. A title of under four words
    says little on its own ("Attribution Error"), so her symptom follows it."""
    t = (title or "").strip().strip("`'\"")
    if "_" in t or (" " not in t and "-" in t):
        t = re.sub(r"[_-]+", " ", t)
    t = " ".join(t.split()).rstrip(". ")
    sym = " ".join((symptom or "").split()).rstrip(". ")
    if not t:
        t = sym
    elif len(t.split()) < 4 and sym and sym.lower() != t.lower():
        t = f"{t}: {sym[0].lower() + sym[1:]}"
    t = t[:1].upper() + t[1:]
    return _clip_words(t, _TITLE_MAX)


def _tokens(text: str) -> set:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP and len(w) > 1}


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def matching_bead(title: str, open_beads: list) -> dict | None:
    """An open bead whose title is like this one (yjng: dedupe against people's
    beads too, not only her own issues)."""
    best, score = None, 0.0
    for b in open_beads:
        sc = _similarity(title, b.get("title", ""))
        if sc > score:
            best, score = b, sc
    return best if score >= DUPLICATE_SIMILARITY else None


def open_beads(dry: bool = False) -> list:
    """Open beads' ids and titles (`bd list` hides closed ones; ~0.5 s). Empty
    if bd can't say: then nothing is deduped, as before."""
    if dry:
        return []
    try:
        data = json.loads(bd("list", "--json", "--brief", "--skip-labels", "--limit", "0"))
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as e:
        print(f"  open beads unavailable (no dedupe this run): {e}")
        return []
    rows = data.get("issues", []) if isinstance(data, dict) else data
    return [{"id": r.get("id"), "title": r.get("title", "")} for r in rows
            if isinstance(r, dict) and r.get("id") and r.get("status") != "closed"]


def describe(ev: dict) -> str:
    parts = [f"Filed by GAIA ({ev['id']}, source: {ev.get('source') or 'self'}).", ""]
    if ev.get("title") and readable_title(ev["title"]) != ev["title"]:
        parts += [f"Her title: {ev['title']}", ""]
    parts += [f"Symptom (as she describes it): {ev.get('symptom', '')}", "", "Evidence:"]
    marks = ev.get("evidence_verified") or []
    for i, line in enumerate(ev.get("evidence", [])):
        mark = "" if i >= len(marks) else ("[checked] " if marks[i] else "[NOT checked] ")
        parts.append(f"    {mark}{line}")
    cause = (ev.get("suspected_cause") or "").strip()
    if cause and cause.lower().rstrip(".") != "unknown":
        parts += ["", f"Suspected cause (her guess; not checked): {cause}"]
    if ev.get("playbook"):
        parts += ["", f"Playbook: {ev['playbook']}"]
    parts += ["", "Self-repair loop: knowledge/blueprints/SELF_REPAIR_LOOP.md"]
    return "\n".join(parts)


def mirror(ev: dict, mapping: dict, dry: bool, beads: list | None = None) -> None:
    kind, iid = ev.get("event"), ev.get("id")
    if kind == "file":
        title = readable_title(ev.get("title") or "", ev.get("symptom") or "") or iid
        same = matching_bead(title, beads or [])
        if same:
            bd("note", same["id"], f"GAIA filed {iid}, which looks like this bead: {title}\n\n{describe(ev)}",
               dry=dry)
            mapping[iid] = {"bead": same["id"], "bead_status": "open", "matched": True}
            print(f"  {iid} -> {same['id']} (matches an open bead)")
            return
        bead = bd("create", title, "-t", "bug", "-p", "2", "-l", LABELS,
                  "--external-ref", iid, "--description", describe(ev), "--silent", dry=dry)
        mapping[iid] = {"bead": bead.splitlines()[-1].strip(), "bead_status": "open"}
        if beads is not None:
            beads.append({"id": mapping[iid]["bead"], "title": title})
        print(f"  {iid} -> {mapping[iid]['bead']}")
        return
    bead = (mapping.get(iid) or {}).get("bead")
    if not bead:
        print(f"  skip {kind} for unmapped {iid}")
        return
    if kind == "note":
        bd("note", bead, f"GAIA: {ev.get('text', '')}", dry=dry)
    elif kind == "status":
        status, note = ev.get("status"), ev.get("note") or ""
        text = f"GAIA set status '{status}'" + (f": {note}" if note else "")
        replayed = status == "fixed" and ev.get("source") == REPLAY_SOURCE
        if (mapping.get(iid) or {}).get("matched"):
            # an open bead her issue matched (often a person's): report only;
            # its status and closing stay with whoever owns it
            bd("note", bead, f"GAIA ({iid}) set status '{status}'" + (f": {note}" if note else ""), dry=dry)
        elif replayed:
            bd("note", bead, text, dry=dry)
            bd("close", bead, "--reason", f"Samvega replay verified ({iid}): {note}"[:500], dry=dry)
            mapping[iid]["bead_status"] = "closed"
        else:
            if status in ("investigating", "proposed"):
                bd("update", bead, "--status", "in_progress", dry=dry)
            elif status == "fixed":
                bd("label", "add", bead, "gaia-fixed-unverified", dry=dry)
            bd("note", bead, text, dry=dry)
    print(f"  {iid} {kind} -> {bead}")


def refresh_status(mapping: dict, dry: bool) -> None:
    for entry in mapping.values():
        bead = entry.get("bead", "")
        if dry or not bead or bead.startswith("DRY-"):
            continue
        try:
            data = json.loads(bd("show", bead, "--json"))
            row = data[0] if isinstance(data, list) else data
            entry["bead_status"] = row.get("status")
            if row.get("close_reason"):
                entry["close_reason"] = row["close_reason"]
        except (RuntimeError, ValueError, IndexError) as e:
            print(f"  status of {bead} unavailable: {e}")


# 2026-11-24: she reads the whole tracker (issue_ledger.list_beads/get_bead).
# Identity fields stay out of her volume; the rest is what `bd show` gives.
TRACKER = "tracker.jsonl"
_TRACKER_DROP = ("owner", "created_by", "assignee", "_type", "lease_expires_at", "heartbeat_at")


def tracker_rows(export_text: str) -> list:
    rows = []
    for line in export_text.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        for k in _TRACKER_DROP:
            r.pop(k, None)
        if r.get("dependencies"):
            r["dependencies"] = [{"on": d.get("depends_on_id"), "type": d.get("type")}
                                 for d in r["dependencies"] if isinstance(d, dict)]
        if r.get("comments"):
            r["comments"] = [{"at": c.get("created_at"), "text": c.get("text", "")}
                             for c in r["comments"] if isinstance(c, dict)]
        rows.append(r)
    return rows


def export_tracker(container: str, dry: bool) -> None:
    if dry:
        print("  [dry-run] bd export -> tracker.jsonl")
        return
    rows = tracker_rows(bd("export"))
    write_shared(container, TRACKER, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"tracker: {len(rows)} beads exported")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--container", default="gaia-mcp")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    events = [json.loads(line) for line in read_shared(args.container, "ledger.jsonl").splitlines()
              if line.strip()]
    try:
        state = json.loads(read_shared(args.container, "beads.json") or "{}")
    except json.JSONDecodeError:
        state = {}
    mapping = state.get("issues", {})
    offset = int(state.get("ledger_offset", 0))

    pending = events[offset:]
    print(f"ledger: {len(events)} events, {len(pending)} new")
    error = None
    beads = open_beads(args.dry_run) if any(ev.get("event") == "file" for ev in pending) else []
    for ev in pending:
        try:
            mirror(ev, mapping, args.dry_run, beads)
        except RuntimeError as e:
            error = e
            print(f"  stopped at event {offset}: {e}", file=sys.stderr)
            break
        offset += 1

    refresh_status(mapping, args.dry_run)
    try:
        export_tracker(args.container, args.dry_run)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        print(f"  tracker export failed: {e}", file=sys.stderr)
    if not args.dry_run:
        write_shared(args.container, "beads.json", json.dumps(
            {"issues": mapping, "ledger_offset": offset, "synced_at": time.time()}, indent=1))
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
