#!/usr/bin/env python3
"""GAIA's service inventory, generated from the code (rdq1.1, 2026-12-01).

One source: what runs. For each service in docker-compose.yml it reads the
code that service actually runs (its /app mount, or what its Dockerfile
COPYs), plus the shared libraries it mounts, and writes:

  knowledge/blueprints/generated/<service>.md   routes, calls in and out,
                                                env, secrets, volumes, tasks
  knowledge/blueprints/generated/inventory.json the same, for tools
  knowledge/blueprints/generated/FINDINGS.md    calls to routes that don't
                                                exist, env drift, and more

Stdlib only, and no running services needed: it parses source (ast) and
`docker compose config`. Runs on the host or in gaia-doctor:

    python3 scripts/generate_inventory.py            # write
    python3 scripts/generate_inventory.py --check    # exit 1 if stale

Values of variables that look secret are never written: these files are
read into her own knowledge.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("GAIA_PROJECT_ROOT") or Path(__file__).resolve().parent.parent)
OUT = ROOT / "knowledge" / "blueprints" / "generated"
SKIP_DIRS = {"tests", "test", "__pycache__", "scratch", "node_modules", ".git", "venv", "build", "dist"}
SECRETISH = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.I)
URL_RE = re.compile(r"https?://([a-z0-9][a-z0-9_.-]*):(\d+)(/[^\s\"'{}?#]*)?", re.I)
HTTP_METHODS = {"get", "post", "put", "delete", "patch", "websocket", "api_route"}
LIBS = {"/gaia-common": "gaia-common", "gaia_engine": "gaia-engine"}


# ── compose ───────────────────────────────────────────────────────────────

def compose_config(files: list[str], profiles: tuple = ()) -> dict:
    cmd = ["docker", "compose", "--project-directory", str(ROOT)]
    for f in files:
        cmd += ["-f", str(ROOT / f)]
    for pr in profiles:
        cmd += ["--profile", pr]
    cmd += ["config", "--format", "json"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f"docker compose config failed: {r.stderr[:400]}")
    return json.loads(r.stdout)


def rel(p: str) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return p


def code_roots(name: str, svc: dict) -> tuple[list[Path], list[str]]:
    """The service's own code, and the shared libraries it mounts."""
    own, libs = [], []
    for v in svc.get("volumes") or []:
        if v.get("type") != "bind":
            continue
        src, tgt = v.get("source", ""), v.get("target", "")
        if tgt == "/app" and Path(src).is_dir():
            own.append(Path(src))
        for marker, lib in LIBS.items():
            if tgt.endswith(marker) and lib not in libs:
                libs.append(lib)
    build = svc.get("build") or {}
    if not own and build:
        ctx = Path(build.get("context") or ROOT)
        df = ctx / (build.get("dockerfile") or "Dockerfile")
        if df.exists():
            for line in df.read_text(errors="ignore").splitlines():
                m = re.match(r"\s*COPY\s+(?!--from)(?:--\S+\s+)*(\S+)\s+\S+", line)
                if m:
                    p = (ctx / m.group(1)).resolve()
                    if p.suffix == ".py" or (p.is_dir() and any(p.rglob("*.py"))):
                        own.append(p)
    return own, libs


def lib_root(lib: str) -> Path:
    return ROOT / ("gaia-common" if lib == "gaia-common" else "gaia-engine/gaia_engine")


def py_files(roots: list[Path]) -> list[Path]:
    out = []
    for r in roots:
        if r.is_file():
            out.append(r)
            continue
        for p in r.rglob("*.py"):
            parts = set(p.relative_to(r).parts)
            if parts & SKIP_DIRS or p.name.startswith("test_") or p.suffix != ".py":
                continue
            out.append(p)
    return sorted(set(out))


# ── source parsing ────────────────────────────────────────────────────────

def _str(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _fstring_path(node: ast.JoinedStr) -> tuple[str | None, str]:
    """(first {NAME} in the f-string, the literal path after it)."""
    name, path = None, ""
    for v in node.values:
        if isinstance(v, ast.FormattedValue) and name is None and not path:
            if isinstance(v.value, ast.Name):
                name = v.value.id
            elif isinstance(v.value, ast.Attribute):
                name = v.value.attr
            else:
                return None, ""
        elif isinstance(v, ast.Constant) and isinstance(v.value, str):
            path += v.value
        elif isinstance(v, ast.FormattedValue):
            path += "{}"
    return name, path


class FileScan(ast.NodeVisitor):
    def __init__(self, path: Path, text: str):
        self.path, self.text = path, text
        self.routes: list[dict] = []
        self.env: list[dict] = []
        self.urls: list[dict] = []          # literal http://host:port/path
        self.fcalls: list[dict] = []        # f"{NAME}/path"
        self.consts: dict[str, str] = {}    # NAME -> a URL found in its definition
        self.prefixes: dict[str, str] = {}  # router var -> prefix
        self.handler = "BaseHTTPRequestHandler" in text
        self._func: list[str] = []

    def loc(self, node) -> str:
        # The file, not the line: line numbers move with every edit, and the
        # drift check is for structure (routes, calls, env), not churn.
        return rel(str(self.path))

    def visit_FunctionDef(self, node):
        for d in node.decorator_list:
            if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in HTTP_METHODS:
                p = _str(d.args[0]) if d.args else None
                if p is not None:
                    var = d.func.value.id if isinstance(d.func.value, ast.Name) else ""
                    self.routes.append({"method": d.func.attr.upper().replace("API_ROUTE", "ANY"),
                                        "path": p, "router": var, "where": self.loc(node),
                                        "handler": node.name})
        self._func.append(node.name)
        self.generic_visit(node)
        self._func.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call) and getattr(node.value.func, "id", getattr(node.value.func, "attr", "")) == "APIRouter":
            for kw in node.value.keywords:
                if kw.arg == "prefix" and _str(kw.value) is not None:
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.prefixes[t.id] = _str(kw.value)
        for t in node.targets:
            if isinstance(t, ast.Name):
                for sub in ast.walk(node.value):
                    s = _str(sub)
                    if s and URL_RE.search(s):
                        self.consts.setdefault(t.id, s)
                        break
        self.generic_visit(node)

    def visit_Call(self, node):
        f = node.func
        fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        owner = ast.unparse(f.value) if isinstance(f, ast.Attribute) else ""
        if (fname == "get" and owner in ("os.environ", "environ")) or (fname == "getenv" and owner in ("os", "")):
            name = _str(node.args[0]) if node.args else None
            if name:
                default = ast.unparse(node.args[1]) if len(node.args) > 1 else None
                self.env.append({"name": name, "default": default, "where": self.loc(node)})
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if ast.unparse(node.value) in ("os.environ", "environ") and _str(node.slice):
            self.env.append({"name": _str(node.slice), "default": "(required)", "where": self.loc(node)})
        self.generic_visit(node)

    def visit_Compare(self, node):
        if self.handler and self._func and self._func[-1].startswith("do_"):
            left = ast.unparse(node.left)
            if left.endswith("path"):
                for c in node.comparators:
                    s = _str(c)
                    if s and s.startswith("/"):
                        self.routes.append({"method": self._func[-1][3:], "path": s, "router": "",
                                            "where": self.loc(node), "handler": self._func[-1]})
        self.generic_visit(node)

    def visit_Constant(self, node):
        s = _str(node)
        if s:
            for m in URL_RE.finditer(s):
                self.urls.append({"host": m.group(1).lower(), "port": int(m.group(2)),
                                  "path": m.group(3) or "", "where": self.loc(node)})

    def visit_JoinedStr(self, node):
        name, path = _fstring_path(node)
        if name and path.startswith("/"):
            self.fcalls.append({"name": name, "path": path.split("?")[0], "where": self.loc(node)})
        # a literal URL inside an f-string
        lit = "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
        for m in URL_RE.finditer(lit):
            self.urls.append({"host": m.group(1).lower(), "port": int(m.group(2)),
                              "path": m.group(3) or "", "where": self.loc(node)})
        for v in node.values:
            if isinstance(v, ast.FormattedValue):
                self.visit(v.value)


def scan_files(files: list[Path]) -> list[FileScan]:
    out = []
    for p in files:
        try:
            text = p.read_text(errors="ignore")
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        s = FileScan(p, text)
        s.visit(tree)
        out.append(s)
    return out


def include_prefixes(scans: list[FileScan]) -> dict[str, str]:
    """module stem -> prefix from app.include_router(module.router, prefix=...)."""
    out = {}
    for s in scans:
        for m in re.finditer(r"include_router\(\s*([A-Za-z_][\w]*)(?:\.router)?\s*(?:,\s*prefix\s*=\s*[\"']([^\"']*)[\"'])?",
                             s.text):
            if m.group(2):
                out[m.group(1).replace("_router", "")] = m.group(2)
    return out


# ── assembly ──────────────────────────────────────────────────────────────

def norm(path: str) -> str:
    path = re.sub(r"\{[^}]*\}", "{}", path.rstrip("/") or "/")
    return path


def route_matches(path: str, routes: set[str]) -> bool:
    """A {} on either side matches one path segment."""
    p = norm(path)
    if p in routes:
        return True
    call_pat = "^" + re.escape(p).replace(r"\{\}", "[^/]+") + "$"
    for r in routes:
        pat = "^" + re.escape(r).replace(r"\{\}", "[^/]+") + "$"
        if re.match(pat, p) or re.match(call_pat, r):
            return True
    return False


def build(prod: dict, cand: dict | None) -> dict:
    services = prod["services"]
    host_to_service = {}
    for n, s in services.items():
        host_to_service[n] = n
        if s.get("container_name"):
            host_to_service[s["container_name"]] = n
    port_of = {}
    for n, s in services.items():
        for e in s.get("expose") or []:
            port_of.setdefault(n, int(str(e).split("/")[0]))
        for p in s.get("ports") or []:
            if p.get("target"):
                port_of.setdefault(n, int(p["target"]))

    inv: dict = {"services": {}, "libraries": {}}
    lib_scans = {lib: scan_files(py_files([lib_root(lib)])) for lib in ("gaia-common", "gaia-engine")}

    for name, svc in sorted(services.items()):
        own, libs = code_roots(name, svc)
        scans = scan_files(py_files(own)) if own else []
        incl = include_prefixes(scans)
        routes = []
        for s in scans:
            stem = s.path.stem
            for r in s.routes:
                pre = s.prefixes.get(r["router"], "") + (incl.get(stem, "") if r["router"] == "router" else "")
                routes.append({**r, "path": (pre + r["path"]) or "/"})
        if name == "gaia-prime":   # the engine serves Prime's HTTP API
            for s in lib_scans["gaia-engine"]:
                routes += s.routes
        env = defaultdict(list)
        for s in scans:
            for e in s.env:
                env[e["name"]].append(e)
        cenv = svc.get("environment") or {}
        candenv = {}
        if cand:
            cs = cand["services"].get(f"{name}-candidate") or {}
            candenv = cs.get("environment") or {}
        inv["services"][name] = {
            "image": svc.get("image", ""),
            "code": [rel(str(p)) for p in own], "libraries": libs,
            "ports": sorted({p.get("target") for p in svc.get("ports") or [] if p.get("target")}),
            "secrets": sorted(x.get("source") for x in svc.get("secrets") or []),
            "volumes": [{"target": v.get("target"), "source": rel(v.get("source", "")) if v.get("type") == "bind" else v.get("source"),
                         "mode": "ro" if v.get("read_only") else "rw", "type": v.get("type")}
                        for v in svc.get("volumes") or []],
            "routes": sorted(routes, key=lambda r: (r["path"], r["method"])),
            "env": {k: {"code": sorted({str(e["default"]) for e in v}), "where": [e["where"] for e in v][:4],
                        "compose": _shown(k, cenv.get(k)), "candidate": _shown(k, candenv.get(k)) if cand else None}
                    for k, v in sorted(env.items())},
            "compose_only_env": sorted(k for k in cenv if k not in env),
            "_scans": scans, "_port": port_of.get(name),
        }
    for lib, scans in lib_scans.items():
        inv["libraries"][lib] = {"_scans": scans}

    # calls between services
    def resolve(host: str, port: int) -> str | None:
        if host in host_to_service:
            return host_to_service[host]
        return None

    calls = []
    for owner, data in list(inv["services"].items()) + [(k, v) for k, v in inv["libraries"].items()]:
        for s in data["_scans"]:
            for u in s.urls:
                tgt = resolve(u["host"], u["port"])
                if tgt is None and u["host"] in ("localhost", "127.0.0.1"):
                    continue
                if tgt and u["path"] not in ("", "/"):
                    calls.append({"from": owner, "to": tgt, "path": norm(u["path"]), "where": u["where"],
                                  "port": u["port"]})
            consts = dict(s.consts)
            for f in s.fcalls:
                url = consts.get(f["name"])
                if not url:
                    continue
                m = URL_RE.search(url)
                tgt = resolve(m.group(1).lower(), int(m.group(2))) if m else None
                if tgt:
                    base = m.group(3) or ""
                    calls.append({"from": owner, "to": tgt, "path": norm(base + f["path"]), "where": f["where"],
                                  "port": int(m.group(2))})
    seen = set()
    uniq = []
    for c in calls:
        k = (c["from"], c["to"], c["path"], c["where"])
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    for c in uniq:
        t = inv["services"].get(c["to"])
        rs = {norm(r["path"]) for r in t["routes"]} if t else set()
        # A port other than the service's own is another listener in that
        # container (gaia-core's embedded engine on 8092): its routes aren't
        # the service's, so whether they exist is not known here.
        port = c.pop("port", None)
        own = t.get("_port") if t else None
        if port and own and port not in (own, own + 1):
            c["exists"] = None
            c["listener"] = port
        else:
            c["exists"] = route_matches(c["path"], rs) if rs else None
    inv["calls"] = sorted(uniq, key=lambda c: (c["from"], c["to"], c["path"]))

    inv["health"] = health_checks(prod, cand)

    # What code can't say (role, purpose) comes from one hand-kept file.
    intent_path = ROOT / "knowledge" / "blueprints" / "intent.json"
    intent = json.loads(intent_path.read_text()).get("services", {}) if intent_path.exists() else {}
    for n, d in inv["services"].items():
        d["role"] = (intent.get(n) or {}).get("role", "")
        d["purpose"] = (intent.get(n) or {}).get("purpose", "")

    # mcp tools
    inv["tools"] = domain_tools()
    inv["sleep_tasks"] = sleep_tasks()
    for d in list(inv["services"].values()) + list(inv["libraries"].values()):
        d.pop("_scans", None)
    return inv


_HC_URL = re.compile(r"https?://(?:localhost|127\.0\.0\.1)(:\d+)?([^\s'\"]*)")


def health_checks(prod: dict, cand: dict | None) -> dict:
    """Each container's health URL as seen from the gaia network, from its
    compose healthcheck: gaia-doctor watches exactly these (rdq1.1). A
    service behind a compose profile isn't in the resolved config, so it
    isn't watched unless started on purpose."""
    out = {}
    for conf, is_cand in ((prod, False), (cand, True)):
        for n, s in sorted(((conf or {}).get("services") or {}).items()):
            test = " ".join((s.get("healthcheck") or {}).get("test") or [])
            m = _HC_URL.search(test)
            if not m:
                continue
            host = s.get("container_name") or n
            out[host] = {"url": f"http://{host}{m.group(1) or ''}{m.group(2)}", "candidate": is_cand}
    return out


def _shown(name: str, value):
    if value is None:
        return None
    return "(set)" if SECRETISH.search(name) else str(value)


def domain_tools() -> dict:
    p = ROOT / "gaia-common/gaia_common/utils/domain_tools.py"
    tree = ast.parse(p.read_text())
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if getattr(tgt, "id", "") == "DOMAIN_TOOLS":
                try:
                    tools = ast.literal_eval(node.value)
                except ValueError:
                    return {}
                out = {}
                for dom, spec in tools.items():
                    for act, a in (spec.get("actions") or {}).items():
                        tier = a.get("authority") or ("T3" if a.get("sensitive") else "T1")
                        out[f"{dom}.{act}"] = {"legacy": a.get("maps_to"), "tier": tier, "writes": bool(a.get("writes"))}
                return out
    return {}


def sleep_tasks() -> list[str]:
    p = ROOT / "gaia-core/gaia_core/cognition/sleep_task_scheduler.py"
    return sorted(set(re.findall(r'task_id="([a-z0-9_]+)"', p.read_text()))) if p.exists() else []


# ── rendering ─────────────────────────────────────────────────────────────

HEADER = ("Generated by `scripts/generate_inventory.py` from the code and `docker compose config`. "
          "Don't edit: change the code and regenerate.")


def render_service(name: str, d: dict, calls: list[dict]) -> str:
    L = [f"# {name}", "", HEADER, ""]
    if d.get("role") or d.get("purpose"):
        L += [f"**{d.get('role') or name}**: {d.get('purpose') or ''} "
              "(from `knowledge/blueprints/intent.json`, the one hand-kept part)", ""]
    L += [f"- Code: {', '.join(d['code']) or '(image only)'}",
          f"- Libraries: {', '.join(d['libraries']) or 'none'}",
          f"- Image: `{d['image']}`" if d["image"] else "- Image: (built)",
          f"- Host ports: {', '.join(map(str, d['ports'])) or 'none'}",
          f"- Secrets: {', '.join(d['secrets']) or 'none'}", ""]
    if d["volumes"]:
        L += ["## Volumes", "", "| In container | From | Mode |", "|---|---|---|"]
        L += [f"| {v['target']} | {v['source']} | {v['mode']} |" for v in d["volumes"]]
        L.append("")
    L += ["## HTTP routes", ""]
    if d["routes"]:
        L += ["| Method | Path | Handler | Where |", "|---|---|---|---|"]
        L += [f"| {r['method']} | `{r['path']}` | {r['handler']} | {r['where']} |" for r in d["routes"]]
    else:
        L.append("None found in its code.")
    out = [c for c in calls if c["from"] == name]
    inc = [c for c in calls if c["to"] == name]
    L += ["", "## Calls to other services", ""]
    if out:
        L += ["| To | Path | Route exists | Where |", "|---|---|---|---|"]
        L += [f"| {c['to']} | `{c['path']}` | {_yn(c['exists'])} | {c['where']} |" for c in out]
    else:
        L.append("None found.")
    L += ["", "## Called by", ""]
    if inc:
        L += ["| From | Path | Route exists | Where |", "|---|---|---|---|"]
        L += [f"| {c['from']} | `{c['path']}` | {_yn(c['exists'])} | {c['where']} |" for c in inc]
    else:
        L.append("No caller found in code (a browser or person may still call it).")
    L += ["", "## Environment", "", "| Variable | Code default | Compose | Candidate |", "|---|---|---|---|"]
    for k, e in d["env"].items():
        code = "; ".join(x[:60] for x in e["code"])
        L.append(f"| {k} | `{code}` | {_cell(e['compose'])} | {_cell(e['candidate'])} |")
    if d["compose_only_env"]:
        L += ["", "Set in compose but not read by its own code (a library may read it): "
              + ", ".join(f"`{k}`" for k in d["compose_only_env"])]
    L.append("")
    return "\n".join(L)


def _yn(v):
    return "yes" if v else ("NO" if v is False else "?")


def _cell(v):
    return "-" if v is None else f"`{v[:60]}`"


def findings(inv: dict) -> str:
    L = ["# Inventory findings", "", HEADER, ""]
    bad = [c for c in inv["calls"] if c["exists"] is False]
    L += [f"## Calls to routes that don't exist ({len(bad)})", ""]
    L += [f"- {c['from']} -> {c['to']} `{c['path']}` ({c['where']})" for c in bad] or ["None."]
    L += ["", "## Env: candidate differs from production", ""]
    n = 0
    for s, d in inv["services"].items():
        for k, e in d["env"].items():
            if e["candidate"] is not None and e["compose"] != e["candidate"] and not SECRETISH.search(k):
                L.append(f"- {s} `{k}`: prod `{e['compose']}`, candidate `{e['candidate']}`")
                n += 1
    if not n:
        L.append("None.")
    L += ["", "## Env read with different defaults in different places", ""]
    n = 0
    for s, d in inv["services"].items():
        for k, e in d["env"].items():
            if len(e["code"]) > 1:
                L.append(f"- {s} `{k}`: " + " / ".join(f"`{x[:50]}`" for x in e["code"]))
                n += 1
    if not n:
        L.append("None.")
    L += ["", "## Writable mounts of the whole repo", ""]
    n = 0
    for s, d in inv["services"].items():
        for v in d["volumes"]:
            if v["type"] == "bind" and v["source"] in (".", str(ROOT)) and v["mode"] == "rw":
                L.append(f"- {s}: `{v['target']}` rw")
                n += 1
    if not n:
        L.append("None.")
    L.append("")
    return "\n".join(L)


# ── References in the written blueprints (o8py) ──────────────────────────
# She reads her blueprints and founding documents before she changes code
# (nr5h.1), so a file or module they name that no longer exists misleads her.
REF_DOCS = ("knowledge/blueprints/*.md", "knowledge/system_reference/core_documents/*.md")
# Not SKIP_DIRS: a document may rightly name a test file.
REF_SKIP_DIRS = {"__pycache__", "scratch", "node_modules", ".git", "venv", "build", "dist", "archive"}
# <!-- historical: why --> as a document's first line: kept as written, its
# references aren't problems (codemind_docs never fetches it into a fix).
_HISTORICAL = re.compile(r"\A\s*<!--\s*historical\b[^>]*-->", re.I)
# A concept or proposal names files it would create: "**Status:** Concept ...".
_CONCEPT = re.compile(r"^\*\*Status:\*\*\s*(?:Concept|Proposed|Proposal)\b", re.M | re.I)
# A reference that says it's gone or not yet built: `x.py` (removed), (planned), (proposed), (not built).
_INTENDED = re.compile(r"\s*[*_]*\((?:removed|retired|planned|proposed|not built)\b", re.I)
_REF = re.compile(r"`([A-Za-z0-9_.\-/]+\.(?:py|md|json|yaml|yml|sh|toml)|gaia_[a-z_]+(?:\.[A-Za-z_0-9]+)+)`")


def repo_files() -> tuple[set, set]:
    files: set = set()
    for d, ds, fs in os.walk(ROOT):
        ds[:] = sorted(x for x in ds if x not in REF_SKIP_DIRS and (x == ".claude" or not x.startswith(".")))
        files.update(str((Path(d) / f).relative_to(ROOT)) for f in fs)
    dirs = {str(Path(f).parent) for f in files}
    return files, {p for d in dirs for p in [d, *map(str, Path(d).parents)] if p != "."}


def historical_docs() -> list:
    """The blueprints and founding documents marked historical."""
    return [rel(str(d)) for pattern in REF_DOCS for d in sorted(ROOT.glob(pattern))
            if _HISTORICAL.match(d.read_text(errors="ignore"))]


def concept_docs() -> list:
    """The blueprints whose status says Concept or Proposed."""
    return [rel(str(d)) for pattern in REF_DOCS for d in sorted(ROOT.glob(pattern))
            if not _HISTORICAL.match(t := d.read_text(errors="ignore")) and _CONCEPT.search(t[:2000])]


def references() -> dict:
    """{doc: [references to files or modules that don't exist]}. Left out:
    documents marked historical, concepts and proposals, and references the
    text says are removed or planned."""
    files, dirs = repo_files()
    ends = {"/".join(f.split("/")[i:]) for f in files for i in range(f.count("/") + 1)}   # every path suffix

    def exists(ref: str) -> bool:
        r = ref.strip("/")
        if r.startswith("gaia_") and not r.endswith((".py", ".md", ".json", ".yaml", ".yml", ".sh", ".toml")):
            parts = r.split(".")       # a module, maybe with a name in it: gaia_common.utils.x.func
            least = 1 if len(parts) == 2 else 2      # package.Name, or package.module[.name]
            return any(f"{'/'.join(parts[:n])}{tail}" in ends for n in range(len(parts), least - 1, -1)
                       for tail in (".py", "/__init__.py")) or "/".join(parts) in dirs
        return r in ends
    out: dict = {}
    for pattern in REF_DOCS:
        for doc in sorted(ROOT.glob(pattern)):
            text = doc.read_text(errors="ignore")
            if _HISTORICAL.match(text) or _CONCEPT.search(text[:2000]):
                continue
            missing = sorted({m.group(1) for m in _REF.finditer(text)
                              if not m.group(1).startswith("/") and not exists(m.group(1))
                              and not _INTENDED.match(text, m.end())})
            if missing:
                out[rel(str(doc))] = missing
    return out


def render_references(refs: dict) -> str:
    L = ["# References that lead nowhere", "", HEADER, "",
         "Files and modules named in the blueprints and founding documents that don't exist in the repo.", ""]
    n = sum(len(v) for v in refs.values())
    L += [f"## {n} in {len(refs)} documents", ""]
    for doc, missing in refs.items():
        L += [f"- {doc}: " + ", ".join(f"`{m}`" for m in missing)]
    if not refs:
        L.append("None.")
    ideas = concept_docs()
    if ideas:
        L += ["", "## Concepts and proposals", "",
              "Their status says Concept or Proposed, so the files they name are proposed; not checked:", ""]
        L += [f"- {d}" for d in ideas]
    old = historical_docs()
    if old:
        L += ["", "## Marked historical", "",
              "Kept as written, never fetched into a fix, references not checked:", ""]
        L += [f"- {d}" for d in old]
    L.append("")
    return "\n".join(L)


def render(inv: dict) -> dict[str, str]:
    files = {f"{n}.md": render_service(n, d, inv["calls"]) for n, d in inv["services"].items()}
    files["FINDINGS.md"] = findings(inv)
    files["inventory.json"] = json.dumps(inv, indent=1, sort_keys=True) + "\n"
    idx = ["# Generated service inventory", "", HEADER, "",
           "| Service | Routes | Calls out | Called by | Code |", "|---|---|---|---|---|"]
    for n, d in inv["services"].items():
        idx.append(f"| [{n}]({n}.md) | {len(d['routes'])} | {sum(c['from'] == n for c in inv['calls'])} | "
                   f"{sum(c['to'] == n for c in inv['calls'])} | {', '.join(d['code']) or '-'} |")
    idx += ["", f"Tools: {len(inv['tools'])} actions (see AUTHORITY_TIERS.md). "
            f"Sleep tasks: {', '.join(inv['sleep_tasks'])}.", "", "[Findings](FINDINGS.md) · "
            "[References that lead nowhere](REFERENCES.md)", ""]
    files["README.md"] = "\n".join(idx)
    files["REFERENCES.md"] = render_references(references())
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if the generated files are stale")
    a = ap.parse_args()
    # docker-compose.override.yml is applied by plain `docker compose`, which
    # is how production runs: leaving it out described a different stack.
    prod = compose_config(["docker-compose.yml"] + (["docker-compose.override.yml"]
                          if (ROOT / "docker-compose.override.yml").exists() else []))
    try:
        # The "ha" profile is how the candidates run (gaia-core and gaia-mcp
        # candidates exist only under it).
        cand = compose_config(["docker-compose.candidate.yml", "docker-compose.ha.yml"], ("ha",))
    except SystemExit:
        cand = None
    files = render(build(prod, cand))
    if a.check:
        stale = [n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_text() != t]
        extra = [p.name for p in OUT.glob("*") if p.name not in files] if OUT.exists() else []
        if stale or extra:
            print("stale: " + ", ".join(stale + extra))
            return 1
        print("inventory current")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (OUT / n).write_text(t)
    for p in OUT.glob("*"):
        if p.name not in files:
            p.unlink()
    print(f"wrote {len(files)} files to {rel(str(OUT))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
