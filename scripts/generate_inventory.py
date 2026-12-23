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
# unsloth_compiled_cache: unsloth writes it at train time (git-ignored); its
# UNSLOTH_* reads are the library's, and a checkout without it got other counts.
SKIP_DIRS = {"tests", "test", "__pycache__", "scratch", "node_modules", ".git", "venv", "build", "dist",
             "unsloth_compiled_cache"}
SECRETISH = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.I)
URL_RE = re.compile(r"https?://([a-z0-9][a-z0-9_.-]*):(\d+)(/[^\s\"'{}?#]*)?", re.I)
HTTP_METHODS = {"get", "post", "put", "delete", "patch", "websocket", "api_route"}
LIBS = {"/gaia-common": "gaia-common", "gaia_engine": "gaia-engine"}
ENVIRON = ("os.environ", "_os.environ", "environ")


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


def build_scripts(svc: dict) -> list[Path]:
    """Shell scripts the service's Dockerfile copies in (its entrypoint): they
    read env too. gaia-prime's code is the engine, but its container runs
    gaia-prime/entrypoint.sh (PRIME_PORT, PRIME_AUTOLOAD; s762)."""
    build = svc.get("build") or {}
    if not build:
        return []
    ctx = Path(build.get("context") or ROOT)
    df = ctx / (build.get("dockerfile") or "Dockerfile")
    out = []
    if df.exists():
        for line in df.read_text(errors="ignore").splitlines():
            m = re.match(r"\s*COPY\s+(?!--from)(?:--\S+\s+)*(.+?)\s+\S+\s*$", line)
            for src in (m.group(1).split() if m else []):
                p = (ctx / src).resolve()
                if p.suffix == ".sh" and p.is_file() and p not in out:
                    out.append(p)
    return out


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
        self._stack: list = []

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

    def visit_ClassDef(self, node):
        """pydantic BaseSettings: each field is read from PREFIX + NAME."""
        if any(ast.unparse(b).endswith("BaseSettings") for b in node.bases):
            prefix = ""
            for item in ast.walk(node):
                if isinstance(item, ast.Assign) and any(getattr(t, "id", "") == "env_prefix" for t in item.targets):
                    prefix = _str(item.value) or prefix
                elif isinstance(item, ast.keyword) and item.arg == "env_prefix":
                    prefix = _str(item.value) or prefix
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    v = item.value
                    if isinstance(v, ast.Call) and getattr(v.func, "id", "") == "Field":
                        v = next((k.value for k in v.keywords if k.arg == "default"), v.args[0] if v.args else None)
                    self.env.append({"name": (prefix + item.target.id).upper(),
                                     "default": ast.unparse(v) if v is not None else None,
                                     "where": self.loc(item), "line": item.lineno, "text": "BaseSettings field"})
        self.generic_visit(node)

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
        if (fname == "get" and owner in ENVIRON) or (fname == "getenv" and owner in ("os", "_os", "")):
            name = _str(node.args[0]) if node.args else None
            if name:
                default = ast.unparse(node.args[1]) if len(node.args) > 1 else None
                self.env.append({"name": name, "default": default, "where": self.loc(node), **self.site(node)})
        self.generic_visit(node)

    def site(self, node) -> dict:
        """The line a read is on, and the expression around it: the flag
        ledger says where each flag is read and tells a toggle (compared with
        "1") from a number (int(...))."""
        n = getattr(node, "lineno", 0)
        top = node
        ancestors = self._stack[:-1] if self._stack and self._stack[-1] is node else self._stack
        for parent in list(reversed(ancestors))[:5]:
            if not isinstance(parent, ast.expr) or isinstance(parent, (ast.Dict, ast.List, ast.Tuple, ast.Set,
                                                                       ast.JoinedStr, ast.Lambda)):
                break
            top = parent
        try:
            text = ast.unparse(top)
        except Exception:
            text = ""
        return {"line": n, "text": text[:240]}

    def visit(self, node):
        self._stack.append(node)
        try:
            return super().visit(node)
        finally:
            self._stack.pop()

    def helper_reads(self, tree):
        """Reads through a small helper that takes the name: def _cfg(key, d):
        return os.environ.get(key, d), then _cfg("X_THRESHOLD", 0.5)."""
        readers = {}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            params = [a.arg for a in fn.args.args]
            for c in ast.walk(fn):
                if isinstance(c, ast.Call) and c.args and isinstance(c.args[0], ast.Name) and c.args[0].id in params:
                    f = c.func
                    fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                    owner = ast.unparse(f.value) if isinstance(f, ast.Attribute) else ""
                    if (fname == "get" and owner in ENVIRON) or (fname == "getenv" and owner in ("os", "_os", "")):
                        at = params.index(c.args[0].id)
                        # the helper's own default for the next parameter, when a call leaves it out
                        dflt = None
                        if at + 1 < len(params):
                            k = at + 1 - (len(params) - len(fn.args.defaults))
                            if 0 <= k < len(fn.args.defaults):
                                dflt = ast.unparse(fn.args.defaults[k])
                        readers[fn.name] = (at - (1 if params[:1] == ["self"] else 0), dflt)
        if not readers:
            return
        for c in ast.walk(tree):
            if not isinstance(c, ast.Call):
                continue
            fname = c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "")
            if fname not in readers:
                continue
            i, dflt = readers[fname]
            if i < 0 or len(c.args) <= i:
                continue
            name = _str(c.args[i])
            if name and re.fullmatch(r"[A-Z][A-Z0-9_]+", name):
                default = ast.unparse(c.args[i + 1]) if len(c.args) > i + 1 else dflt
                self.env.append({"name": name, "default": default, "where": self.loc(c), **self.site(c)})

    def visit_Subscript(self, node):
        if ast.unparse(node.value) in ENVIRON and _str(node.slice):
            self.env.append({"name": _str(node.slice), "default": "(required)", "where": self.loc(node),
                             **self.site(node), "store": isinstance(node.ctx, (ast.Store, ast.Del))})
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
        s.helper_reads(tree)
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
            "_scans": scans, "_port": port_of.get(name), "_shell": build_scripts(svc),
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
    inv["flags"] = build_flags(inv, prod, cand)
    for d in list(inv["services"].values()) + list(inv["libraries"].values()):
        d.pop("_scans", None)
        d.pop("_shell", None)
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


# ── Flag ledger (vgct) ───────────────────────────────────────────────────
# Azrael, 2026-12-23: systems added behind flags were each tested alone, so
# switching several on may interact and cost speed. The ledger lists every
# behaviour toggle her code reads, where, its default in code and the value
# compose gives production and the candidates. What a toggle does, its kind,
# cost and interactions are hand-kept in knowledge/blueprints/flags_intent.json.
FLAGS_INTENT = "knowledge/blueprints/flags_intent.json"
# Candidate code mirrors these services; production is the live truth, so a
# flag read only in a candidate is work in flight. candidates/gaia-prime is a
# separate build (raw vLLM), not a mirror. gaia-doctor runs from candidates/.
CANDIDATE_MIRRORS = ("gaia-audio", "gaia-common", "gaia-core", "gaia-mcp", "gaia-orchestrator",
                     "gaia-study", "gaia-web")
BOOLISH = {"0", "1", "true", "false", "yes", "no", "on", "off", "y", "n"}
_TRUE, _FALSE = {"1", "true", "yes", "on", "y"}, {"0", "false", "no", "off", "n", ""}
_BOOL_SITE = re.compile(r"""(?:==|!=|\bin|not in)\s*[\(\[\{]?\s*["'](?:1|0|true|false|yes|no|on|off)["']"""
                        r"""|\.lower\(\)\s*(?:in|==|!=|not in)|\b_?(?:flag|truthy|as_bool|env_bool|bool)\(""", re.I)
_MODE_SITE = re.compile(r"""(?:==|!=)\s*["'][a-z][a-z_\-]{1,20}["']|\bin\s*\(\s*["'][a-z][a-z_\-]{1,20}["']\s*,""")
_NUM_SITE = re.compile(r"\b(?:int|float)\(")
# A name made of these words is plain config, unless it also says it switches something.
CONFIG_WORDS = {"URL", "URI", "URLS", "ENDPOINT", "HOST", "PORT", "PATH", "PATHS", "DIR", "DIRS", "FILE", "ROOT",
                "ROOTS", "MODEL", "NAME", "LEVEL", "ID", "IDS", "TZ", "LAT", "LON", "CITY", "EMAIL", "USER", "GID",
                "UID", "HOME", "CHANNELS", "GUILD", "REPO", "BRANCH", "TIMEOUT", "INTERVAL", "SECONDS", "SEC", "S",
                "MS", "MB", "GB", "BYTES", "KB", "SIZE", "LIMIT", "MAX", "MIN", "THRESHOLD", "BUDGET", "TOKENS",
                "TEMP", "TEMPERATURE", "CTX", "WORKERS", "THREADS", "LAYERS", "SLOTS", "RATIO", "RATE", "COUNT", "N",
                "DEPTH", "TOP", "K", "P", "WEIGHT", "DECAY", "CAP", "VERSION", "LOCALE", "LANG", "AVATAR", "FLOOR",
                "HALFLIFE", "HOURS", "DAYS", "MINUTES", "UTIL", "MARGIN", "TTL", "COOLDOWN", "GRACE", "WINDOW",
                "LOG", "QUEUE", "LABEL", "OFFSET", "ADAPTER", "SCALE", "EXAMPLES", "RANK", "ALPHA", "LR",
                "EPOCHS", "BATCH", "SAMPLES", "VISIBLE", "WEBHOOK", "CARD", "ROLE", "PRESET", "CONTAINER",
                "CONTAINERS", "TENANTS", "STORAGE", "MESSAGES", "EXCHANGES", "ANCHOR", "LAYERS", "CHARS", "STATE"}
TOGGLE_WORDS = re.compile(r"(?:^|_)(?:ENABLED?|DISABLED?|DISABLE|SKIP|ALLOW|FORCE|STRICT|DRY_RUN|DEBUG|USE|NO|ONLY|"
                          r"BYPASS|REQUIRE|AUTO\w*|AUTOLOAD)(?:_|$)")


def _config_name(name: str) -> bool:
    return bool(set(name.split("_")) & CONFIG_WORDS) and not TOGGLE_WORDS.search(name)


MODE_NAME = re.compile(r"(?:MODE|VERDICT|BACKEND|STRATEGY|POLICY|FORMAT|GEAR|DEVICE|_STATE$|PROFILE|TIER$|KIND$)")
# What a toggle touches, from the module that reads it and its own name.
TOUCHES = (
    ("prompt", r"prompt|persona|identity|primer|self_model|world_state|temporal|locality"),
    ("routing", r"rout|triage|intent|agent_core|model_pool|escalat|dispatch|deliberat"),
    ("judge", r"judge|ground|critic|pre_send|verdict|samvega|polygraph|discern|quality_gate|reflect"),
    ("observer", r"observer|voice_gate|conscien"),
    ("gear", r"lifecycle|gear|consciousness|handoff|gpu_|gearbox|tenant|resting|orchestrat"),
    ("audio", r"audio|asr|stt|tts|whisper|speech|listen"),
    ("vision", r"vision|image|mmproj|media|camera|visual"),
    ("kv", r"\bkv|kv_|prefix_cache|snapshot|continuity|warm"),
    ("memory", r"memory|cfr|rag\b|_rag|vector|palace|recall|knowledge_graph|session"),
    ("tools", r"mcp|tool|approval|authority|sandbox"),
    ("sleep", r"sleep|dream|heartbeat|meditat|thought_seed"),
    ("training", r"train|study|lora|adapter|bake|qlora|curricul"),
    ("affect", r"affect|apprais|drive"),
)
# Read by a runtime or third-party image, not GAIA's code: not "read nowhere".
EXTERNAL_ENV = re.compile(r"^(?:LT_|ES_|LS_|XPACK_|NVIDIA_|PYTHON|PYTORCH_|TRANSFORMERS_|LD_|DOZZLE_|PROMPTFOO_|"
                          r"NOTEBOOKLM_|VLLM_|HF_|CUDA_|OMP_|TZ$|HOME$|HOST$|PATH$)")
SAFETY_NAME = re.compile(r"SHIELD|CIRCUIT|BREAKER|APPROVAL|AUTHORITY|PRIVACY|CONSENT|SANDBOX|BLAST|SOVEREIGN", re.I)


def _plain(v) -> str | None:
    """A default as code writes it ('0') or a compose value, as the string the env holds."""
    if v is None or v == "None":
        return None
    v = str(v)
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        v = v[1:-1]
    return v


def _norm(v: str | None) -> str | None:
    if v is None:
        return None
    lv = v.strip().lower()
    return "on" if lv in _TRUE else ("off" if lv in _FALSE else v.strip())


def _flag_kind(name: str, reads: list, values: list, described: bool) -> str | None:
    """'toggle', 'mode', or None for plain config (URLs, paths, numbers)."""
    sites = " ".join(r["text"] for r in reads)
    vals = [v.strip().lower() for v in values if v is not None and v.strip() != ""]
    config = _config_name(name)
    if described:
        if not vals or set(vals) <= BOOLISH:
            return "toggle"
        return "mode" if all(re.fullmatch(r"[a-z][a-z0-9_\-]{0,23}", v) for v in vals) else "value"
    if TOGGLE_WORDS.search(name) and (not vals or set(vals) <= BOOLISH):
        return "toggle"
    if config:
        return None
    if _BOOL_SITE.search(sites) and not _NUM_SITE.search(sites):
        return "toggle"
    if vals and set(vals) <= BOOLISH and not _NUM_SITE.search(sites):
        return "toggle"
    if (MODE_NAME.search(name) or _MODE_SITE.search(sites)) and vals and \
            all(re.fullmatch(r"[a-z][a-z0-9_\-]{0,23}", v) for v in vals):
        return "mode"
    return None


def _touches(name: str, paths: list) -> list:
    hay = (name + " " + " ".join(paths)).lower()
    return [t for t, pat in TOUCHES if re.search(pat, hay)]


def build_flags(inv: dict, prod: dict, cand: dict | None) -> dict:
    lib_users = defaultdict(list)
    for n, d in inv["services"].items():
        for lib in d["libraries"]:
            lib_users[lib].append(n)
    reads: dict = defaultdict(list)       # name -> [{where, line, default, text, by}]
    seen = set()

    def add(e, by, users):
        if e.get("store") or SECRETISH.search(e["name"]):
            return
        k = (e["name"], e["where"], e.get("line"))
        if k in seen:      # the same code run by more services (the engine is Prime's own code and a library)
            for r in reads[e["name"]]:
                if (r["where"], r["line"]) == k[1:]:
                    r["users"] = sorted(set(r["users"]) | set(users))
            return
        seen.add(k)
        reads[e["name"]].append({"where": e["where"], "line": e.get("line", 0), "text": e.get("text", ""),
                                 "default": _plain(e["default"]), "by": by, "users": users})
    for n, d in inv["services"].items():
        for s in d["_scans"]:
            for e in s.env:
                add(e, n, [n])
    for lib, d in inv["libraries"].items():
        for s in d["_scans"]:
            for e in s.env:
                add(e, lib, lib_users.get(lib, []))
    # Entrypoints and other shell the services run: ${NAME:-default}, $NAME.
    for n, d in inv["services"].items():
        dirs = {ROOT / Path(c).parts[0] for c in d["code"] if not c.startswith(("/", "candidates"))}
        dirs |= {ROOT / Path(*Path(c).parts[:2]) for c in d["code"] if c.startswith("candidates/")}
        scripts = []
        for base in sorted(dirs):
            for sh in sorted(base.rglob("*.sh")) if base.is_dir() else []:
                if not set(sh.relative_to(base).parts) & SKIP_DIRS:
                    scripts.append(sh)
        scripts += [sh for sh in d.get("_shell", []) if sh not in scripts]
        for sh in scripts:
            # NAME="${NAME:-d}" gives NAME its default once; a later $NAME in the
            # same script reads that value, not an unset one (s762: CORE_DEVICE,
            # GAIA_ENGINE_DIRECT and GAIA_AUTOLOAD_MODEL showed as two defaults).
            # NAME=... from anything else makes NAME the script's own variable
            # (AUTOLOAD="${PRIME_AUTOLOAD:-0}"): a later $NAME isn't an env read.
            assigned: dict = {}
            local: set = set()
            for i, line in enumerate(sh.read_text(errors="ignore").splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                la = re.match(r"\s*(?:export\s+|local\s+|readonly\s+)?([A-Z][A-Z0-9_]+)=(.*)", line)
                if la and f"${{{la.group(1)}" not in la.group(2) and f"${la.group(1)}" not in la.group(2):
                    local.add(la.group(1))
                for m in re.finditer(r"\$\{([A-Z][A-Z0-9_]+)(?::?-([^}]*))?\}|\$([A-Z][A-Z0-9_]{2,})\b", line):
                    name = m.group(1) or m.group(3)
                    if re.match(rf"\s*(?:export\s+)?{name}=", line) and m.group(1) is None:
                        continue
                    default = m.group(2)
                    if name in local and name not in assigned:
                        continue
                    if default is not None and re.match(rf"""\s*(?:export\s+)?{name}=["']?\$\{{{name}:?-""", line):
                        assigned[name] = default
                    elif default is None and name in assigned:
                        default = assigned[name]
                    add({"name": name, "default": default, "where": rel(str(sh)), "line": i,
                         "text": line.strip()}, n, [n])
    # Candidates' mirrors, once: only what production doesn't read.
    cand_reads: dict = defaultdict(list)
    for m in CANDIDATE_MIRRORS:
        for s in scan_files(py_files([ROOT / "candidates" / m])):
            for e in s.env:
                if e.get("store") or SECRETISH.search(e["name"]) or e["name"] in reads:
                    continue
                cand_reads[e["name"]].append({"where": e["where"], "line": e.get("line", 0), "text": e.get("text", ""),
                                              "default": _plain(e["default"]), "by": m, "users": [m]})

    def compose_values(conf, suffix=""):
        out = defaultdict(dict)
        for sn, sv in ((conf or {}).get("services") or {}).items():
            for k, v in (sv.get("environment") or {}).items():
                if not SECRETISH.search(k):
                    out[k][sn] = None if v is None else str(v)
        return out
    live, candv = compose_values(prod), compose_values(cand)

    ip = ROOT / FLAGS_INTENT
    intent = json.loads(ip.read_text()) if ip.exists() else {}
    described = intent.get("flags") or {}

    toggles, config = {}, []
    for name in sorted(set(reads) | set(cand_reads)):
        rs = reads.get(name) or cand_reads[name]
        values = [r["default"] for r in rs] + list(live.get(name, {}).values()) + list(candv.get(name, {}).values())
        kind = _flag_kind(name, rs, values, name in described)
        if kind is None:
            config.append(name)
            continue
        info = described.get(name) or {}
        defaults = sorted({r["default"] if r["default"] is not None else "(unset)" for r in rs})
        users = sorted({u for r in rs for u in r["users"]})
        lv = {k: v for k, v in live.get(name, {}).items() if k in users or k.replace("-candidate", "") in users}
        lv = lv or dict(live.get(name, {}))
        cv = dict(candv.get(name, {}))
        norm_defaults = {_norm(r["default"]) for r in rs}
        differs = sorted({v for v in lv.values()
                          if _norm(v) not in norm_defaults
                          and not (norm_defaults == {None} and _norm(v) == "off")})
        cand_by_base = {k.replace("-candidate", ""): v for k, v in cv.items()}
        drift = sorted({s for s, v in lv.items() if s in cand_by_base and _norm(cand_by_base[s]) != _norm(v)}
                       | {s for s in cand_by_base if s in users and s not in lv and
                          _norm(cand_by_base[s]) not in norm_defaults})
        toggles[name] = {
            "type": kind,
            "services": users,
            "reads": [f"{r['where']}:{r['line']}" for r in sorted(rs, key=lambda r: (r["where"], r["line"]))],
            "default": defaults,
            "live": lv, "candidate": cv,
            "live_differs": differs,
            "drift": drift,
            "candidate_only": name not in reads,
            "touches": info.get("touches") or _touches(name, [r["where"] for r in rs]),
            "kind": info.get("kind") or ("safety?" if SAFETY_NAME.search(name) else None),
            "does": info.get("does"),
            "resources": info.get("resources"),
            "interacts_with": info.get("interacts_with") or [],
            "measured_cost": info.get("measured_cost"),
        }
    read_any = set(reads) | set(cand_reads)
    compose_only = sorted({k for k in live if k not in read_any and not EXTERNAL_ENV.match(k)})
    external = sorted({k for k in live if k not in read_any and EXTERNAL_ENV.match(k)})
    # A name set in compose that differs only by spelling from one read (GAIA_X vs X): likely a typo.
    return {"toggles": toggles, "config": config, "compose_only": compose_only, "external": external,
            "described_not_read": sorted(k for k in described if k not in read_any),
            "groups": intent.get("groups") or []}


KIND_ORDER = ("safety", "spine", "organ", "tuning", "experiment", "safety?", None)
KIND_TITLE = {"safety": "Safety: never switch off for an experiment",
              "spine": "Spine: the minimum she runs on",
              "organ": "Organs: capabilities layered on the spine",
              "tuning": "Tuning: changes how an organ behaves",
              "experiment": "Experiments: under trial",
              "safety?": "Undescribed, and the name suggests a safety mechanism",
              None: "Undescribed"}


def _vals(d: dict) -> str:
    vs = sorted(set(d.values()), key=str)
    if not vs:
        return "-"
    return ", ".join(f"`{(v if v is not None else '(unset)')[:30]}`" for v in vs)


def render_flags(f: dict) -> str:
    T = f["toggles"]
    L = ["# Flag ledger", "", HEADER, "",
         "Every behaviour toggle her code reads (production services, gaia-common and gaia-engine; candidates' "
         "mirrors only for what production doesn't read), with its default in code and the value compose sets. "
         "What each does, its kind, cost and interactions come from `knowledge/blueprints/flags_intent.json`, "
         "the one hand-kept part (kinds reviewed by Azrael 2026-12-23; new entries need his review). Line numbers are as of the "
         "last regeneration: the drift check ignores lines that only moved. Plain config (URLs, ports, paths, "
         "numbers) and secrets are left out; secrets' values are never written.", ""]
    und = [n for n, t in T.items() if not t["does"]]
    dif = [n for n, t in T.items() if t["live_differs"]]
    dr = [n for n, t in T.items() if t["drift"]]
    co = [n for n, t in T.items() if t["candidate_only"]]
    kinds = defaultdict(int)
    for t in T.values():
        kinds[t["kind"] or "undescribed"] += 1
    L += [f"**{len(T)} toggles** ({sum(t['type'] == 'mode' for t in T.values())} of them modes): "
          + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) + ". "
          f"Undescribed {len(und)}. Live differs from code default {len(dif)}. "
          f"Production and candidate compose differ {len(dr)}. Candidate-only {len(co)}.", "",
          "> **Safety mechanisms** (authority tiers, approval, Sovereign/Blast Shield, circuit breaker, privacy) "
          "stay on in every experiment: a staged enable never turns one off to measure another.", ""]
    if f["groups"]:
        L += ["## Known interactions: enable and measure together", ""]
        for g in f["groups"]:
            L.append(f"- **{g.get('name')}**: " + ", ".join(f"`{x}`" for x in g.get("flags", []))
                     + (f". {g['why']}" if g.get("why") else ""))
        L.append("")
    for kind in KIND_ORDER:
        names = [n for n, t in T.items() if t["kind"] == kind]
        if not names:
            continue
        L += [f"## {KIND_TITLE[kind]} ({len(names)})", "",
              "| Flag | Touches | Services | Code default | Live | Candidate | What | Read at |",
              "|---|---|---|---|---|---|---|---|"]
        for n in sorted(names, key=lambda n: (T[n]["touches"][:1] or ["~"], n)):
            t = T[n]
            live = _vals(t["live"])
            if t["live_differs"]:
                live = f"**{live}**"
            cand = _vals(t["candidate"])
            if t["drift"]:
                cand = f"**{cand}** (drift)"
            what = (t["does"] or "").replace("|", "/")
            if t["interacts_with"]:
                what += " Interacts: " + ", ".join(f"`{x}`" for x in t["interacts_with"]) + "."
            if t["measured_cost"]:
                what += f" Cost: {t['measured_cost']}."
            reads = "<br>".join(t["reads"][:3]) + (f"<br>+{len(t['reads']) - 3} more" if len(t["reads"]) > 3 else "")
            dflt = ", ".join(f"`{d[:24]}`" for d in t["default"])
            tag = (" (mode)" if t["type"] == "mode" else "") + (" (candidate only)" if t["candidate_only"] else "")
            L.append(f"| `{n}`{tag} | {', '.join(t['touches']) or '-'} | "
                     f"{', '.join(t['services'])} | {dflt} | {live} | {cand} | {what} | {reads} |")
        L.append("")
    L += [f"## Live differs from code default ({len(dif)})", "",
          "Production compose sets a value the code wouldn't choose by itself.", ""]
    L += [f"- `{n}`: code {', '.join(T[n]['default'])}, live {', '.join(T[n]['live_differs'])}" for n in sorted(dif)] \
        or ["None."]
    L += ["", f"## Production and candidate differ ({len(dr)})", ""]
    L += [f"- `{n}` ({', '.join(T[n]['drift'])}): prod {_vals(T[n]['live'])}, candidate {_vals(T[n]['candidate'])}"
          for n in sorted(dr)] or ["None."]
    multi = [n for n, t in T.items() if len(t["default"]) > 1]
    L += ["", f"## Read with different defaults in different places ({len(multi)})", ""]
    L += [f"- `{n}`: " + " / ".join(f"`{d[:30]}`" for d in T[n]["default"]) + f" ({len(T[n]['reads'])} reads)"
          for n in sorted(multi)] or ["None."]
    L += ["", f"## Read only in candidates ({len(co)})", "", "Work in flight: production doesn't read these yet.", ""]
    L += [f"- `{n}`: {', '.join(T[n]['reads'][:3])}" for n in sorted(co)] or ["None."]
    L += ["", f"## Set in compose, read nowhere ({len(f['compose_only'])})", "",
          "Production compose sets these and no code of hers reads them (Python, shell or settings classes): "
          "dead, or read somewhere this can't see.", "", ", ".join(f"`{n}`" for n in f["compose_only"]) or "None.",
          "", "Read by runtimes and third-party images instead (not checked): "
          + (", ".join(f"`{n}`" for n in f["external"]) or "none") + "."]
    if f["described_not_read"]:
        L += ["", "## Described in flags_intent.json but read nowhere", "",
              ", ".join(f"`{n}`" for n in f["described_not_read"])]
    L += ["", f"## Plain config, not toggles ({len(f['config'])})", "",
          "Read in code but not a behaviour toggle by the heuristic (URLs, ports, paths, numbers). A toggle "
          "misfiled here gets an entry in flags_intent.json, which makes it one.", "",
          ", ".join(f"`{n}`" for n in f["config"]), ""]
    return "\n".join(L)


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
            "[References that lead nowhere](REFERENCES.md) · "
            f"[Flag ledger](FLAGS.md) ({len(inv['flags']['toggles'])} toggles)", ""]
    files["README.md"] = "\n".join(idx)
    files["REFERENCES.md"] = render_references(references())
    files["FLAGS.md"] = render_flags(inv["flags"])
    return files


def unline(text: str) -> str:
    """A page without its line numbers (file.py:123): a read that only moved
    lines is the same read, so it doesn't make the pages stale."""
    return re.sub(r"(\.py):\d+", r"\1", text)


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
        stale = [n for n, t in files.items() if not (OUT / n).exists() or unline((OUT / n).read_text()) != unline(t)]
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
