"""Which addresses gaia-mcp's web tools may open.

The web tools (web_fetch, the browser) open public sites only. A URL is
refused when its host is, or resolves to, an address that isn't public:
loopback (any 127.x form, ::1), private ranges, link-local and the cloud
metadata address, the Docker networks, shared and reserved ranges. Names
without a dot (Docker service names) and names under .internal, .local and
.localhost are refused without a lookup. Every redirect hop is checked again
by the caller (``check_url`` per hop).

Hosts are resolved here and checked on every address they resolve to; a name
that doesn't resolve is refused.
"""
from __future__ import annotations

import ipaddress
import os
import socket
from typing import List, Optional
from urllib.parse import urlparse

ALLOWED_SCHEMES = ("http", "https")
MAX_REDIRECTS = 5

_LOCAL_SUFFIXES = (".internal", ".local", ".localhost", ".localdomain", ".lan", ".home.arpa")
_DEFAULT_EXTRA_NETS = "172.28.0.0/16"


def _extra_nets() -> List[ipaddress._BaseNetwork]:
    """The Docker networks (compose's gaia-network), plus any in
    EGRESS_BLOCKED_NETS (comma-separated CIDRs)."""
    nets = []
    raw = os.environ.get("EGRESS_BLOCKED_NETS", _DEFAULT_EXTRA_NETS)
    for part in (raw or "").split(","):
        part = part.strip()
        if part:
            try:
                nets.append(ipaddress.ip_network(part, strict=False))
            except ValueError:
                pass
    return nets


def _literal_ip(host: str) -> Optional[ipaddress._BaseAddress]:
    """The address a host written as an IP stands for, short and numeric
    IPv4 forms included (127.1, 2130706433, 0x7f.1)."""
    h = host.strip("[]")
    try:
        return ipaddress.ip_address(h)
    except ValueError:
        pass
    if ":" in h:
        return None
    try:
        return ipaddress.ip_address(socket.inet_aton(h))
    except (OSError, ValueError):
        return None


def address_problem(ip: ipaddress._BaseAddress) -> Optional[str]:
    """Why this address isn't a public one, or None."""
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    if ip.is_loopback:
        return "a loopback address"
    if ip.is_link_local:
        return "a link-local address"
    if ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        return "a reserved address"
    if any(ip in net for net in _extra_nets() if net.version == ip.version):
        return "an internal network address"
    if ip.is_private or not ip.is_global:
        return "a private address"
    return None


def _resolve(host: str) -> List[str]:
    """Every address ``host`` resolves to (tests replace this)."""
    infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    return sorted({info[4][0] for info in infos})


def host_problem(host: str) -> Optional[str]:
    """Why ``host`` may not be opened, or None."""
    host = (host or "").strip().lower().rstrip(".")
    if not host:
        return "the address has no host"
    ip = _literal_ip(host)
    if ip is not None:
        why = address_problem(ip)
        return f"{host} is {why}" if why else None
    if "." not in host:
        return f"{host} is an internal name"
    if host == "localhost" or host.endswith(_LOCAL_SUFFIXES):
        return f"{host} is an internal name"
    try:
        addrs = _resolve(host)
    except (OSError, UnicodeError):
        return f"{host} could not be resolved"
    if not addrs:
        return f"{host} could not be resolved"
    for a in addrs:
        try:
            why = address_problem(ipaddress.ip_address(a.split("%")[0]))
        except ValueError:
            return f"{host} resolved to an unreadable address"
        if why:
            return f"{host} resolves to {why}"
    return None


def check_url(url: str) -> str:
    """The URL's host if it may be opened; raises ValueError saying why not."""
    parsed = urlparse(url or "")
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise ValueError(f"Blocked URL scheme: {parsed.scheme or '(none)'}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Blocked URL: credentials in the address")
    host = (parsed.hostname or "").rstrip(".")
    why = host_problem(host)
    if why:
        raise ValueError(f"Blocked host: {why}")
    return host
