"""Find where manikin listens and the URL a phone should open."""

import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from manikin.config import Config

# Where `tailscale serve` forwards to.
LOOPBACK = "127.0.0.1"


@dataclass(frozen=True, kw_only=True)
class Listen:
    # More than one when `tailscale serve` needs to reach manikin locally.
    bind_hosts: tuple[str, ...]
    url: str
    # Browsers only allow camera access over HTTPS.
    https_url: str | None = None


@dataclass(frozen=True)
class TailnetError:
    message: str


def resolve_listen(config: Config) -> Listen | TailnetError:
    """Use the configured host, or this machine's tailnet IPv4 and MagicDNS name."""
    if config.host is not None and config.https_port is None:
        return Listen(bind_hosts=(config.host,), url=_url(config.host, config.port))
    status = _tailscale_status()
    if isinstance(status, TailnetError):
        return status
    return listen_from_status(
        status, host=config.host, port=config.port, https_port=config.https_port
    )


def listen_from_status(
    status: dict[str, Any],
    *,
    port: int,
    host: str | None = None,
    https_port: int | None = None,
) -> Listen | TailnetError:
    if status.get("BackendState") != "Running":
        return TailnetError(
            f"Tailscale is not connected (state: {status.get('BackendState')}). "
            "Run `tailscale up`, or set `host` in the config."
        )
    me: dict[str, Any] = status.get("Self") or {}
    ips: list[str] = me.get("TailscaleIPs") or []
    ipv4 = [ip for ip in ips if ":" not in ip]
    if not ipv4:
        return TailnetError("Tailscale reports no IPv4 address for this machine")
    tailnet: dict[str, Any] = status.get("CurrentTailnet") or {}
    # The MagicDNS name only resolves on the phone when MagicDNS is enabled.
    dns_name = str(me.get("DNSName") or "").rstrip(".")
    name = dns_name if tailnet.get("MagicDNSEnabled") else ""
    bind_host = host or ipv4[0]
    url = _url(host or name or ipv4[0], port)
    if https_port is None:
        return Listen(bind_hosts=(bind_host,), url=url)
    if not name:
        return TailnetError(
            "https_port needs MagicDNS, which gives this machine the name its "
            "HTTPS certificate is for. Enable it in the Tailscale admin console."
        )
    local = bind_host in (LOOPBACK, "localhost", "0.0.0.0", "::")
    return Listen(
        bind_hosts=(bind_host,) if local else (bind_host, LOOPBACK),
        url=url,
        https_url=f"https://{name}:{https_port}/",
    )


def _tailscale_status() -> dict[str, Any] | TailnetError:
    tailscale = shutil.which("tailscale")
    if tailscale is None:
        return TailnetError(
            "`tailscale` is not on PATH. Install Tailscale, or set `host` in the "
            "config to listen on another address."
        )
    result = subprocess.run(
        [tailscale, "status", "--json"], capture_output=True, text=True
    )
    if result.returncode != 0:
        return TailnetError(
            f"`tailscale status --json` failed: {result.stderr.strip() or 'no output'}"
        )
    status: dict[str, Any] = json.loads(result.stdout)
    return status


def _url(host: str, port: int) -> str:
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}/"
