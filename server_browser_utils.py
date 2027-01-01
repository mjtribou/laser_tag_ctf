"""Utility helpers for the client server browser."""

from __future__ import annotations

import asyncio
import json
import os
import socket
from typing import Any, Dict, List, Optional

from common.net import lan_discovery_broadcast


KNOWN_SERVERS_FILE = os.path.join("configs", "known_servers.json")


def load_known_servers(path: str = KNOWN_SERVERS_FILE) -> List[Dict[str, object]]:
    """Load saved server entries, filtering out malformed data."""

    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except Exception:
        return []

    servers = raw.get("servers") if isinstance(raw, dict) else raw
    if not isinstance(servers, list):
        return []

    cleaned: List[Dict[str, object]] = []
    for item in servers:
        if not isinstance(item, dict):
            continue

        host = str(item.get("host", "")).strip()
        if not host:
            continue

        entry: Dict[str, object] = {"host": host}
        entry["port"] = _safe_int(item.get("port", 0))
        entry["discovery_port"] = _safe_int(item.get("discovery_port", 0))

        label = item.get("label")
        if isinstance(label, str) and label.strip():
            entry["label"] = label.strip()

        if "added_at" in item:
            entry["added_at"] = item.get("added_at")

        cleaned.append(entry)

    return cleaned


def save_known_servers(path: str, servers: List[Dict[str, object]]) -> None:
    """Persist the known servers list to disk."""

    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"servers": servers}, handle, indent=2)
    except Exception as exc:
        print(f"[settings] failed to save known servers: {exc}")


def format_uptime(seconds: Optional[float]) -> str:
    """Render a friendly uptime string from seconds."""

    if seconds is None:
        return "?"

    try:
        total = int(seconds)
    except Exception:
        return "?"

    if total < 60:
        return f"{total}s"

    minutes, sec = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {sec}s"

    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m"


def _safe_int(value: object) -> int:
    try:
        return int(value or 0)
    except Exception:
        return 0


def ask_server(host: str, port: int, timeout: float = 3.0) -> Dict[str, Any]:
    """Return what a server says about itself, which is nothing if it does not answer."""
    try:
        with socket.create_connection((host, port), timeout=timeout) as conn:
            conn.sendall(b'{"type": "info"}\n')
            about = json.loads(conn.makefile("rb").readline() or b"{}")
    except (OSError, ValueError) as exc:
        print(f"[net] the server does not answer: {exc}")
        return {}
    return about if isinstance(about, dict) else {}


async def gather_servers(known: List[Dict[str, Any]], default_port: int, discovery_port: int, timeout: float) -> List[Dict[str, Any]]:
    """Return the servers on the local network and those the player has saved, with what each says about itself."""
    results: Dict[str, Dict[str, Any]] = {}
    saved_lookup: Dict[str, Dict[str, Any]] = {}
    for item in known:
        host = item.get("host")
        if not host:
            continue
        port = int(item.get("port", 0) or 0)
        key = f"{host}:{port if port else default_port}"
        saved_lookup[key] = item

    try:
        discovered = await lan_discovery_broadcast(discovery_port, timeout=timeout)
    except Exception:
        discovered = []

    remaining_saved = dict(saved_lookup)
    for entry in discovered:
        host = entry.get("addr")
        port = int(entry.get("tcp_port", default_port))
        key = f"{host}:{port}"
        stats = entry.get("stats", {}) or {}
        saved = remaining_saved.pop(key, None)
        name = entry.get("name") or stats.get("name") or host or "Server"
        data = {
            "key": key,
            "name": name,
            "host": host,
            "port": port,
            "discovery_port": int(entry.get("discovery_port", discovery_port)),
            "info": stats,
            "online": True,
            "manual": bool(saved),
            "source": "lan" if not saved else "saved+lan",
        }
        if saved:
            data["saved_host"] = saved.get("host")
            data["saved_port"] = int(saved.get("port", 0) or default_port)
            label = saved.get("label")
            if label:
                data["name"] = label
        results[key] = data

    # The saved ones may be on the internet, where servers only answer those who connect.
    answers = await asyncio.gather(*(
        asyncio.to_thread(ask_server, saved["host"], int(key.rpartition(":")[2]), timeout) for key, saved in remaining_saved.items()
    ))
    for (key, saved), about in zip(remaining_saved.items(), answers):
        port = int(key.rpartition(":")[2])
        online = about.get("type") == "info"
        stats = about.get("stats") if isinstance(about.get("stats"), dict) else {}
        if stats.get("id"):  # the same one may be near, and have answered under another address
            results = {k: entry for k, entry in results.items() if entry["info"].get("id") != stats["id"]}
        results[key] = {
            "key": key,
            "name": saved.get("label") or str(about.get("name") or saved["host"]),
            "host": saved["host"],
            "port": port,
            "discovery_port": int(saved.get("discovery_port", 0) or discovery_port),
            "info": stats,
            "online": online,
            "manual": True,
            "source": "manual" if online else "manual_offline",
            "saved_host": saved["host"],
            "saved_port": port,
        }

    def sort_key(item: Dict[str, Any]):
        return (
            0 if item.get("online") else 1,
            0 if item.get("manual") else 1,
            str(item.get("name", "")).lower(),
        )

    return sorted(results.values(), key=sort_key)
