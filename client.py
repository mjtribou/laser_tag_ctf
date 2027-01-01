# client.py
import sys, asyncio, json, time, math, argparse, threading, random, os, queue, re, socket, subprocess, tempfile
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set
from bisect import bisect, bisect_right
from collections import deque

from direct.showbase.ShowBase import ShowBase
from direct.gui.OnscreenText import OnscreenText
from direct.gui.DirectGui import (
    DirectButton,
    DirectEntry,
    DirectLabel,
    DirectFrame,
    DirectScrolledFrame,
)
from direct.gui import DirectGuiGlobals as DGG
from panda3d.core import Vec3, Point3, LVector3f, KeyboardButton, ModifierButtons, WindowProperties, ClockObject
from panda3d.core import LColor, MouseButton, LineSegs, TextNode
from panda3d.core import TextNode, TransparencyAttrib, NodePath, LVecBase4f, CullFaceAttrib
from panda3d.core import TextProperties, TextPropertiesManager


class HudFeed:
    def __init__(self, x: float, y_start: float, align, scale: float, max_items: int, ttl: float):
        self.x = x
        self.y_start = y_start
        self.align = align
        self.scale = float(scale)
        self.max_items = int(max_items)
        self.ttl = float(ttl)
        self._nodes = []  # list[(OnscreenText, created_time)]

    def _compose_markup(self, parts):
        # parts: list of (text, team_or_None)
        out = []
        for txt, team in parts:
            if team == TEAM_RED:
                out.append("\x01tr\x01" + str(txt) + "\x02")
            elif team == TEAM_BLUE:
                out.append("\x01tb\x01" + str(txt) + "\x02")
            else:
                out.append(str(txt))
        return "".join(out)

    def add_parts(self, parts):
        node = OnscreenText(
            text=self._compose_markup(parts), pos=(self.x, self.y_start),
            fg=(1,1,1,1), scale=self.scale, align=self.align, mayChange=True
        )
        self._nodes.insert(0, (node, time.time()))
        while len(self._nodes) > self.max_items:
            old, _t = self._nodes.pop()
            old.removeNode()
        self._layout()

    def _layout(self):
        y = self.y_start
        line = self.scale * 1.6
        for node, _t in self._nodes:
            node.setPos(self.x, y)
            y -= line

    def move_to(self, y_start: float):
        self.y_start = y_start
        self._layout()

    def prune(self, now_t: float):
        changed = False
        for i in range(len(self._nodes) - 1, -1, -1):
            node, t0 = self._nodes[i]
            if (now_t - t0) >= self.ttl:
                node.removeNode()
                self._nodes.pop(i)
                changed = True
        if changed and self._nodes:
            self._layout()
from panda3d.core import CompassEffect, BillboardEffect, LColor
from panda3d.core import GeomNode, GeomVertexReader, GeomVertexWriter, GeomTriangles, GeomVertexFormat
from panda3d.core import loadPrcFileData

from common.link import PackedReader
from common.net import send_json, read_json, lan_discovery_broadcast
from server_browser_utils import (KNOWN_SERVERS_FILE, format_uptime, load_known_servers, save_known_servers)
from game.constants import (
    TEAM_RED, TEAM_BLUE, TEAM_NEUTRAL, PLAYER_HEIGHT, BASE_CAPTURE_RADIUS, CAPTURE_POINT_RADIUS, POINT_NAMES, FLAG_CARRY_HEIGHT, FLAG_PICKUP_RADIUS,
)
from scoreboard import Scoreboard
from render.watching import Watching, camera_behind
from game.arena_features import ArenaFeatures
from game import gadgets
from game.floor_plan import floor_plan, starts_of
from game.hats import choose_hat
from game.player_movement import PlayerMover
from game.prediction import CROUCH, JUMP, WALK, Move, Predictor
from game.map_gen import load_from_file as load_map_from_file
from game.rewind import shown_between, teleported
from game.blasters import ABOUT, BLASTERS, USUAL, known, rules_for
from game.shooting import (
    EYE_HEIGHT, distance_to_wall, recoil_after_shot, recoil_after_time, shot_chance, shot_direction, spread_degrees, trace,
)
from engine.config import get as engine_config_get
from tools import perf_dump
from world.map_adapter import load_map_to_voxels, TacticalGraph
from world.chunks import ChunkIndex, ChunkKey
from world.chunk_manager import WorldChunkManager
from render.arena_props import ArenaProps
from render.arena_theme import apply_lighting, load_theme, make_glow, make_sky, make_trim
from render.blast import Blast
from render.block_textures import load_block_textures, look_of
from render.flag import Flags
from render.gadgets import Sensors, Smokes
from render.grenades import Grenades
from render.mini_map import MiniMap
from render.hats import HatRack
from render.blaster_model import BlasterModels
from render.crosshair import Crosshair
from render.robot_skin import RobotSkin
from render.sounds import Ear, MatchSounds, SoundBoard, music_for, set_up_openal
from render.tracers import Tracers
from render.view_model import BlasterView
from render.chunk_mesher import ChunkMesher

# ========== Cosmetics Manager ==========
class CosmeticsManager:
    """
    Renders:
      - Hats in the player's team colour; see render/hats.py for the shapes and skins.
      - Nameplates (3D billboard text) for all or team-only; distance fade; toggle via config.
      - Teammate caret marker always-on-top and visible through walls.

    Usage:
      self.cosmetics = CosmeticsManager(self)
      self.cosmetics.attach(pid, player_np, name, team)
      self.cosmetics.update()
      self.cosmetics.detach(pid)
    """
    def __init__(self, client):
        self.client = client
        # Prefer client-side overrides if provided
        try:
            self.cfg = dict(client.cfg.get("cosmetics", {}))
            settings_cos = (client.settings or {}).get("cosmetics", {}) if hasattr(client, "settings") else {}
            if settings_cos:
                # shallow merge; nested blocks handled as whole
                for k, v in settings_cos.items():
                    self.cfg[k] = v
        except Exception:
            self.cfg = client.cfg.get("cosmetics", {})
        self.by_pid = {}  # pid -> dict(root, head_anchor, headgear_np, name_np, caret_np, team)
        self.head_z = float(self.cfg.get("anchors", {}).get("head_z", 1.15))

        self.headgear = dict(self.cfg.get("headgear", {}))

        self.hats = None
        if self.headgear.get("enabled", True):
            try:
                self.hats = HatRack(client.loader, [client._get_flag_color(t) for t in (TEAM_RED, TEAM_BLUE)])
            except Exception as e:
                print(f"[cosmetics] Could not load the hats: {e}")

    # ---------- Public API ----------
    def attach(self, pid, player_np, name, team, hat_choice=None):
        """Create cosmetic nodes for a player."""
        if pid in self.by_pid:
            self.detach(pid)

        # Try to attach to a model-provided anchor named "Hat" if present
        hat_anchor = None
        try:
            hat_anchor = player_np.find("**/Hat")
            if hat_anchor.isEmpty():
                hat_anchor = None
        except Exception:
            hat_anchor = None

        if hat_anchor is not None:
            # Parent cosmetics under the model's Hat node so they inherit its transform
            root = hat_anchor.attachNewNode(f"cosmetics-{pid}")
            head_anchor = root  # use root as the anchor in this case
        else:
            # Fallback: create a simple anchor above the player's origin
            root = player_np.attachNewNode(f"cosmetics-{pid}")
            head_anchor = root.attachNewNode("head_anchor")
            head_anchor.setZ(self.head_z)

        # Headgear
        headgear_np = None
        top = 0.1
        if self.hats is not None:
            hat, skin = choose_hat(name, self.headgear, hat_choice)
            headgear_np = self.hats.attach(head_anchor, hat, skin, self.client._get_flag_color(team))
            top = max(top, headgear_np.getTightBounds(head_anchor)[1].z)

        # Nameplate
        name_np = None
        if self.cfg.get("nameplates", {}).get("enabled", True):
            show_for = self.cfg.get("nameplates", {}).get("for", "all")
            if show_for == "all" or (show_for == "team_only" and self._is_teammate(team)):
                name_np = self._make_nameplate(head_anchor, name)
                name_np.setZ(top + 0.08)

        # Teammate caret (always-on-top)
        caret_np = None
        tm_cfg = self.cfg.get("teammate_marker", {})
        if tm_cfg.get("enabled", True) and self._is_teammate(team):
            caret_np = self._make_caret(head_anchor, tm_cfg.get("style", "caret"))
            caret_np.setZ(top + 0.24)

        self.by_pid[pid] = {
            "root": root,
            "head_anchor": head_anchor,
            "headgear_np": headgear_np,
            "name_np": name_np,
            "caret_np": caret_np,
            "team": team,
            "name": name,
        }

    def detach(self, pid):
        d = self.by_pid.pop(pid, None)
        if not d: return
        for k in ("caret_np", "name_np", "headgear_np", "root"):
            np = d.get(k)
            if np is not None:
                np.removeNode()

    def update(self):
        """Call every frame to do distance-based fading/visibility."""
        if not self.by_pid:
            return
        cam = self.client.camera  # ShowBase camera
        render = self.client.render
        # Settings
        np_cfg = self.cfg.get("nameplates", {})
        np_maxd = float(np_cfg.get("max_distance", 60.0))
        np_fade = float(np_cfg.get("fade_start", 40.0))

        tm_cfg = self.cfg.get("teammate_marker", {})
        tm_maxd = float(tm_cfg.get("max_distance", 60.0))
        tm_fade = float(tm_cfg.get("fade_start", 40.0))
        tm_alpha = float(tm_cfg.get("alpha", 0.85))

        for pid, d in self.by_pid.items():
            head_anchor = d["head_anchor"]
            head_world = head_anchor.getPos(render)
            cam_pos = cam.getPos(render)
            dist = (head_world - cam_pos).length()

            # Nameplate fade
            name_np = d.get("name_np")
            if name_np is not None:
                self._apply_fade(name_np, dist, np_fade, np_maxd, 1.0)

            # Caret fade (with base alpha)
            caret_np = d.get("caret_np")
            if caret_np is not None:
                self._apply_fade(caret_np, dist, tm_fade, tm_maxd, tm_alpha)

    # ---------- Helpers ----------
    def _is_teammate(self, team):
        try:
            return team == self.client.local_team
        except Exception:
            # Fallback if local_team not set yet
            return False

    def _apply_overlay_render_state(self, np, alpha=1.0, on_top=True):
        make_glow(np)
        np.setTransparency(TransparencyAttrib.M_alpha)
        if on_top:
            np.setDepthTest(False)
            np.setDepthWrite(False)
            np.setBin("fixed", 0)
        if alpha is not None:
            np.setColorScale(1, 1, 1, alpha)

    def _apply_fade(self, np, dist, fade_start, max_dist, base_alpha):
        if dist >= max_dist:
            np.hide()
            return
        np.show()
        if dist <= fade_start:
            np.setColorScale(1, 1, 1, base_alpha)
            return
        # Linear fade to 0
        t = (dist - fade_start) / max(0.0001, (max_dist - fade_start))
        a = max(0.0, min(1.0, 1.0 - t)) * base_alpha
        np.setColorScale(1, 1, 1, a)

    # ---------- Builders ----------
    def _make_nameplate(self, parent, name):
        cfg = self.cfg.get("nameplates", {})
        scale = float(cfg.get("scale", 0.6))
        tn = TextNode(f"name-{name}")
        tn.setText(name)
        tn.setAlign(TextNode.ACenter)
        tn.setShadow(0.03, 0.03)
        tn.setShadowColor(0, 0, 0, 1)
        tn.setTextColor(1, 1, 1, 1)
        np = parent.attachNewNode(tn)
        np.setBillboardPointEye()
        np.setScale(scale)
        self._apply_overlay_render_state(np, alpha=1.0, on_top=True)  # render through walls
        return np

    def _make_caret(self, parent, style="caret"):
        # Simple caret using text; reliable and cheap
        tn = TextNode("caret")
        tn.setText("^" if style == "caret" else "ˇ")
        tn.setAlign(TextNode.ACenter)
        tn.setShadow(0.02, 0.02)
        tn.setShadowColor(0, 0, 0, 1)
        tn.setTextColor(1, 1, 1, 1)
        np = parent.attachNewNode(tn)
        np.setBillboardPointEye()
        scale = float(self.cfg.get("teammate_marker", {}).get("scale", 0.5))
        np.setScale(scale)
        self._apply_overlay_render_state(np, alpha=self.cfg.get("teammate_marker", {}).get("alpha", 0.85), on_top=True)
        return np


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def load_settings(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"[settings] failed to load {path}: {e}")
        return {}


def apply_prc_from_settings(settings: Dict[str, Any]):
    """Apply Panda3D PRC (engine) settings before ShowBase init."""
    vid = settings.get("video", {}) if settings else {}
    aud = settings.get("audio", {}) if settings else {}
    # Window size and fullscreen
    try:
        res = vid.get("resolution")
        if isinstance(res, list) and len(res) == 2:
            w, h = int(res[0]), int(res[1])
            loadPrcFileData("client-video", f"win-size {w} {h}")
    except Exception:
        pass
    try:
        if "fullscreen" in vid:
            fs = bool(vid.get("fullscreen", False))
            loadPrcFileData("client-video", f"fullscreen {'#t' if fs else '#f'}")
    except Exception:
        pass
    try:
        if "vsync" in vid:
            vs = bool(vid.get("vsync", True))
            loadPrcFileData("client-video", f"sync-video {1 if vs else 0}")
    except Exception:
        pass
    # Audio device hint (must be set pre-initialization)
    try:
        dev = aud.get("device")
        if isinstance(dev, str) and dev:
            loadPrcFileData("client-audio", f"audio-device {dev}")
    except Exception:
        pass
    set_up_openal(aud)


class AsyncRunner:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self._closed = False

    def _run(self):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            try:
                self.loop.close()
            except Exception:
                pass

    def run_coro(self, coro):
        """Schedule a coroutine onto the background loop."""
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def shutdown(self, wait: float = 1.0):
        if self._closed:
            return
        self._closed = True
        try:
            self.loop.call_soon_threadsafe(self.loop.stop)
        except Exception:
            pass
        if self.thread.is_alive():
            try:
                self.thread.join(timeout=wait)
            except Exception:
                pass



class ServerBrowserApp(ShowBase):
    """Simple UI for browsing and selecting known or discovered servers."""

    def __init__(self, cfg, settings, default_port: int, known_path: str, name: str = "", codes: Optional[Dict[str, str]] = None):
        ShowBase.__init__(self)
        self.name, self.codes = name, dict(codes or {})  # join codes by "host:port"
        self.set_background_color(0.05, 0.05, 0.07, 1)
        self.disableMouse()

        self.cfg = cfg
        self.settings = settings or {}
        self.default_port = int(default_port)
        self.discovery_port = int(cfg.get("server", {}).get("lan_discovery_port", 50000))
        self.known_path = known_path
        self.known_servers = load_known_servers(known_path)

        self.servers: List[Dict[str, Any]] = []
        self.selected_index: Optional[int] = None
        self.selected_key: Optional[str] = None
        self.selected_server: Optional[Dict[str, Any]] = None
        self.cancelled = True

        self._dialog: Optional[DirectFrame] = None
        self._dialog_name: Optional[DirectEntry] = None
        self._dialog_host: Optional[DirectEntry] = None
        self._refresh_inflight = False
        self._shutting_down = False

        self.net_runner = AsyncRunner()
        self._result_queue: "queue.Queue" = queue.Queue()
        browser_settings = self.settings.get("server_browser", {}) if isinstance(self.settings, dict) else {}
        self._auto_refresh_interval = float(browser_settings.get("auto_refresh_seconds", 6.0))

        self.sound_board = SoundBoard(self.settings.get("audio", {}))
        self.sound_board.play_music("menu")
        self.taskMgr.add(self._play_music, "server_browser_music")

        self._build_ui()
        self.accept("escape", self._on_cancel)
        self._poll_task = self.taskMgr.add(self._poll_updates, "server_browser_poll")
        self._auto_refresh_task = None
        if self._auto_refresh_interval > 0:
            self._auto_refresh_task = self.taskMgr.doMethodLater(
                self._auto_refresh_interval, self._auto_refresh, "server_browser_auto_refresh"
            )
        self.refresh(initial=True)

    def _play_music(self, task):
        self.sound_board.update(ClockObject.getGlobalClock().getDt())
        return task.cont

    # ------------------------------------------------------------------ ShowBase overrides
    def finalizeExit(self):
        """Override default ShowBase behavior to avoid sys.exit()."""
        try:
            self.taskMgr.stop()
        except Exception:
            pass

    # ------------------------------------------------------------------ UI helpers
    def _build_ui(self):
        self.title = OnscreenText(
            text="Select a server", pos=(0, 0.87), fg=(1, 1, 1, 1), align=TextNode.ACenter, scale=0.09
        )
        self.status_text = OnscreenText(
            text="", pos=(-1.25, -0.92), fg=(0.8, 0.8, 0.8, 1), align=TextNode.ALeft, scale=0.045, mayChange=True
        )

        self.list_frame = DirectScrolledFrame(
            frameSize=(-1.3, 1.3, -0.65, 0.6),
            canvasSize=(-1.2, 1.2, -0.1, 0.1),
            frameColor=(0.02, 0.02, 0.05, 0.85),
            pos=(0, 0, 0.06),
            scrollBarWidth=0.06,
        )
        self.row_widgets: List[DirectButton] = []
        self._fields: Dict[str, DirectEntry] = {}
        for label, x, wide, value in (("Your name", -1.25, 14, self.name), ("Join code, if it asks for one", 0.05, 12, "")):
            OnscreenText(text=label, pos=(x, 0.77), fg=(0.7, 0.7, 0.75, 1), align=TextNode.ALeft, scale=0.04)
            self._fields[label.split()[0]] = DirectEntry(
                pos=(x, 0, 0.69), scale=0.055, width=wide, numLines=1, initialText=value,
                frameColor=(0.15, 0.15, 0.2, 1), text_fg=(1, 1, 1, 1),
            )

        btn_y = -0.8
        self.join_btn = DirectButton(
            text="Join", pos=(-0.9, 0, btn_y), scale=0.07, command=self._on_join, relief=DGG.FLAT,
            frameColor=(0.25, 0.45, 0.25, 1), text_fg=(1, 1, 1, 1)
        )
        self.refresh_btn = DirectButton(
            text="Refresh", pos=(-0.3, 0, btn_y), scale=0.07, command=self.refresh, relief=DGG.FLAT,
            frameColor=(0.25, 0.25, 0.45, 1), text_fg=(1, 1, 1, 1)
        )
        self.add_btn = DirectButton(
            text="Add", pos=(0.3, 0, btn_y), scale=0.07, command=self._open_add_dialog, relief=DGG.FLAT,
            frameColor=(0.35, 0.35, 0.2, 1), text_fg=(1, 1, 1, 1)
        )
        self.delete_btn = DirectButton(
            text="Delete", pos=(0.9, 0, btn_y), scale=0.07, command=self._delete_selected, relief=DGG.FLAT,
            frameColor=(0.45, 0.25, 0.25, 1), text_fg=(1, 1, 1, 1)
        )
        self.cancel_btn = DirectButton(
            text="Cancel", pos=(0, 0, -0.92), scale=0.06, command=self._on_cancel, relief=DGG.FLAT,
            frameColor=(0.2, 0.2, 0.2, 1), text_fg=(1, 1, 1, 1)
        )
        self._update_buttons()

    def _set_status(self, text: str):
        if self.status_text:
            self.status_text.setText(text)

    def _update_buttons(self):
        if self.selected_index is None or self.selected_index >= len(self.servers):
            self.join_btn["state"] = DGG.DISABLED
            self.delete_btn["state"] = DGG.DISABLED
        else:
            self.join_btn["state"] = DGG.NORMAL
            entry = self.servers[self.selected_index]
            self.delete_btn["state"] = DGG.NORMAL if entry.get("manual") else DGG.DISABLED

    # ------------------------------------------------------------------ Data refresh
    def refresh(self, initial: bool = False):
        if self._shutting_down:
            return
        if self._refresh_inflight:
            return
        self._refresh_inflight = True
        timeout = float(self.settings.get("server_browser", {}).get("discovery_timeout", 1.0)) if isinstance(self.settings, dict) else 1.0

        async def _collect():
            return await self._collect_servers(timeout)

        future = self.net_runner.run_coro(_collect())

        def _done(fut):
            try:
                data = fut.result()
                self._result_queue.put({"servers": data, "timestamp": time.time()})
            except Exception as e:
                self._result_queue.put({"error": str(e)})
            finally:
                self._refresh_inflight = False

        future.add_done_callback(_done)
        if initial:
            self._set_status("Discovering servers...")

    async def _collect_servers(self, timeout: float) -> List[Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        saved_lookup: Dict[str, Dict[str, Any]] = {}
        for item in self.known_servers:
            host = item.get("host")
            if not host:
                continue
            port = int(item.get("port", 0) or 0)
            key = f"{host}:{port if port else self.default_port}"
            saved_lookup[key] = item

        try:
            discovered = await lan_discovery_broadcast(self.discovery_port, timeout=timeout)
        except Exception:
            discovered = []

        remaining_saved = dict(saved_lookup)
        for entry in discovered:
            host = entry.get("addr")
            port = int(entry.get("tcp_port", self.default_port))
            key = f"{host}:{port}"
            stats = entry.get("stats", {}) or {}
            saved = remaining_saved.pop(key, None)
            name = entry.get("name") or stats.get("name") or host or "Server"
            data = {
                "key": key,
                "name": name,
                "host": host,
                "port": port,
                "discovery_port": int(entry.get("discovery_port", self.discovery_port)),
                "info": stats,
                "online": True,
                "manual": bool(saved),
                "source": "lan" if not saved else "saved+lan",
            }
            if saved:
                data["saved_host"] = saved.get("host")
                data["saved_port"] = int(saved.get("port", 0) or self.default_port)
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
                "discovery_port": int(saved.get("discovery_port", 0) or self.discovery_port),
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

    # ------------------------------------------------------------------ Task helpers
    def _poll_updates(self, task):
        try:
            while True:
                payload = self._result_queue.get_nowait()
                self._handle_payload(payload)
        except queue.Empty:
            pass
        return task.cont

    def _handle_payload(self, payload: Dict[str, Any]):
        if "servers" in payload:
            prev_key = self.selected_key
            self.servers = payload["servers"]
            self._rebuild_list()
            if prev_key:
                for idx, entry in enumerate(self.servers):
                    if entry.get("key") == prev_key:
                        self.selected_index = idx
                        self.selected_key = prev_key
                        self.selected_server = entry
                        break
                else:
                    self.selected_index = None
                    self.selected_key = None
                    self.selected_server = None
            if "timestamp" in payload:
                ts = time.strftime("%H:%M:%S", time.localtime(payload["timestamp"]))
                self._set_status(f"Updated {len(self.servers)} servers at {ts}")
            self._update_buttons()
        elif "error" in payload:
            self._set_status(f"Refresh failed: {payload['error']}")

    def _rebuild_list(self):
        for btn in self.row_widgets:
            try:
                btn.destroy()
            except Exception:
                pass
        self.row_widgets = []
        canvas = self.list_frame.getCanvas()
        row_h = 0.22
        total_h = max(len(self.servers) * row_h + 0.1, 0.4)
        self.list_frame["canvasSize"] = (-1.2, 1.2, -total_h, 0.2)
        for idx, entry in enumerate(self.servers):
            text = self._format_entry(entry)
            btn = DirectButton(
                parent=canvas,
                text=text,
                pos=(-1.15, 0, 0.08 - idx * row_h),
                scale=0.05,
                text_align=TextNode.ALeft,
                textMayChange=True,
                command=self._select_row,
                extraArgs=[idx],
                frameColor=self._row_frame_color(entry.get("key") == self.selected_key),
                relief=DGG.FLAT,
                text_fg=(0.88, 0.88, 0.88, 1) if entry.get("online") else (0.6, 0.6, 0.6, 1),
            )
            self.row_widgets.append(btn)

    def _row_frame_color(self, selected: bool):
        return (0.35, 0.35, 0.5, 1) if selected else (0.15, 0.15, 0.2, 1)

    def _select_row(self, idx: int):
        if idx < 0 or idx >= len(self.servers):
            return
        self.selected_index = idx
        entry = self.servers[idx]
        self.selected_key = entry.get("key")
        self.selected_server = entry
        self._fields["Join"].enterText(self.codes.get(str(self.selected_key), ""))
        self._update_buttons()
        for i, btn in enumerate(self.row_widgets):
            btn["frameColor"] = self._row_frame_color(i == idx)

    def _auto_refresh(self, task):
        if self._shutting_down:
            return task.done
        self.refresh()
        return task.again

    # ------------------------------------------------------------------ Actions
    def _on_join(self):
        if self.selected_index is None or self.selected_index >= len(self.servers):
            self._set_status("Select a server to join.")
            return
        self.selected_server = self.servers[self.selected_index]
        self.name = self._fields["Your"].get().strip()[:24]
        code = self._fields["Join"].get().strip()
        self.codes.pop(str(self.selected_key), None)
        if code:
            self.codes[str(self.selected_key)] = code
        self.cancelled = False
        self._shutting_down = True
        self.userExit()

    def _on_cancel(self):
        self.cancelled = True
        self.selected_server = None
        self._shutting_down = True
        self.userExit()

    def _open_add_dialog(self):
        if self._dialog is not None:
            return
        self._dialog = DirectFrame(frameSize=(-0.7, 0.7, -0.35, 0.35), frameColor=(0.05, 0.05, 0.08, 0.95))
        DirectLabel(parent=self._dialog, text="Add Server", pos=(0, 0, 0.26), scale=0.07)
        DirectLabel(parent=self._dialog, text="Name (optional)", pos=(-0.6, 0, 0.12), scale=0.05, text_align=TextNode.ALeft)
        self._dialog_name = DirectEntry(parent=self._dialog, pos=(-0.6, 0, 0.04), scale=0.05, width=18, numLines=1, focus=1)
        DirectLabel(parent=self._dialog, text="Address (host or host:port)", pos=(-0.6, 0, -0.08), scale=0.05, text_align=TextNode.ALeft)
        self._dialog_host = DirectEntry(parent=self._dialog, pos=(-0.6, 0, -0.16), scale=0.05, width=18, numLines=1)
        DirectButton(parent=self._dialog, text="Add", pos=(-0.2, 0, -0.28), scale=0.05, command=self._confirm_add, relief=DGG.FLAT,
                     frameColor=(0.25, 0.45, 0.25, 1), text_fg=(1, 1, 1, 1))
        DirectButton(parent=self._dialog, text="Cancel", pos=(0.2, 0, -0.28), scale=0.05, command=self._close_dialog, relief=DGG.FLAT,
                     frameColor=(0.4, 0.25, 0.25, 1), text_fg=(1, 1, 1, 1))

    def _close_dialog(self):
        if self._dialog is not None:
            try:
                self._dialog.destroy()
            except Exception:
                pass
        self._dialog = None
        self._dialog_name = None
        self._dialog_host = None

    def _confirm_add(self):
        if self._dialog_host is None:
            return
        address = self._dialog_host.get().strip()
        label = self._dialog_name.get().strip() if self._dialog_name else ""
        if not address:
            self._set_status("Enter a server address.")
            return
        host = address
        port = self.default_port
        if ":" in address:
            host_part, port_part = address.rsplit(":", 1)
            if host_part:
                host = host_part.strip()
            try:
                port = int(port_part.strip())
            except Exception:
                port = self.default_port
        entry = {
            "host": host,
            "port": port,
            "discovery_port": self.discovery_port,
            "added_at": time.time(),
        }
        if label:
            entry["label"] = label
        replaced = False
        for existing in self.known_servers:
            if existing.get("host") == host and int(existing.get("port", 0) or self.default_port) == port:
                existing.update(entry)
                replaced = True
                break
        if not replaced:
            self.known_servers.append(entry)
        save_known_servers(self.known_path, self.known_servers)
        self._set_status("Saved server entry.")
        self._close_dialog()
        self.refresh()

    def _delete_selected(self):
        if self.selected_index is None or self.selected_index >= len(self.servers):
            self._set_status("Select a server to delete.")
            return
        entry = self.servers[self.selected_index]
        if not entry.get("manual"):
            self._set_status("Only saved servers can be deleted.")
            return
        host = entry.get("saved_host") or entry.get("host")
        port = int(entry.get("saved_port") or entry.get("port") or self.default_port)
        before = len(self.known_servers)
        self.known_servers = [
            s for s in self.known_servers
            if not (s.get("host") == host and int(s.get("port", 0) or self.default_port) == port)
        ]
        if len(self.known_servers) == before:
            self._set_status("Server not found in saved list.")
            return
        save_known_servers(self.known_path, self.known_servers)
        self._set_status("Removed saved server.")
        self.selected_index = None
        self.selected_key = None
        self.selected_server = None
        self.refresh()

    def _format_entry(self, entry: Dict[str, Any]) -> str:
        status = "ONLINE" if entry.get("online") else "OFFLINE"
        stats = entry.get("info", {}) or {}
        players = stats.get("players", {}) if isinstance(stats, dict) else {}
        total = players.get("total")
        max_p = players.get("max")
        humans = players.get("humans")
        bots = players.get("bots")
        parts = []
        if total is not None and max_p:
            parts.append(f"Players: {total}/{max_p}")
        elif total is not None:
            parts.append(f"Players: {total}")
        if humans is not None:
            parts.append(f"{humans} human")
        if bots:
            parts.append(f"{bots} bot")
        players_line = ", ".join(parts) if parts else "Players: ?"
        match = stats.get("match", {}) if isinstance(stats, dict) else {}
        caps = match.get("captures", {}) if isinstance(match, dict) else {}
        cap_line = f"Caps R:{caps.get('red', 0)} B:{caps.get('blue', 0)}"
        if caps.get("to_win"):
            cap_line += f" / {caps.get('to_win')}"
        uptime = stats.get("uptime")
        uptime_line = f"Uptime {format_uptime(uptime)}" if uptime is not None else "Uptime ?"
        source_key = entry.get("source", "LAN")
        if source_key == "manual_offline":
            source = "Saved"
        elif source_key == "manual":
            source = "Saved"
        elif source_key == "saved+lan":
            source = "Saved+LAN"
        else:
            source = "LAN"
        return (
            f"{entry.get('name', 'Server')} [{status}]\n"
            f"{entry.get('host', '?')}:{entry.get('port', '?')}  |  {players_line}\n"
            f"{cap_line}  |  {uptime_line}  |  {source}"
        )

    def _format_uptime(self, seconds: Optional[float]) -> str:
        return format_uptime(seconds)

    def cleanup(self):
        self._shutting_down = True
        self.taskMgr.remove("server_browser_music")
        self.sound_board.close()
        try:
            if getattr(self, '_auto_refresh_task', None) is not None:
                self.taskMgr.remove(self._auto_refresh_task)
                self._auto_refresh_task = None
            self.taskMgr.remove('server_browser_auto_refresh')
        except Exception:
            pass
        try:
            if getattr(self, '_poll_task', None) is not None:
                self.taskMgr.remove(self._poll_task)
                self._poll_task = None
            self.taskMgr.remove('server_browser_poll')
        except Exception:
            pass
        try:
            self.net_runner.shutdown()
        except Exception:
            pass
        try:
            self._close_dialog()
        except Exception:
            pass

class Refused(ConnectionError):
    """The server does not want us. The message says why."""


class NetworkClient:
    def __init__(self, cfg, name="Player", team_pref: str = "auto", spectator: bool = False, hat: Any = None, code: str = ""):
        self.cfg = cfg
        self.code = code  # that the server may ask for
        self.name = name
        self.team_pref = team_pref
        self.hat = hat  # shown to everyone else
        self.reader = None
        self.writer = None
        self.pid = None
        self.team = None
        self.state = None
        self.last_input = {}
        self.gameplay: Optional[Dict[str, Any]] = None  # the server's own settings, from its welcome
        self.friendly_fire = False
        self.spectator = bool(spectator)
        self.state_arrived, self.state_gap = time.monotonic(), 0.0  # by our own clock, and how long after the one before
        self.pulled: List[List[float]] = []  # to tell the server about, for its log

    async def connect(self, host: str, port: int):
        self.reader, self.writer = await asyncio.open_connection(host, port)
        await send_json(
            self.writer,
            {
                "type": "hello",
                "name": self.name,
                "team_preference": self.team_pref,
                "hat": self.hat,
                "spectator": self.spectator,
                "packed": True,
                **({"code": self.code} if self.code else {}),
            },
        )
        self.reader = PackedReader(self.reader)
        welcome = await read_json(self.reader)
        if welcome.get("type") == "refused":
            wrong = "The server does not accept this join code" if self.code else "The server asks for a join code. Fill it in when you choose the server, or give it with --code"
            raise Refused({"full": "The server is full", "code": wrong}.get(welcome.get("why"), "The server refused"))
        self.pid = welcome.get("pid")
        self.team = welcome.get("team")
        self.gameplay = welcome.get("gameplay")
        self.friendly_fire = bool(welcome.get("friendly_fire", False))
        print(f"[net] connected. pid={self.pid} team={self.team}")

    async def recv_state_loop(self, on_state):
        if self.reader is None:
            raise RuntimeError("recv_state_loop called before connect() completed")
        while True:
            msg = await read_json(self.reader)
            if not msg:
                break
            if msg.get("type") == "state":
                arrived = time.monotonic()
                self.state, self.state_gap, self.state_arrived = msg, arrived - self.state_arrived, arrived
                on_state(msg)
                if self.spectator:
                    await send_json(self.writer, {"type": "seen", "seen": msg["time"]})

    async def send_input(self, data: Dict[str, Any]):
        if self.spectator or self.pid is None:
            return
        self.last_input = data
        about = {"seen": self.state["time"]} if self.state else {}
        if self.pulled:
            about["pulled"], self.pulled = self.pulled, []
        await send_json(self.writer, {"type": "input", "time": time.time(), **about, "data": data})

    async def ask_for_bot_debug(self, on: bool):
        if self.writer is not None:
            await send_json(self.writer, {"type": "bot_debug", "on": on})


CHOOSE = {str(i): blaster for i, blaster in enumerate(BLASTERS, 1)}  # the keys for them
CHOOSE_GADGET = {str(i): gadget for i, gadget in enumerate(gadgets.GADGETS, len(BLASTERS) + 1)}


class ClientRole:
    def __init__(self, app: "GameApp") -> None:
        self.app = app

    def setup(self) -> None:
        pass

    def on_connected(self, welcome: Dict[str, Any]) -> None:
        pass

    def update_post_render(self, dt: float, latest_snapshot: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return None


class PlayerRole(ClientRole):
    def setup(self) -> None:
        self.last_shot, self._recoil = -1, 0.0  # both kept in step with the server, for spread
        self.app.crosshair.show()
        self.app.ammo_text.show()
        self.app.grenade_text.show()

    def on_connected(self, welcome: Dict[str, Any]) -> None:
        self.app.local_team = self.app.client.team

    def wanted_movement(self) -> Tuple[float, float, bool, bool, bool]:
        """Return strafe, forward, jump, crouch and walk from the keys being held."""
        app = self.app
        mx = 0.0
        mz = 0.0
        if "w" in app.keys:
            mz += 1
        if "s" in app.keys:
            mz -= 1
        if "a" in app.keys:
            mx -= 1
        if "d" in app.keys:
            mx += 1
        crouch = bool(getattr(app, "_crouch_toggle_state", False)) if app._toggle_crouch else "control" in app.keys
        return mx, mz, "space" in app.keys, False, crouch or "shift" in app.keys  # crouching is walking for now

    def update_post_render(self, dt: float, latest_snapshot: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        app = self.app
        mx, mz, jump, crouch, walk = self.wanted_movement()

        # No shots while out, or before the start, or they would be drawn but never happen.
        waiting = ((latest_snapshot or {}).get("rounds") or {}).get("phase") == "ready"
        out = waiting or (app.predictor is not None and not app.predictor.active)
        fire_pressed = app.mouseWatcherNode.is_button_down(MouseButton.one()) and not out
        rules = app.blaster_rules()
        self._recoil = recoil_after_time(rules, self._recoil, dt)
        speed, on_ground = app.own_motion()
        spread = spread_degrees(rules, speed, on_ground, self._recoil)
        reloading_now = app.render_time < app.reload_end

        actively_shooting = fire_pressed and not reloading_now and app.shots_left > 0
        if not actively_shooting and app.recoil_decay_hz > 0.0:
            factor = math.exp(-app.recoil_decay_hz * dt)
            app.aim_pitch_offset *= factor
            app.aim_yaw_offset *= factor

        # Move crosshair to visualize aim offsets
        try:
            lens = app.camLens
            fov = lens.getFov()
            hfov = math.radians(float(fov[0]))
            vfov = math.radians(float(fov[1]))
            x_norm = math.tan(math.radians(app.aim_yaw_offset)) / max(1e-6, math.tan(0.5 * hfov))
            y_norm = math.tan(math.radians(app.aim_pitch_offset)) / max(1e-6, math.tan(0.5 * vfov))
            aspect = app.getAspectRatio()
            x = max(-aspect, min(aspect, x_norm * aspect))
            y = max(-1.0, min(1.0, y_norm))
            app.crosshair.setPos(x, y)
            app.crosshair.spread(spread, float(fov[1]), dt)
        except Exception:
            app.crosshair.setPos(0.01 * app.aim_yaw_offset, 0.01 * app.aim_pitch_offset)

        data = {
            "mx": mx,
            "mz": mz,
            "jump": jump,
            "crouch": crouch,
            "walk": walk,
            "fire": False,
            "interact": "e" in app.keys,
            "yaw": app.yaw,
            "pitch": app.pitch,
            "blaster": app.wanted_blaster,
            "gadget": app.wanted_gadget,
        }
        if app.predictor is not None:
            data["moves"] = app.new_moves

        min_dt = 1.0 / max(1e-6, float(rules.get("rapid_fire_rate_hz", 10.0)))
        if fire_pressed and app.render_time >= app.reload_end and app.shots_left > 0 and (app.render_time - app.last_local_fire) >= min_dt:
            app._apply_recoil()
            data["fire"] = True
            data["fire_t"] = app.render_time
            data["yaw"] = app.yaw + app.aim_yaw_offset
            data["pitch"] = app.pitch + app.aim_pitch_offset
            self.last_shot += 1
            data["shot"] = self.last_shot
            app.show_own_shot(self.last_shot, data["yaw"], data["pitch"], spread)
            self._recoil = recoil_after_shot(rules, self._recoil)
            app.shots_left -= 1
            app.last_local_fire = app.render_time
            if app.shots_left == 0:
                app.reload_end = app.render_time + float(rules.get("reload_seconds", 1.5))
                app.own_noise("reload")
        else:
            data["fire"] = False
        app.ammo_text.setText(str(app.shots_left))

        if app.mouseWatcherNode.is_button_down(MouseButton.three()):
            if app._grenade_hold_start is None:
                app._grenade_hold_start = app.render_time
        elif app._grenade_hold_start is not None:
            hold = max(0.0, app.render_time - app._grenade_hold_start)
            data["grenade"] = hold
            if latest_snapshot and any(p["pid"] == app.client.pid and p.get("alive") and p.get("grenades", 1) for p in latest_snapshot["players"]):
                app.own_noise("throw")
            app._grenade_hold_start = None

        app.prev_fire_pressed = fire_pressed
        app.was_reloading = reloading_now

        return data


class SpectatorRole(ClientRole):
    def setup(self) -> None:
        self.app.crosshair.hide()
        self.app.ammo_text.hide()
        self.app.grenade_text.hide()

    def on_connected(self, welcome: Dict[str, Any]) -> None:
        self.app.local_team = None

    def update_post_render(self, dt: float, latest_snapshot: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        self.app._update_spectator_controls(dt)
        return None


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


def arena_from_server(host: str, port: int, timeout: float = 3.0) -> Tuple[Optional[str], Optional[str]]:
    """Ask a server which arena it is playing, and in what light. Gives None for what it does not say or we do not have."""
    about = ask_server(host, port, timeout)
    name, theme = about.get("map"), about.get("theme")
    # The names come from another computer, so only accept the plain name of a map we have.
    theme = theme if isinstance(theme, str) and re.fullmatch(r"[\w-]+", theme) else None
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        return None, theme
    path = Path("configs/maps") / f"{name}.json"
    if not path.is_file():
        print(f"[map] the server is playing '{name}', which is not in configs/maps")
        return None, theme
    return path.as_posix(), theme


def _angle_lerp_deg(a: float, b: float, t: float) -> float:
    """
    Shortest-path spherical (mod 360) interpolation for degrees.
    """
    # Map delta into [-180, 180]
    d = (b - a + 180.0) % 360.0 - 180.0
    return a + d * t


class GameApp(ShowBase):
    def __init__(
        self,
        cfg,
        host: str,
        port: int,
        name: str,
        interp_delay: float,
        interp_predict: float = 0.0,
        settings: Dict[str, Any] = None,
        team_pref: str = "auto",
        manual_host: bool = False,
        spectator: bool = False,
    ):
        ShowBase.__init__(self)
        self.set_background_color(0.05, 0.05, 0.07, 1)
        self.disableMouse()

        self.settings = settings or {}
        self.spectator = bool(spectator)

        cam_cfg = cfg.get("camera", {})
        near = float(cam_cfg.get("near", 0.03))
        far  = float(self.settings.get("video", {}).get("render_distance", cam_cfg.get("far", 300.0)))
        base.camLens.setNear(near)
        base.camLens.setFar(far)
        # Optional FOV override
        try:
            fov = self.settings.get("controls", {}).get("fov")
            if fov is not None:
                base.camLens.setFov(float(fov))
        except Exception:
            pass

        self.cfg = cfg
        self.client = NetworkClient(
            cfg, name=name, team_pref=team_pref, spectator=self.spectator, hat=self.settings.get("profile", {}).get("headgear"),
            code=str(self.settings.get("network", {}).get("join_code") or ""),
        )
        self.host, self.port = host, port
        self.manual_host = bool(manual_host)
        self.yaw, self.pitch = 0.0, 0.0
        # Controls overrides (mouse_sensitivity, invert_y, toggle_crouch)
        self._controls = dict(cfg.get("controls", {}))
        try:
            self._controls.update(self.settings.get("controls", {}))
        except Exception:
            pass
        self._invert_y = bool(self._controls.get("invert_y", False))
        self._toggle_crouch = bool(self._controls.get("toggle_crouch", False))

        # --- Interpolation state ---
        # We keep server snapshots sorted by their embedded server time.
        self.snapshots: List[Dict[str, Any]] = []
        self.snap_times: List[float] = []
        self.latest_server_time: float = 0.0
        self.interp_delay: float = max(0.0, float(interp_delay))
        self.interp_predict: float = max(0.0, float(interp_predict))
        print(f"[init] Interp delay = {int(self.interp_delay * 1000)} ms, predict = {int(self.interp_predict*1000)} ms")
        self.render_time: float = 0.0

        # --- Your own movement, shown at once rather than after a round trip ---
        self.predictor: Optional[Predictor] = None
        self.new_moves: List[Move] = []
        self._solid_cells: Set[Tuple[int, int, int]] = set()
        self.watching = Watching()
        self._faced_round: Optional[int] = None  # the last round that you were turned towards the enemy for
        self._cube = 1.0
        self._own_states: deque = deque(maxlen=1)  # the server's latest word on where you are
        self._own_ammo: Optional[Tuple[int, int]] = None  # last shot the server handled, and shots left then
        self._own_shown: Optional[Tuple[float, float, float]] = None
        self._own_gap = (0.0, 0.0, 0.0)

        # world (visual & simple bullet for occlusion later)
        # (Bullet not yet used here; scaffold kept for future)
        # self.world = BulletWorld(); self.world.setGravity(Vec3(0,0,-9.81))

        # arena must come from a map file
        map_cfg = dict(cfg.get("map", {}))
        map_file = map_cfg.get("file")
        if not isinstance(map_file, str) or not map_file:
            raise ValueError("Configuration must provide 'map.file' with a valid JSON map path")

        try:
            self.mapdata = load_map_from_file(map_file)
        except Exception as e:
            raise RuntimeError(f"Failed to load map file '{map_file}': {e}") from e

        size_x, size_y = self.mapdata.bounds
        cfg["gameplay"]["arena_size_m"] = [size_x, size_y]
        print(f"[map] Loaded '{map_file}' ({size_x:.1f}×{size_y:.1f} m)")
        if self.spectator:
            self.spec_pos = Vec3(0.0, -max(12.0, 0.4 * size_y), 8.0)
        else:
            self.spec_pos = None

        # --- Obstacles: glTF cube + simplepbr with per-instance UV remap ---
        # Enable simplepbr for proper glTF PBR if available
        self._pbr = None
        try:
            import simplepbr
            self._pbr = simplepbr.init(use_normal_maps=True, max_lights=8, enable_fog=True)
            try:
                self._pbr.exposure = float((self.settings or {}).get("video", {}).get("pbr_exposure", -0.5))
            except Exception:
                pass
            print("[obstacles] simplepbr pipeline active")
        except Exception as e:
            print(f"[obstacles] simplepbr not active: {e}")

        self.world_chunks_np = None
        self.chunk_manager: Optional[WorldChunkManager] = None
        self._chunk_debug_nodes: Dict[ChunkKey, NodePath] = {}
        self._collider_debug_root: Optional[NodePath] = None
        self._collider_debug_modes: Tuple[str, ...] = ("off", "wire", "solid")
        self._collider_debug_index: int = 0
        self._collider_debug_toggle_key: Optional[str] = None
        self._nav_graph_data: Optional[TacticalGraph] = None
        self._nav_debug_root: Optional[NodePath] = None
        self._nav_debug_enabled = False
        self.theme = load_theme(str(cfg.get("theme", "night")))
        shadows = bool(self.settings.get("video", {}).get("shadows", True))
        apply_lighting(self.render, self.theme, self.mapdata.bounds, shadows=shadows)
        self.sky = make_sky(self.camera, self.render, self.theme, radius=0.5 * far)
        self._build_chunked_world(map_file)


        # Light columns that show each base from across the map
        points = self.mapdata.capture_points
        for base_pos, side in ((self.mapdata.red_base, "red"), (self.mapdata.blue_base, "blue"), *((p, "point") for p in points)):
            beacon = self.loader.loadModel("models/box")
            beacon.setScale(2, 2, 6)
            beacon.setPos(base_pos[0] - 1, base_pos[1] - 1, base_pos[2] + 3)
            beacon.setColor(*self.theme["trim"][side], 0.25)
            beacon.setTextureOff(1)
            beacon.setTransparency(TransparencyAttrib.M_alpha)
            beacon.setDepthWrite(False)
            beacon.reparentTo(self.render)
            make_glow(beacon)

        for letter, point in zip(POINT_NAMES, points):
            sign = TextNode(f"point-{letter}")
            sign.setText(letter)
            sign.setAlign(TextNode.ACenter)
            sign_np = self.render.attachNewNode(sign)
            sign_np.setPos(point[0], point[1], point[2] + 7.0)
            sign_np.setScale(3.0)
            sign_np.setColor(*self.theme["trim"]["point"], 1.0)
            sign_np.setBillboardPointEye()
            make_glow(sign_np)

        self.arena_props = ArenaProps(self.render, self.mapdata)

        self.tracers = Tracers(
            self.render, self.camera, {t: self._get_flag_color(t) for t in (TEAM_RED, TEAM_BLUE)}, cfg.get("laser_visual", {})
        )
        self.sound_board = SoundBoard(self.settings.get("audio", {}))
        self.sound_board.prepare()
        self.match_sounds: Optional[MatchSounds] = None  # once it is known who you are
        self._beams_waiting: deque = deque()  # shots received but not shown yet, oldest first
        self._newest_beam = 0.0

        # --- Player/Bot visuals ---
        # Try to load the robot GLB once (requires panda3d-gltf)
        self.robot_template = None
        self._robot_bounds = None  # (min_v, max_v) in template local space
        try:
            self.robot_template = self.loader.loadModel("models/robot_textured.glb")
            self.robot_skin = RobotSkin()
            for team in (TEAM_RED, TEAM_BLUE):  # build now, not when a robot first appears
                self.robot_skin.state_for(self._get_flag_color(team))
            b = self.robot_template.getTightBounds()
            if b is not None:
                self._robot_bounds = (b[0], b[1])
        except Exception as e:
            print(f"[init] Could not load the robot model: {e}. Falling back to box.")
            self.robot_template = None

        self.blaster_models: Optional[BlasterModels] = None
        try:
            self.blaster_models = BlasterModels(self.loader)
            for team in (TEAM_RED, TEAM_BLUE):
                self.blaster_models.skin.state_for(self._get_flag_color(team))
        except Exception as e:
            print(f"[init] Could not load the blasters: {e}. They all look the same.")

        # player representations
        self.player_nodes = {}  # pid -> NodePath
        self.robot_parts = {}   # pid -> dict(root, model, base, body, head, shoulder_r, blaster)
        self.blaster_view: Optional[BlasterView] = None  # your own arm, in first person
        if not self.spectator:
            try:
                self.blaster_view = BlasterView(self.camera, self.robot_template, self.robot_skin, self.blaster_models)
            except Exception as e:
                print(f"[init] Could not make the first-person blaster: {e}")
        self._prev_pos = {}     # pid -> (x, y)
        self._last_base_h = {}  # pid -> float last computed base heading
        self._seen_explosions = set()  # their numbers
        self._grenade_hold_start = None
        self.blasts = []

        # flag visuals
        self.flag_nodes: Dict[int, NodePath] = {}  # key: team id (TEAM_NEUTRAL or team flag id) -> NodePath
        self.flags = Flags(self.loader, float(self.cfg.get("flag", {}).get("scale", 1.2)))
        # determine neutral color (distinct from teams)
        try:
            col = self.cfg.get("colors", {}).get("neutral_flag")
            if col is None:
                # bright gold/yellow default (distinct from red/blue)
                col = [1.0, 0.92, 0.25, 1.0]
            self._neutral_flag_color = LColor(*col)
        except Exception:
            self._neutral_flag_color = LColor(1.0, 0.92, 0.25, 1.0)

        self.grenades = self._make_grenades()
        self.smokes = Smokes(self.render, self.camera, self.render2d)
        self.sensors = Sensors(self.render, {team: self._get_flag_color(team) for team in (TEAM_RED, TEAM_BLUE)})

        # cosmetics
        self.local_team = None  # filled post-handshake
        self.cosmetics = CosmeticsManager(self)

        # camera init
        if self.spectator and self.spec_pos is not None:
            self.camera.setPos(self.spec_pos)
        else:
            self.camera.setPos(0, -15, 3)
        self.mouse_locked = False
        self.center_mouse()

        # UI text (simple crosshair)
        from direct.gui.OnscreenText import OnscreenText
        self.crosshair = Crosshair(self.aspect2d)
        # Optional debug netgraph
        self._netgraph_enabled = bool((self.settings or {}).get("debug", {}).get("netgraph", False))
        self._netgraph = None
        if self._netgraph_enabled:
            self._netgraph = OnscreenText(text="", pos=(-1.3, -0.84), fg=(0.8, 1.0, 0.8, 1), align=TextNode.ALeft, scale=0.04, mayChange=True)
        # --- Killfeed/Message HUD state ---
        hud_cfg = self.cfg.get("hud", {})
        self._kill_ttl   = float(hud_cfg.get("killfeed_ttl", 4.0))
        self._kill_max   = int(hud_cfg.get("killfeed_max", 6))
        self._kill_scale = float(hud_cfg.get("killfeed_font_scale", 0.045))

        self._kill_seen = set()            # (t_ms, attacker_pid, victim_pid)
        # Message feed (top-left) — similar policy to killfeed
        self._msg_ttl   = float(hud_cfg.get("messagefeed_ttl", self._kill_ttl))
        self._msg_max   = int(hud_cfg.get("messagefeed_max", self._kill_max))
        self._msg_scale = float(hud_cfg.get("messagefeed_font_scale", self._kill_scale))
        self._msg_seen = set()             # (t_ms, actor_pid, event)

        # Text styling: define properties for team-colored inline segments
        try:
            tpm = TextPropertiesManager.getGlobalPtr()
            colors = self.cfg.get("colors", {})
            col_r = colors.get("team_red", (1.0, 0.25, 0.25, 1.0))
            col_b = colors.get("team_blue", (0.25, 0.5, 1.0, 1.0))
            tp_r = TextProperties(); tp_r.setTextColor(*col_r)
            tp_b = TextProperties(); tp_b.setTextColor(*col_b)
            tpm.setProperties("tr", tp_r)
            tpm.setProperties("tb", tp_b)
        except Exception:
            pass

        # Initialize feeds using a shared component
        self.kill_feed = HudFeed(x=0.95, y_start=0.92, align=TextNode.ARight,
                                 scale=self._kill_scale, max_items=self._kill_max, ttl=self._kill_ttl)
        colours = {TEAM_RED: self._get_flag_color(TEAM_RED), TEAM_BLUE: self._get_flag_color(TEAM_BLUE)}
        self.mini_map = MiniMap(self.a2dTopLeft, floor_plan(self._solid_cells, self._cube, starts_of(self.mapdata)), self.mapdata.capture_points, colours, **self._mini_map_wanted())
        self.msg_feed  = HudFeed(x=-1.25, y_start=self._below_mini_map(), align=TextNode.ALeft,
                                 scale=self._msg_scale, max_items=self._msg_max, ttl=self._msg_ttl)
        self.round_timer_text = OnscreenText(
            text="",
            pos=(0.0, 0.9),
            fg=(1, 1, 1, 1),
            align=TextNode.ACenter,
            scale=0.08,
            mayChange=True,
        )
        self.round_phase_text = OnscreenText(
            text="",
            pos=(0.0, 0.82),
            fg=(1, 1, 1, 1),
            align=TextNode.ACenter,
            scale=0.045,
            mayChange=True,
        )
        self.match_banner = OnscreenText(
            text="",
            pos=(0.0, 0.4),
            fg=(1, 1, 1, 1),
            shadow=(0, 0, 0, 0.8),
            align=TextNode.ACenter,
            scale=0.12,
            mayChange=True,
        )
        self._round_timer_warn_color = (1.0, 0.35, 0.35, 1.0)
        self._round_timer_base_color = (1.0, 1.0, 1.0, 1.0)
        # Message feed (top-left) — similar policy to killfeed
        self._msg_ttl   = float(hud_cfg.get("messagefeed_ttl", self._kill_ttl))
        self._msg_max   = int(hud_cfg.get("messagefeed_max", self._kill_max))
        self._msg_scale = float(hud_cfg.get("messagefeed_font_scale", self._kill_scale))
        self._msg_seen = set()             # (t_ms, actor_pid, event)

        # Text styling: define properties for team-colored inline segments
        try:
            tpm = TextPropertiesManager.getGlobalPtr()
            colors = self.cfg.get("colors", {})
            col_r = colors.get("team_red", (1.0, 0.25, 0.25, 1.0))
            col_b = colors.get("team_blue", (0.25, 0.5, 1.0, 1.0))
            tp_r = TextProperties(); tp_r.setTextColor(*col_r)
            tp_b = TextProperties(); tp_b.setTextColor(*col_b)
            tpm.setProperties("tr", tp_r)
            tpm.setProperties("tb", tp_b)
        except Exception:
            pass
        gp_cfg = self.cfg.get("gameplay", {})
        self.blaster = self.wanted_blaster = known(self.settings.get("profile", {}).get("blaster"))
        wanted = self.settings.get("profile", {}).get("gadget")
        self.wanted_gadget = wanted if wanted in gadgets.GADGETS else gadgets.USUAL
        # Recoil model (client-side aim offsets only)
        # Use simplified gameplay keys; ignore legacy camera_recoil block.
        self.recoil_per_shot_deg = float(gp_cfg.get("recoil_per_shot_deg", 0.1))
        # Exponential decay rate in Hz (larger = faster return). Fallback preserves behavior if key absent.
        self.recoil_decay_hz = float(gp_cfg.get("recoil_decay_hz", 7.5))
        # Recoil offsets (degrees) applied to aim only, not camera/view
        self.aim_yaw_offset = 0.0
        self.aim_pitch_offset = 0.0
        # Track firing/reload state to control when offsets reset
        self.prev_fire_pressed = False
        self.was_reloading = False
        self.shots_left = int(self.blaster_rules().get("shots_per_mag", 20))
        self.reload_end = 0.0
        self.last_local_fire = 0.0
        self.ammo_text = OnscreenText(text=str(self.shots_left), pos=(1.25, -0.95), fg=(1,1,1,1), align=TextNode.ARight, scale=0.07, mayChange=True)
        self.grenade_text = OnscreenText(text="", pos=(1.25, -0.86), fg=(1, 1, 1, 1), align=TextNode.ARight, scale=0.045, mayChange=True)
        self.health_text = OnscreenText(text="", pos=(1.25, -0.77), fg=(0.45, 1.0, 0.55, 1), align=TextNode.ARight, scale=0.05, mayChange=True)
        self.blaster_text = OnscreenText(text="", pos=(1.25, -0.68), fg=(1, 1, 1, 1), align=TextNode.ARight, scale=0.05, mayChange=True)
        self.choice_text = OnscreenText(text="", pos=(-0.62, -0.42), fg=(1, 1, 1, 1), align=TextNode.ALeft, scale=0.055, mayChange=True)
        self.hit_marker = OnscreenText(text="x", pos=(0, 0), fg=(1, 0.85, 0.3, 1), scale=0.11, mayChange=True)
        self.hit_marker.hide()
        self._landed, self._marked_at, self._was_hit_at, self._health = None, -1.0, -1.0, 0
        if self.spectator:
            self.health_text.hide()
            self.crosshair.hide()
            self.ammo_text.hide()
            self.grenade_text.hide()
            self.blaster_text.hide()
        self.scoreboard = Scoreboard(self)
        self.show_ratings = bool(from_state("show_ratings", self.settings.get("show_ratings", False)))  # how strong everyone is, as a number
        self.notice = ""  # about the connection. Set on the network's thread, and shown by update_task
        self.server_is_back = False  # after it hung up. Then this match is over, and another can begin
        self.notice_text = OnscreenText(text="", pos=(0, 0.1), fg=(1, 1, 1, 1), shadow=(0, 0, 0, 1), scale=0.07, mayChange=True)
        self._bot_debug_state: Dict[str, Any] = {}
        self._bot_debug_enabled = bool(int(os.environ.get("BOT_DEBUG", "0")))
        self.bot_debug_overlay: Optional[OnscreenText] = OnscreenText(
            text="",
            pos=(-1.28, 0.36),
            fg=(0.9, 0.95, 1, 0.9),
            align=TextNode.ALeft,
            scale=0.035,
            mayChange=True,
        )
        if self.bot_debug_overlay is not None:
            self.bot_debug_overlay.hide()
        self._bot_debug_root = self.render.attachNewNode("botDebugRoot")
        self._bot_debug_root.setDepthWrite(False)
        self._bot_debug_root.setTransparency(TransparencyAttrib.M_alpha)
        self._bot_debug_root.setLightOff(1)
        self._bot_debug_root.hide()
        self._bot_debug_labels: Dict[int, Tuple[NodePath, TextNode]] = {}
        self._bot_debug_paths: Dict[int, NodePath] = {}
        self._bot_role_markers: Dict[int, NodePath] = {}
        self.accept("f9", self._toggle_bot_debug_overlay)

        # Without this, holding Shift/Ctrl turns "w" into "shift-w"/"control-w"
        # and movement keys pressed after the modifier are missed.
        for thrower in self.buttonThrowers or []:
            thrower.node().setModifierButtons(ModifierButtons())

        # key state
        self.keys = set()
        for key in ["w", "a", "s", "d", "space", "control", "shift", "e", "tab", "m", "n", "r", "-", "=", *CHOOSE, *CHOOSE_GADGET]:
            self.accept(key, self.on_key, [key, True])
            self.accept(key + "-up", self.on_key, [key, False])
        self.accept("escape", sys.exit)
        self.accept("f8", self._toggle_nav_debug_overlay)

        # mouse update
        self.taskMgr.add(self.update_task, "update")

        # --- network start (connect first, then start recv loop) ---
        self.net_runner = AsyncRunner()
        self._initiate_connection(self.host, self.port)

        # optional: a small heartbeat so you can see snapshots arriving
        self._last_state_log = 0.0

        perf_dump.maybe_dump(self)
        self.nav_graph = None
        self.role = SpectatorRole(self) if self.spectator else PlayerRole(self)
        self.role.setup()
        self._build_nav_debug_overlay()


    def center_mouse(self):
        wp = WindowProperties()
        wp.setCursorHidden(True)
        self.win.requestProperties(wp)
        self.mouse_locked = True

    def _build_chunked_world(self, map_file: str) -> None:
        try:
            grid, block_registry, nav_graph = load_map_to_voxels(map_file)
        except Exception as exc:
            raise RuntimeError(f"[perf] chunk build failed to load voxels: {exc}") from exc

        self.nav_graph = nav_graph
        self._nav_graph_data = nav_graph

        chunk_size = self._chunk_size_from_config()
        cube_size = float(getattr(self.mapdata, "cube_size", 1.0) or 1.0)
        origin_indices = self._voxel_origin_indices(cube_size)
        use_atlas = bool(engine_config_get("world.texture_atlas.enabled", False))

        chunk_index = ChunkIndex(grid, chunk_size=chunk_size)

        collider_cfg = engine_config_get("debug.colliders", {})
        if not isinstance(collider_cfg, dict):
            collider_cfg = {}
        debug_mode_cfg = str(collider_cfg.get("mode", "off") or "off").strip().lower()
        debug_enabled_flag = bool(collider_cfg.get("enabled", False))
        debug_toggle_key = str(collider_cfg.get("toggle_key", "f7") or "f7").strip().lower()
        build_debug = bool(collider_cfg.get("build", True))
        if debug_mode_cfg not in self._collider_debug_modes:
            debug_mode_cfg = "off"
        self._collider_debug_index = self._collider_debug_modes.index(debug_mode_cfg)
        debug_build = build_debug or debug_enabled_flag or debug_mode_cfg in ("wire", "solid")
        self._chunk_debug_nodes = {}

        chunk_debug_root: Optional[NodePath] = None
        if debug_build:
            chunk_debug_root = self.render.attachNewNode("chunk_colliders")
            chunk_debug_root.hide()
            chunk_debug_root.setTransparency(TransparencyAttrib.M_alpha)
            chunk_debug_root.setBin("transparent", 18)
        self._collider_debug_root = chunk_debug_root
        self._collider_debug_toggle_key = debug_toggle_key if debug_toggle_key else None

        atlas_texture = None
        atlas_meta = {}
        if use_atlas:
            atlas_texture, atlas_meta = self._load_atlas_assets()
            if atlas_texture is None or not atlas_meta:
                print("[perf] chunking atlas disabled (missing texture or meta)")
                use_atlas = False

        greedy_cfg = engine_config_get("world.chunking.greedy", False)
        if isinstance(greedy_cfg, str):
            greedy_enabled = greedy_cfg.strip().lower() not in ("", "0", "false", "no")
        else:
            greedy_enabled = bool(greedy_cfg)

        solid_voxels: Set[Tuple[int, int, int]] = set()
        for key in chunk_index.iter_chunk_keys():
            for x, y, z, block_id in chunk_index.iter_blocks_in_chunk(key):
                wx = x + origin_indices[0]
                wy = y + origin_indices[1]
                wz = z + origin_indices[2]
                if block_id != 0:
                    block_def = block_registry.get(block_id)
                    opaque = True if block_def is None else getattr(block_def, "opaque", True)
                    if opaque:
                        solid_voxels.add((wx, wy, wz))

        self._solid_cells, self._cube = solid_voxels, cube_size

        def is_solid(wx: int, wy: int, wz: int) -> bool:
            return (wx, wy, wz) in solid_voxels

        mesher = ChunkMesher(
            block_registry,
            use_atlas,
            cube_size=cube_size,
            atlas_meta=atlas_meta,
            atlas_texture=atlas_texture,
            greedy=greedy_enabled,
            textures=None if use_atlas else load_block_textures(self.cfg, self.mapdata.look),
        )
        chunk_root = self.render.attachNewNode("world_chunks")

        try:
            render_distance = int(engine_config_get("world.render_distance_chunks", 8))
        except Exception:
            render_distance = 8
        try:
            update_hz = float(engine_config_get("world.chunking.update_hz", 8.0))
        except Exception:
            update_hz = 8.0

        manager = WorldChunkManager(
            chunk_root,
            chunk_size=chunk_size,
            cube_size=cube_size,
            origin_indices=origin_indices,
            render_distance=render_distance,
            bullet_world=None,
            tick_hz=update_hz,
            debug_parent=chunk_debug_root,
        )

        total_faces = 0
        total_vertices = 0
        chunk_count = 0

        for key in chunk_index.iter_chunk_keys():
            blocks = []
            for x, y, z, block_id in chunk_index.iter_blocks_in_chunk(key):
                wx = x + origin_indices[0]
                wy = y + origin_indices[1]
                wz = z + origin_indices[2]
                blocks.append((wx, wy, wz, block_id))
            if not blocks:
                continue

            (start_x, start_y, start_z), _ = chunk_index.world_bounds_in_chunk(key)
            chunk_origin = (
                start_x + origin_indices[0],
                start_y + origin_indices[1],
                start_z + origin_indices[2],
            )

            node = mesher.build_geomnode(blocks, chunk_origin, chunk_size, solid_lookup=is_solid)
            geom_node = node.node()
            if geom_node.getNumGeoms() == 0:
                continue

            chunk_key = ChunkKey(key.x, key.y, key.z)
            debug_node = None
            if chunk_debug_root is not None:
                debug_node = self._make_chunk_debug_node(chunk_key, node, chunk_debug_root)
                self._chunk_debug_nodes[chunk_key] = debug_node

            manager.register_chunk(chunk_key, node, debug_node=debug_node)
            chunk_count += 1

            node_triangles = 0
            node_vertices = 0
            for gi in range(geom_node.getNumGeoms()):
                geom = geom_node.getGeom(gi)
                vdata = geom.getVertexData()
                if vdata is not None:
                    # Geoms in a chunk share one vertex table.
                    node_vertices = max(node_vertices, vdata.getNumRows())
                for pi in range(geom.getNumPrimitives()):
                    prim = geom.getPrimitive(pi)
                    node_triangles += prim.getNumPrimitives()

            total_faces += node_triangles // 2
            total_vertices += node_vertices

        if chunk_count == 0:
            chunk_root.removeNode()
            raise RuntimeError("[perf] chunk build produced zero mesh chunks")

        make_trim(
            self.render,
            solid_voxels,
            cube_size,
            self.theme,
            rings=(
                *((stand, FLAG_PICKUP_RADIUS, "neutral") for stand in self.mapdata.flag_stands or [self.mapdata.neutral_flag_stand]),
                *([(p, CAPTURE_POINT_RADIUS, "point") for p in self.mapdata.capture_points] or
                  [(self.mapdata.red_base, BASE_CAPTURE_RADIUS, "red"), (self.mapdata.blue_base, BASE_CAPTURE_RADIUS, "blue")]),
            ),
            only=look_of(self.cfg, self.mapdata.look).get("trim", ""),
        )
        self.world_chunks_np = chunk_root
        self.chunk_manager = manager

        if self._collider_debug_toggle_key:
            self.accept(self._collider_debug_toggle_key, self._cycle_collider_debug_mode)
        self._apply_collider_debug_style(self._collider_debug_modes[self._collider_debug_index])

        focus = self.camera.getPos(self.render)
        manager.update((focus.x, focus.y, focus.z), time.time(), force=True)
        active_nodes = manager.active_render_count
        print(
            f"[perf] chunking built chunks={chunk_count} faces={total_faces} "
            f"vertices={total_vertices} nodes={active_nodes}/{manager.total_chunks}"
        )

    def _make_chunk_debug_node(self, key: ChunkKey, chunk_node: NodePath, parent: NodePath) -> NodePath:
        geom_copy = chunk_node.node().makeCopy()
        debug_np = parent.attachNewNode(geom_copy)
        debug_np.setTransform(chunk_node.getTransform())
        debug_np.setName(f"chunk_debug_{key.x}_{key.y}_{key.z}")
        color = self._chunk_debug_color(key)
        debug_np.setPythonTag("debug_color", color)
        debug_np.setColorScale(color[0], color[1], color[2], 1.0)
        debug_np.setTransparency(TransparencyAttrib.M_alpha)
        debug_np.setLightOff(1)
        debug_np.setTextureOff(1)
        debug_np.setDepthTest(True)
        debug_np.setDepthWrite(False)
        debug_np.setShaderOff(1)
        return debug_np

    def _chunk_debug_color(self, key: ChunkKey) -> Tuple[float, float, float]:
        seed = (key.x * 73856093) ^ (key.y * 19349663) ^ (key.z * 83492791)
        rng = random.Random(seed & 0xFFFFFFFF)
        return (
            0.35 + 0.55 * rng.random(),
            0.35 + 0.55 * rng.random(),
            0.35 + 0.55 * rng.random(),
        )

    def _apply_collider_debug_style(self, mode: str) -> None:
        if mode not in self._collider_debug_modes:
            mode = "off"
        self._collider_debug_index = self._collider_debug_modes.index(mode)

        has_geo = bool(self._chunk_debug_nodes)
        chunk_mgr = self.chunk_manager
        if chunk_mgr is not None:
            chunk_mgr.set_debug_visible(mode in ("wire", "solid") and has_geo)

        if self.world_chunks_np is not None and not self.world_chunks_np.isEmpty():
            if mode in ("wire", "solid") and has_geo:
                self.world_chunks_np.hide()
            else:
                self.world_chunks_np.show()

        if mode in ("wire", "solid") and not has_geo:
            try:
                print("[debug] collider overlay: no debug geometry available (enable debug.colliders.build)")
            except Exception:
                pass
            return
        if not has_geo:
            return

        alpha = 1.0 if mode == "wire" else 0.3
        for debug_np in self._chunk_debug_nodes.values():
            if debug_np.isEmpty():
                continue
            if mode == "wire":
                debug_np.setRenderModeWireframe()
                debug_np.setTwoSided(True)
                debug_np.setAttrib(CullFaceAttrib.make(CullFaceAttrib.MCullNone))
            else:
                debug_np.setRenderModeFilled()
                debug_np.setTwoSided(False)
                debug_np.setAttrib(CullFaceAttrib.make(CullFaceAttrib.MCullClockwise))
            color = debug_np.getPythonTag("debug_color")
            if not isinstance(color, tuple) or len(color) != 3:
                color = (1.0, 0.5, 0.2)
            debug_np.setColorScale(color[0], color[1], color[2], alpha)
            debug_np.setTransparency(TransparencyAttrib.M_alpha)
            debug_np.setDepthWrite(False)
            debug_np.setLightOff(1)
            debug_np.setTextureOff(1)

    def _cycle_collider_debug_mode(self) -> None:
        self._collider_debug_index = (self._collider_debug_index + 1) % len(self._collider_debug_modes)
        mode = self._collider_debug_modes[self._collider_debug_index]
        self._apply_collider_debug_style(mode)
        try:
            print(f"[debug] collider overlay mode → {mode}")
        except Exception:
            pass

    def _chunk_size_from_config(self) -> Tuple[int, int, int]:
        cfg = engine_config_get("world.chunking.size", [16, 16, 16])
        if not isinstance(cfg, (list, tuple)) or len(cfg) != 3:
            return (16, 16, 16)
        out = []
        for value in cfg:
            try:
                out.append(max(1, int(value)))
            except Exception:
                out.append(16)
        return tuple(out[:3])

    def _load_atlas_assets(self):
        path = engine_config_get("world.texture_atlas.path", "assets/atlas/atlas.png")
        meta_path = engine_config_get("world.texture_atlas.meta", "assets/atlas/atlas_meta.json")

        texture = None
        try:
            texture = self.loader.loadTexture(path)
        except Exception as exc:
            print(f"[perf] chunking atlas texture load failed: {exc}")

        meta = {}
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
            if isinstance(raw, dict):
                for name, coords in raw.items():
                    try:
                        if isinstance(coords, dict):
                            u0 = float(coords.get("u0", 0.0))
                            v0 = float(coords.get("v0", 0.0))
                            u1 = float(coords.get("u1", 1.0))
                            v1 = float(coords.get("v1", 1.0))
                        elif isinstance(coords, (list, tuple)) and len(coords) == 4:
                            u0, v0, u1, v1 = map(float, coords)
                        else:
                            continue
                        meta[str(name)] = (u0, v0, u1, v1)
                    except Exception:
                        continue
        except Exception as exc:
            print(f"[perf] chunking atlas meta load failed: {exc}")

        return texture, meta

    def _voxel_origin_indices(self, cube_size: float) -> Tuple[int, int, int]:
        origin = [0, 0, 0]
        first = True
        for block in self.mapdata.blocks:
            indices = []
            for axis in range(3):
                idx = int(round((block.pos[axis] - 0.5 * cube_size) / cube_size))
                indices.append(idx)
            if first:
                origin = indices
                first = False
            else:
                for axis in range(3):
                    if indices[axis] < origin[axis]:
                        origin[axis] = indices[axis]
        return tuple(origin)

    # --- Snapshot buffering & ingestion ---------------------------------

    def _insert_snapshot(self, snap: Dict[str, Any]):
        """
        Insert a snapshot into our time-sorted buffer.
        We keep ~2 seconds of history or at most ~120 snapshots.
        """
        t = float(snap.get("time", 0.0))
        idx = bisect(self.snap_times, t)
        self.snapshots.insert(idx, snap)
        self.snap_times.insert(idx, t)
        self.latest_server_time = max(self.latest_server_time, t)

        # Queue each shot once. It is only in a few updates, which slow frames may never show.
        new = [b for b in snap.get("beams", []) if b["t"] > self._newest_beam]
        if new:
            self._newest_beam = max(b["t"] for b in new)
            self._beams_waiting.extend(sorted(new, key=lambda b: b["t"]))

        if self.match_sounds is not None:
            self.match_sounds.take(snap)

        # Trim by max count
        MAX_SNAPS = 120
        if len(self.snapshots) > MAX_SNAPS:
            trim = len(self.snapshots) - MAX_SNAPS
            del self.snapshots[:trim]
            del self.snap_times[:trim]

        # Trim by age window (older than latest-2s)
        while len(self.snapshots) >= 2 and (self.snap_times[-1] - self.snap_times[0]) > 2.0:
            self.snapshots.pop(0)
            self.snap_times.pop(0)

    def on_state(self, state):
        bot_debug = state.get("bot_debug") if isinstance(state, dict) else None
        if isinstance(bot_debug, dict):
            self._bot_debug_state = bot_debug
        else:
            self._bot_debug_state = {}
        if "you" in state:
            self._own_states.append(state["you"])
        # Thread-safe enough; render thread only reads.
        self._insert_snapshot(state)
        self.client.state = state  # still exposed if needed

        # Throttled log to confirm UI is being fed
        now = time.time()
        if now - getattr(self, "_last_state_log", 0) > 1.0:
            # print(f"[net] snapshot: t={state.get('time', 0):.2f} players={len(state.get('players', []))}")
            self._last_state_log = now

    def _toggle_bot_debug_overlay(self):
        if not self.bot_debug_overlay:
            return
        self._bot_debug_enabled = not self._bot_debug_enabled
        self.net_runner.run_coro(self.client.ask_for_bot_debug(self._bot_debug_enabled))
        if self._bot_debug_enabled and self._bot_debug_state:
            self.bot_debug_overlay.show()
        else:
            self.bot_debug_overlay.hide()

    def _update_bot_debug_overlay(self):
        if not self.bot_debug_overlay:
            return
        if not self._bot_debug_enabled:
            self.bot_debug_overlay.hide()
            self._clear_bot_debug_markers()
            return
        state = self._bot_debug_state or {}
        if not state:
            self.bot_debug_overlay.setText("Bot Debug: waiting…")
            self.bot_debug_overlay.show()
            self._clear_bot_debug_markers()
            return
        lines = ["Bot Debug"]
        players_by_pid: Dict[int, Dict[str, Any]] = {}
        if self.client and isinstance(getattr(self.client, "state", None), dict):
            for pdata in self.client.state.get("players", []) or []:
                try:
                    pid_val = int(pdata.get("pid"))
                except Exception:
                    continue
                players_by_pid[pid_val] = pdata
        try:
            keys = sorted(state.keys(), key=lambda k: int(k))
        except Exception:
            keys = list(state.keys())
        for key in keys[:10]:
            entry = state.get(key, {})
            pid = int(key) if str(key).isdigit() else key
            behavior = entry.get("behavior") or entry.get("state") or "?"
            score = entry.get("score")
            target = entry.get("target")
            carrying = entry.get("carrying_flag")
            player_info = players_by_pid.get(pid, {})
            name = player_info.get("name") or entry.get("name") or f"Bot{pid}"
            team = player_info.get("team", entry.get("team"))
            name_markup = name
            if team == TEAM_RED:
                name_markup = "\x01tr\x01" + name + "\x02"
            elif team == TEAM_BLUE:
                name_markup = "\x01tb\x01" + name + "\x02"
            decision_meta = entry.get("decision_meta") if isinstance(entry.get("decision_meta"), dict) else {}
            tactic = decision_meta.get("tactic")
            role = entry.get("squad_role", {}).get("role") if isinstance(entry.get("squad_role"), dict) else None
            micro = entry.get("micro_state", {}).get("state") if isinstance(entry.get("micro_state"), dict) else None
            line = f"{name_markup} #{pid}: {behavior}"
            if tactic:
                line += f" <{tactic}>"
            if role:
                line += f" [{role}]"
            if micro:
                line += f" {{{micro}}}"
            if score is not None:
                line += f" (s={score})"
            if carrying:
                line += " [FLAG]"
            if target:
                try:
                    tx, ty, tz = target
                    line += f" -> ({tx:.1f},{ty:.1f})"
                except Exception:
                    pass
            lines.append(line)
        self.bot_debug_overlay.setText("\n".join(lines))
        self.bot_debug_overlay.show()
        self._update_bot_debug_markers(state, players_by_pid)

    def _clear_bot_debug_markers(self) -> None:
        if not hasattr(self, "_bot_debug_root"):
            return
        for node, _ in list(self._bot_debug_labels.values()):
            if node and not node.isEmpty():
                node.removeNode()
        self._bot_debug_labels.clear()
        for node in list(self._bot_debug_paths.values()):
            if node and not node.isEmpty():
                node.removeNode()
        self._bot_debug_paths.clear()
        for node in list(self._bot_role_markers.values()):
            if node and not node.isEmpty():
                node.removeNode()
        self._bot_role_markers.clear()
        if self._bot_debug_root and not self._bot_debug_root.isEmpty():
            self._bot_debug_root.hide()

    def _update_bot_debug_markers(
        self,
        state: Dict[str, Any],
        players_by_pid: Dict[int, Dict[str, Any]],
    ) -> None:
        if not self._bot_debug_enabled or not state:
            self._clear_bot_debug_markers()
            return
        if not getattr(self, "_bot_debug_root", None) or self._bot_debug_root.isEmpty():
            return

        colors_cfg = self.cfg.get("colors", {}) if isinstance(self.cfg, dict) else {}
        col_red = colors_cfg.get("team_red", (1.0, 0.25, 0.25, 1.0))
        col_blue = colors_cfg.get("team_blue", (0.25, 0.5, 1.0, 1.0))
        col_default = (0.9, 0.95, 1.0, 1.0)

        active: Set[int] = set()

        def _arrowhead(builder: LineSegs, start: Vec3, end: Vec3) -> None:
            direction = end - start
            total = direction.length()
            if total <= 1e-6:
                return
            direction.normalize()
            arrow_len = min(0.8, total * 0.45)
            base = end - direction * arrow_len
            width = arrow_len * 0.5
            up = Vec3(0.0, 0.0, 1.0)
            right = direction.cross(up)
            if right.lengthSquared() <= 1e-6:
                up = Vec3(0.0, 1.0, 0.0)
                right = direction.cross(up)
            if right.lengthSquared() <= 1e-6:
                return
            right.normalize()
            builder.moveTo(end)
            builder.drawTo(base + right * width)
            builder.moveTo(end)
            builder.drawTo(base - right * width)

        for key, entry in state.items():
            try:
                pid = int(key)
            except Exception:
                continue
            player_info = players_by_pid.get(pid, {})
            pos = entry.get("position") or (
                player_info.get("x", 0.0),
                player_info.get("y", 0.0),
                player_info.get("z", 0.0),
            )
            try:
                px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            except Exception:
                continue
            team = player_info.get("team", entry.get("team"))
            if team == TEAM_RED:
                label_color = col_red
            elif team == TEAM_BLUE:
                label_color = col_blue
            else:
                label_color = col_default

            name = player_info.get("name") or entry.get("name") or f"Bot{pid}"
            label_entry = self._bot_debug_labels.get(pid)
            if not label_entry or label_entry[0].isEmpty():
                text_node = TextNode(f"bot-label-{pid}")
                text_node.setAlign(TextNode.ACenter)
                text_node.setText(name)
                text_node.setTextColor(*label_color)
                node = self._bot_debug_root.attachNewNode(text_node)
                node.setBillboardPointEye()
                node.setScale(0.45)
                node.setLightOff(1)
                self._bot_debug_labels[pid] = (node, text_node)
            else:
                node, text_node = label_entry
                text_node.setText(name)
                text_node.setTextColor(*label_color)

            node = self._bot_debug_labels[pid][0]
            node.setPos(px, py, pz + PLAYER_HEIGHT + 0.4)

            # Rebuild path visualization each frame (cheap for short tails)
            existing_path = self._bot_debug_paths.pop(pid, None)
            if existing_path and not existing_path.isEmpty():
                existing_path.removeNode()
            existing_role_marker = self._bot_role_markers.pop(pid, None)
            if existing_role_marker and not existing_role_marker.isEmpty():
                existing_role_marker.removeNode()

            path_nodes = entry.get("path_nodes") or []
            target = entry.get("target")
            role_state = entry.get("squad_role") if isinstance(entry.get("squad_role"), dict) else None
            points: List[Vec3] = [Vec3(px, py, pz)]
            for waypoint in path_nodes:
                try:
                    wx = float(waypoint[0])
                    wy = float(waypoint[1])
                except Exception:
                    continue
                points.append(Vec3(wx, wy, pz))
            if target and isinstance(target, (list, tuple)) and len(target) >= 3:
                try:
                    tx = float(target[0])
                    ty = float(target[1])
                    tz = float(target[2])
                except Exception:
                    tx = ty = tz = None
                if tx is not None:
                    points.append(Vec3(tx, ty, tz))

            if len(points) > 1:
                segs = LineSegs()
                segs.setThickness(2.6)
                segs.setColor(label_color[0], label_color[1], label_color[2], 0.85)
                segs.moveTo(points[0])
                for pt in points[1:]:
                    segs.drawTo(pt)
                _arrowhead(segs, points[-2], points[-1])
                path_np = self._bot_debug_root.attachNewNode(segs.create())
                path_np.setDepthWrite(False)
                path_np.setTransparency(TransparencyAttrib.M_alpha)
                path_np.setLightOff(1)
                self._bot_debug_paths[pid] = path_np
            if role_state and role_state.get("target_pos"):
                tx, ty, tz = role_state["target_pos"]
                marker = LineSegs()
                marker.setColor(0.95, 0.75, 0.2, 0.9)
                marker.setThickness(3.0)
                marker.drawTo(Vec3(tx, ty, tz + 0.2))
                marker.drawTo(Vec3(tx, ty, tz + 2.0))
                marker_np = self._bot_debug_root.attachNewNode(marker.create())
                marker_np.setDepthWrite(False)
                marker_np.setLightOff(1)
                self._bot_role_markers[pid] = marker_np

            active.add(pid)

        # Remove stale markers
        for pid, (node, _text) in list(self._bot_debug_labels.items()):
            if pid not in active:
                if node and not node.isEmpty():
                    node.removeNode()
                self._bot_debug_labels.pop(pid, None)
        for pid, node in list(self._bot_debug_paths.items()):
            if pid not in active:
                if node and not node.isEmpty():
                    node.removeNode()
                self._bot_debug_paths.pop(pid, None)
        for pid, node in list(self._bot_role_markers.items()):
            if pid not in active:
                if node and not node.isEmpty():
                    node.removeNode()
                self._bot_role_markers.pop(pid, None)

        if active:
            self._bot_debug_root.show()
        else:
            self._bot_debug_root.hide()

    def _build_nav_debug_overlay(self) -> None:
        if self._nav_debug_root is not None:
            try:
                self._nav_debug_root.removeNode()
            except Exception:
                pass
            self._nav_debug_root = None

        graph = self._nav_graph_data
        if not graph or not getattr(graph, "nodes", None):
            return

        root = self.render.attachNewNode("nav_graph_debug")
        root.hide()
        root.setTransparency(TransparencyAttrib.M_alpha)
        root.setDepthWrite(False)
        root.setLightOff(1)
        root.setTwoSided(True)
        root.setBin("transparent", 28)
        self._nav_debug_root = root
        self._nav_debug_enabled = False

        node_positions: Dict[str, Vec3] = {}
        kind_colors = {
            "cover": LColor(0.25, 0.85, 0.45, 0.55),
            "sniper": LColor(0.9, 0.8, 0.25, 0.55),
            "flank": LColor(0.2, 0.7, 0.95, 0.55),
            "objective": LColor(1.0, 0.45, 0.2, 0.55),
        }
        default_color = LColor(0.5, 0.6, 1.0, 0.55)

        for node_id, node in graph.nodes.items():
            try:
                pos = Vec3(float(node.pos[0]), float(node.pos[1]), float(node.pos[2]))
            except Exception:
                continue
            node_positions[node_id] = pos
            radius = float(getattr(node, "radius", 1.0) or 1.0)
            marker = self.loader.loadModel("models/box")
            marker.setScale(max(0.2, 0.4 * radius))
            marker.setPos(pos)
            color = kind_colors.get(getattr(node, "kind", "") or "", default_color)
            marker.setColor(color)
            marker.setTransparency(TransparencyAttrib.M_alpha)
            marker.setLightOff(1)
            marker.reparentTo(root)

            label_lines = [str(node_id)]
            kind = getattr(node, "kind", "") or "generic"
            label_lines.append(f"type: {kind}")
            tags = getattr(node, "tags", ()) or ()
            if tags:
                label_lines.append("tags: " + ",".join(str(t) for t in tags))
            try:
                label_lines.append(f"r={float(node.radius):.1f}")
            except Exception:
                pass
            text = TextNode(f"nav-label-{node_id}")
            text.setAlign(TextNode.ACenter)
            text.setText("\n".join(label_lines))
            text.setTextColor(1.0, 1.0, 0.9, 1.0)
            text_np = root.attachNewNode(text)
            text_np.setScale(0.4)
            text_np.setPos(pos + Vec3(0.0, 0.0, radius + 0.6))
            text_np.setEffect(BillboardEffect.makePointEye())
            text_np.setLightOff(1)

            facing = getattr(node, "facing", None)
            if facing:
                try:
                    fv = Vec3(float(facing[0]), float(facing[1]), float(facing[2]))
                except Exception:
                    fv = Vec3(0, 0, 0)
                if fv.lengthSquared() > 1e-6:
                    fv.normalize()
                    reach = max(1.0, radius * 1.5)
                    arrow = LineSegs()
                    arrow.setThickness(2.0)
                    arrow.setColor(color[0], color[1], color[2], 0.9)
                    arrow.moveTo(pos)
                    arrow.drawTo(pos + fv * reach)
                    arrow_np = root.attachNewNode(arrow.create())
                    arrow_np.setDepthWrite(False)
                    arrow_np.setTransparency(TransparencyAttrib.M_alpha)
                    arrow_np.setLightOff(1)

        weights = [max(0.0, float(getattr(link, "weight", 1.0) or 0.0)) for link in graph.links]
        if not weights:
            weights = [1.0]
        min_w = min(weights)
        max_w = max(weights)

        def _weight_norm(value: float) -> float:
            span = max_w - min_w
            if span <= 1e-6:
                return 0.5
            return max(0.0, min(1.0, (value - min_w) / span))

        def _add_arrowhead(builder: LineSegs, start: Vec3, end: Vec3, length_scale: float) -> None:
            direction = end - start
            total = direction.length()
            if total <= 1e-5:
                return
            direction.normalize()
            arrow_len = min(1.2, total * length_scale)
            arrow_width = arrow_len * 0.35
            base = end - direction * arrow_len
            up = Vec3(0.0, 0.0, 1.0)
            right = direction.cross(up)
            if right.lengthSquared() <= 1e-6:
                up = Vec3(0.0, 1.0, 0.0)
                right = direction.cross(up)
            if right.lengthSquared() <= 1e-6:
                up = Vec3(1.0, 0.0, 0.0)
                right = direction.cross(up)
            if right.lengthSquared() <= 1e-6:
                return
            right.normalize()
            builder.moveTo(end)
            builder.drawTo(base + right * arrow_width)
            builder.moveTo(end)
            builder.drawTo(base - right * arrow_width)

        for idx, link in enumerate(graph.links):
            source = node_positions.get(getattr(link, "source", ""))
            target = node_positions.get(getattr(link, "target", ""))
            if source is None or target is None:
                continue
            weight = float(getattr(link, "weight", 1.0) or 0.0)
            norm = _weight_norm(max(0.0, weight))
            color = LColor(
                0.25 + 0.75 * norm,
                0.85 - 0.55 * norm,
                1.0 - 0.7 * norm,
                0.9,
            )
            thickness = 1.5 + 3.5 * norm
            segs = LineSegs()
            segs.setThickness(thickness)
            segs.setColor(color)
            segs.moveTo(source)
            segs.drawTo(target)
            if getattr(link, "bidirectional", True):
                _add_arrowhead(segs, target, source, 0.18)
                _add_arrowhead(segs, source, target, 0.18)
            else:
                _add_arrowhead(segs, source, target, 0.25)
            link_np = root.attachNewNode(segs.create())
            link_np.setDepthWrite(False)
            link_np.setTransparency(TransparencyAttrib.M_alpha)
            link_np.setLightOff(1)

            mid = (source + target) * 0.5
            text = TextNode(f"nav-link-{idx}")
            text.setText(f"{weight:.2f}")
            text.setAlign(TextNode.ACenter)
            text.setTextColor(0.95, 1.0, 0.95, 0.9)
            text_np = root.attachNewNode(text)
            text_np.setScale(0.25)
            text_np.setPos(mid + Vec3(0.0, 0.0, 0.4))
            text_np.setEffect(BillboardEffect.makePointEye())
            text_np.setLightOff(1)

        if len(node_positions) == 0:
            try:
                root.removeNode()
            except Exception:
                pass
            self._nav_debug_root = None

    def _toggle_nav_debug_overlay(self) -> None:
        if self._nav_debug_root is None:
            self._build_nav_debug_overlay()
            if self._nav_debug_root is None:
                try:
                    print("[debug] nav overlay unavailable (no navigation graph)")
                except Exception:
                    pass
                return
        self._nav_debug_enabled = not self._nav_debug_enabled
        if self._nav_debug_enabled:
            self._nav_debug_root.show()
        else:
            self._nav_debug_root.hide()

    # --- Input handling ---------------------------------------------------

    def on_key(self, key, down):
        # Support toggle crouch via settings
        if key == "control" and self._toggle_crouch:
            if down:
                self._crouch_toggle_state = not bool(getattr(self, "_crouch_toggle_state", False))
            return
        if key == "m" and down:
            self.sound_board.muted = not self.sound_board.muted
            self.msg_feed.add_parts([("Sound off" if self.sound_board.muted else "Sound on", None)])
        if down and key in ("n", "-", "="):
            self.mini_map.switch() if key == "n" else self.mini_map.zoom(1 if key == "-" else -1)
            self.msg_feed.move_to(self._below_mini_map())
            keep_in_state("mini_map", {"around": self.mini_map.around, "reach": self.mini_map.reach})
        if down and key == "r":
            self.show_ratings = not self.show_ratings
            self.msg_feed.add_parts([("Ratings in the scores" if self.show_ratings else "Ratings hidden", None)])
            keep_in_state("show_ratings", self.show_ratings)
        if down and key in CHOOSE:
            self.wanted_blaster = CHOOSE[key]
        if down and key in CHOOSE_GADGET:
            self.wanted_gadget = CHOOSE_GADGET[key]
        if down:
            self.keys.add(key)
        else:
            self.keys.discard(key)

    def _mini_map_wanted(self) -> Dict[str, Any]:
        """Return how the player had the mini map last, or how the settings have it."""
        wanted = {**self.settings.get("mini_map", {}), **from_state("mini_map", {})}
        return {"around": bool(wanted.get("around", False)), "reach": float(wanted.get("reach", 25.0))}

    def _below_mini_map(self) -> float:
        return 0.92 - self.mini_map.height - 0.05

    def poll_mouse(self) -> Tuple[float, float]:
        if not self.mouseWatcherNode.hasMouse():
            return 0.0, 0.0
        m = self.mouseWatcherNode.getMouse()
        # convert to deltas by recentering each frame
        x = m.getX()
        y = m.getY()
        sens = float(self._controls.get("mouse_sensitivity", self.cfg.get("controls", {}).get("mouse_sensitivity", 0.12)))
        dx, dy = x * sens * 100.0, y * sens * 100.0
        self.win.movePointer(0, int(self.win.getXSize() / 2), int(self.win.getYSize() / 2))
        return dx, dy


    def _coerce_team_value(self, value) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip().lower()
            if stripped in ("", "none"):
                return None
            if stripped in (str(TEAM_RED), "red"):
                return TEAM_RED
            if stripped in (str(TEAM_BLUE), "blue"):
                return TEAM_BLUE
            try:
                return int(stripped)
            except ValueError:
                return None
        try:
            return int(value)
        except Exception:
            return None

    def _format_round_timer(self, seconds: float) -> str:
        seconds = max(0.0, float(seconds))
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        if minutes > 0:
            return f"{minutes}:{secs:02d}"
        if seconds >= 10.0:
            return f"{int(seconds):02d}"
        tenths = int((seconds - secs) * 10)
        tenths = max(0, min(9, tenths))
        return f"{secs:02d}.{tenths}"

    def _show_hits(self, me: Dict[str, Any]) -> None:
        """Show how many hits you can still take, and mark the ones you land. Older servers do not say."""
        health, most, landed = float(me.get("hp", 1)), int(me.get("max_hp", 1)), me.get("landed")
        if health < self._health and me.get("alive"):
            self._was_hit_at = self.render_time
        self._health = health
        hurt = self.render_time - self._was_hit_at < 0.4
        self.health_text.setText(f"HITS LEFT {health:g}" if most > 1 and me.get("alive") else "")
        self.health_text.setFg((1.0, 0.3, 0.2, 1.0) if hurt or health <= 1 else (0.45, 1.0, 0.55, 1.0))
        self.health_text.setScale(0.08 if hurt else 0.05)
        if landed is not None:
            if self._landed is not None and landed > self._landed:
                self._marked_at = self.render_time
            self._landed = landed
        self.hit_marker.show() if self.render_time - self._marked_at < 0.2 else self.hit_marker.hide()

    def blaster_rules(self) -> Dict[str, Any]:
        """Return the rules of the game for the blaster you have."""
        return rules_for(self.client.gameplay or self.cfg["gameplay"], self.blaster)

    def own_motion(self) -> Tuple[float, bool]:
        """Return how fast you go across the floor, and whether you are on it."""
        if self.predictor is None or not self.predictor.active:
            return 0.0, True
        vx, vy, _ = self.predictor.velocity()
        return math.hypot(vx, vy), self.predictor.on_ground()

    def _show_blasters(self, me: Dict[str, Any], rounds: Dict[str, Any]) -> None:
        """Show which blaster you have, and before a round also which there are."""
        self.blaster = known(me.get("blaster"))
        name, later = ABOUT[self.blaster][0].upper(), ABOUT[self.wanted_blaster][0]
        taken = rounds.get("phase") == "ready"  # or else it would be yours already
        self.blaster_text.setText(name if self.wanted_blaster == self.blaster else f"{name}  ({later} is taken)" if taken else f"{name}  (next round: {later})")
        choosing = rounds.get("phase", "live") != "live" and not self.spectator  # also while the last round is still being shown
        self.choice_text.setText("\n".join(
            f"{'>' if b == wanted else ' '} {key}  {about[b][0]}: {about[b][1]}" for keys, about, wanted in (
                (CHOOSE, ABOUT, self.wanted_blaster), (CHOOSE_GADGET, gadgets.ABOUT, self.wanted_gadget)) for key, b in keys.items()) if choosing else "")

    def _update_round_hud(self, snapshot: Optional[Dict[str, Any]]) -> None:
        """Show the time left in a round and who is still in it, or how long until the flag returns."""
        rounds = (snapshot or {}).get("rounds") or {}
        text, below, hurry = "", "", False
        if rounds and rounds["phase"] == "ready" and self._faced_round != rounds["round"] and self.local_team is not None:
            self._faced_round = rounds["round"]
            self._face_the_enemy()
        if rounds and rounds["phase"] == "live":
            text, hurry = self._format_round_timer(rounds["seconds"]), rounds["seconds"] <= 10.0
            alive = self._by_team(rounds["alive"])
            below = f"\1tr\1RED {alive[TEAM_RED]}\2   \1tb\1BLUE {alive[TEAM_BLUE]}\2"
        elif not rounds:
            back_in = max((float(f.get("back_in", 0.0)) for f in (snapshot or {}).get("flags", [])), default=0.0)
            if back_in > 0.0 and not snapshot.get("match_over"):
                text, below, hurry = str(math.ceil(back_in)), "Flag returns in", back_in <= 3.0
        self.round_timer_text.setText(text)
        self.round_timer_text.setFg(self._round_timer_warn_color if hurry else self._round_timer_base_color)
        watched = next((p["name"] for p in (snapshot or {}).get("players", []) if p["pid"] == self.watching.pid), None)
        self.round_phase_text.setText(below + (f"\nWatching {watched}  (fire for the next)" if watched else ""))

    def _face_the_enemy(self) -> None:
        """Look from your own base towards the other one."""
        bases = (self.mapdata.red_base, self.mapdata.blue_base)
        ours, theirs = bases if self.local_team == TEAM_RED else bases[::-1]
        self.yaw, self.pitch = math.degrees(math.atan2(ours[0] - theirs[0], theirs[1] - ours[1])), 0.0

    @staticmethod
    def _by_team(values: Dict[Any, Any]) -> Dict[int, Any]:
        """Undo what JSON does to numbers used as keys."""
        return {int(k): v for k, v in values.items()}

    def _update_match_banner(self, snapshot: Optional[Dict[str, Any]]) -> None:
        """Show who won the match or the round, a capture under way, and countdowns."""
        text, team = self._banner(snapshot or {})
        key = {TEAM_RED: "team_red", TEAM_BLUE: "team_blue"}.get(team)
        self.match_banner.setFg(tuple(self.cfg.get("colors", {}).get(key, (1, 1, 1, 1))))
        self.match_banner.setText(text)

    def _banner(self, snapshot: Dict[str, Any]) -> Tuple[str, Optional[int]]:
        rounds = snapshot.get("rounds") or {}
        side = {TEAM_RED: "RED", TEAM_BLUE: "BLUE"}
        if snapshot.get("match_over"):
            winner = self._coerce_team_value(snapshot.get("winner"))
            text = f"{side[winner]} TEAM WINS" if winner in side else "MATCH OVER"
            restart_in = snapshot.get("match_restart_in")
            return text + (f"\nNext match in {math.ceil(float(restart_in))}" if restart_in is not None else ""), winner
        if not rounds:
            return "", None
        if rounds["phase"] == "ready":
            task = "" if not self.mapdata.assault or self.local_team is None else (
                "\nYou attack: hold the flag at A or B" if self.local_team == TEAM_RED else "\nYou defend: keep them off A and B")
            return f"Round {rounds['round']}\n{math.ceil(rounds['seconds'])}{task}", None
        if rounds.get("result"):
            winner, why = rounds["result"]["team"], rounds["result"]["why"]
            wins = self._by_team(rounds["wins"])
            how = {"capture": "Flag captured", "elimination": "Last team standing", "time": "Time ran out"}.get(why, "")
            title = f"{side[winner]} WINS THE ROUND" if winner in side else "DRAW"
            return f"{title}\n{how}   {wins[TEAM_RED]} : {wins[TEAM_BLUE]}", winner
        capture = rounds.get("capture")
        if capture:
            return f"{side[capture['team']]} IS CAPTURING AT {POINT_NAMES[capture['point']]}\n{capture['seconds']:.1f}", capture["team"]
        return "", None

    def _apply_recoil(self):
        # Accumulate recoil into aim offsets (do not move the camera)
        # Apply a fixed vertical kick per shot. No yaw jitter by default.
        self.aim_pitch_offset -= float(self.recoil_per_shot_deg)

    # --- Interpolation helpers -------------------------------------------

    def _get_interp_pair(self) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
        """
        Choose two snapshots [s0, s1] bracketing our desired render time,
        and compute alpha in [0,1]. If we cannot bracket, we clamp.
        """
        if not self.snapshots:
            return None, None, 0.0
        if len(self.snapshots) == 1:
            # Only one snapshot: render as-is.
            s = self.snapshots[-1]
            return s, s, 0.0

        render_time = self.render_time

        # Find index i such that snap_times[i] <= render_time < snap_times[i+1]
        i = bisect_right(self.snap_times, render_time) - 1

        if i < 0:
            # Too early: clamp to first
            return self.snapshots[0], self.snapshots[0], 0.0
        if i >= len(self.snapshots) - 1:
            # Too late: clamp to last (avoid extrapolation)
            s = self.snapshots[-1]
            return s, s, 0.0

        t0 = self.snap_times[i]
        t1 = self.snap_times[i + 1]
        s0 = self.snapshots[i]
        s1 = self.snapshots[i + 1]
        if t1 <= t0 + 1e-6:
            return s1, s1, 0.0
        alpha = (render_time - t0) / (t1 - t0)
        alpha = max(0.0, min(1.0, alpha))
        return s0, s1, alpha

    # --- Your own movement ------------------------------------------------
    def _predict_movement(self, dt: float) -> None:
        self.new_moves = []
        if self.spectator or not self.client.gameplay:
            return
        if self.predictor is None:
            mover = PlayerMover(self._solid_cells, self._cube, self.client.gameplay)
            self.predictor = Predictor(mover, ArenaFeatures(self.mapdata, mover.height))
        if self._own_states:
            state = self._own_states.popleft()
            if state is None:
                self.predictor.stop()
            else:
                self.predictor.check(state)
                self._own_ammo = (state["shot"], state["ammo"])
                self.client.pulled += [[*pull, round(self.client.state_gap, 3)] for pull in self.predictor.pulled]
                self.predictor.pulled.clear()
        mx, mz, jump, crouch, walk = self.role.wanted_movement()
        keys = JUMP * jump + WALK * walk + CROUCH * crouch
        self.new_moves = self.predictor.advance(dt, mx, mz, self.yaw, keys)

    def _own_position(self, received: Tuple[float, float, float], dt: float) -> Tuple[float, float, float]:
        """Return where to show yourself, given where the server's updates have you by now."""
        if self.predictor is not None and self.predictor.active:
            self._own_shown = self.predictor.position()
            self._own_gap = None
            return self._own_shown
        # Tagged out: the updates are a little behind what was shown, so ease back to them.
        if self._own_gap is None:
            gap = tuple(a - b for a, b in zip(self._own_shown, received))
            self._own_gap = gap if math.hypot(*gap) < 5.0 else (0.0, 0.0, 0.0)
        self._own_gap = tuple(v * math.exp(-8.0 * dt) for v in self._own_gap)
        return tuple(a + b for a, b in zip(received, self._own_gap))

    # --- Render helpers ---------------------------------------------------

    def _render_beams(self, dt: float) -> None:
        """Start a tracer for each shot others have fired by now, and move all of them on."""
        self.tracers.update(dt)
        while self._beams_waiting and self._beams_waiting[0]["t"] <= self.render_time:
            beam = self._beams_waiting.popleft()
            age = self.render_time - beam["t"]
            if age > 0.5:
                continue  # from before a long pause
            if beam.get("owner") == self.client.pid and self.predictor is not None:
                continue  # already drawn, the moment it was fired
            start = (beam["sx"], beam["sy"], beam["sz"])
            muzzle = self.robot_parts.get(beam.get("owner"), {}).get("muzzle")
            if muzzle is not None:
                start = muzzle.getPos(self.render)
                if not beam.get("pellet"):
                    self.tracers.flash(beam.get("team"), muzzle)
            self.tracers.fire(beam.get("team"), start, (beam["ex"], beam["ey"], beam["ez"]), beam.get("hit", True), age, known(beam.get("kind")))

    def show_own_shot(self, number: int, yaw: float, pitch: float, spread_deg: float) -> None:
        """Draw a shot of yours at once, ending where the server will find that it does."""
        if self.blaster_view is not None:
            self.blaster_view.fire()
        if self.predictor is None or not self.predictor.active:
            return
        gameplay = self.client.gameplay
        height = float(gameplay["player_height"])
        x, y, z = self.predictor.position()
        eye = (x, y, z + EYE_HEIGHT * height)
        s0, s1, share = self._get_interp_pair()
        before, after = ({p["pid"]: p for p in (s or {}).get("players", [])} for s in (s0, s1))
        targets = [
            (pid, place) for pid, place in shown_between(before, after, share).items()
            if pid != self.client.pid and (self.client.friendly_fire or (after.get(pid) or before[pid])["team"] != self.client.team)
        ]
        shown = self.blaster_view is not None and self.blaster_view.visible
        start, ends = self.blaster_view.muzzle(self.render) if shown else eye, []
        for pellet in range(max(1, int(self.blaster_rules().get("pellets", 1)))):
            direction = shot_direction(math.radians(yaw), math.radians(pitch), spread_deg, shot_chance(self.client.pid, number, pellet))
            ends.append(trace(
                self._solid_cells, self._cube, eye, direction, float(gameplay.get("laser_range_m", 80.0)),
                targets, float(gameplay["player_radius"]), height,
            ))
            self.tracers.fire(self.client.team, start, ends[-1][0], ends[-1][2], blaster=self.blaster)
        if self.match_sounds is not None:
            end, victim, hit = next((e for e in ends if e[1] is not None), ends[0])  # one noise for all of them
            self.match_sounds.own_shot(eye, end, victim, hit, self.blaster)

    def own_noise(self, kind: str) -> None:
        """Hear something you do at once."""
        if self.match_sounds is not None:
            self.match_sounds.own(kind, tuple(self.camera.getPos(self.render)))

    def _listen(self, dt: float, latest: Optional[Dict[str, Any]]) -> None:
        """Play what is to be heard from where you look."""
        if self.match_sounds is None and self._solid_cells and (self.spectator or (self.client.pid is not None and self.client.gameplay)):
            self.match_sounds = MatchSounds(
                self.sound_board, self._solid_cells, self._cube, self.mapdata.capture_points,
                self.client.gameplay or self.cfg["gameplay"], self.client.pid, self.client.team if self.client.pid is not None else None,
            )
        if self.match_sounds is not None:
            me = None
            if self.predictor is not None and self.predictor.active:
                me = (self.predictor.position(), self.predictor.velocity(), self.role.wanted_movement()[4])
            places = {pid: tuple(node.getPos()) for pid, node in self.player_nodes.items()}
            ear = Ear(tuple(self.camera.getPos(self.render)), math.radians(self.yaw), math.radians(self.pitch))
            self.match_sounds.frame(dt, self.render_time, ear, places, me)
        self.sound_board.play_music(music_for(latest))
        self.sound_board.update(dt)

    def _make_grenades(self) -> Grenades:
        model = skin = None
        try:
            model, skin = self.loader.loadModel("models/grenade.glb"), RobotSkin("models/textures/grenade")
        except Exception as e:
            print(f"[init] Could not load the grenade model: {e}. Showing only its light.")
            model = None
        return Grenades(self.render, self.camera, model, skin, {team: self._get_flag_color(team) for team in (TEAM_RED, TEAM_BLUE)})

    def _get_flag_color(self, team: int) -> LColor:
        colors = self.cfg.get("colors", {})
        if team == TEAM_RED:
            r, g, b, a = colors.get("team_red", (1.0, 0.25, 0.25, 1.0))
            return LColor(r, g, b, a)
        if team == TEAM_BLUE:
            r, g, b, a = colors.get("team_blue", (0.25, 0.5, 1.0, 1.0))
            return LColor(r, g, b, a)
        return self._neutral_flag_color

    def _animate_robot_parts(self, pid: int, parts: Dict[str, NodePath], yaw: float, pitch: float, roll: float,
                              p0: Dict[str, Any], p1: Dict[str, Any], s0: Dict[str, Any], s1: Dict[str, Any], a: float,
                              px: float, py: float):
        """Animate model subparts by name according to movement and view.

        Root (player node) already has yaw applied.
        - Base: local heading (H) aligns with velocity direction in world, i.e. H = base_heading_world - yaw.
        - Head: local pitch (P) follows view pitch; local heading stays 0 (inherits root yaw).
        - Shoulder.R: local pitch (P) follows view pitch.
        """
        # Compute velocity direction from snapshots if possible, else from last pos
        vx = vy = 0.0
        if p0 is not None and p1 is not None and (p1 is not p0):
            try:
                vx = float(p1["x"]) - float(p0["x"]) ; vy = float(p1["y"]) - float(p0["y"])
            except Exception:
                vx = vy = 0.0
        if abs(vx) < 1e-5 and abs(vy) < 1e-5:
            prev = self._prev_pos.get(pid)
            if prev is not None:
                vx = px - prev[0]; vy = py - prev[1]
        # Update last pos cache
        self._prev_pos[pid] = (px, py)

        # Determine base heading in world (degrees). If stationary, reuse last or fall back to yaw.
        moving = (vx*vx + vy*vy) > 1e-6
        if moving:
            base_h = math.degrees(math.atan2(vy, vx))  # Panda3D: H=atan2(x, y)
            self._last_base_h[pid] = base_h
        else:
            base_h = self._last_base_h.get(pid, yaw)

        base_np = parts.get("base")
        if base_np is not None:
            try:
                # Convert world heading to local by subtracting root yaw
                local_h = base_h - yaw
                base_np.setHpr(local_h, 0.0, 0.0)
            except Exception:
                pass

        # Head follows yaw (inherited via Body) and pitch directly
        head_np = parts.get("head")
        if head_np is not None:
            try:
                head_np.setHpr(0.0, 0.0, pitch)
            except Exception:
                pass

        # Right arm pitch follows view pitch
        shoulder_r = parts.get("shoulder_r")
        if shoulder_r is not None:
            try:
                shoulder_r.setHpr(0.0, 0.0, pitch)
            except Exception:
                pass

    def _render_flags(self, s0, s1, alpha):
        f0 = {f.get("team"): f for f in (s0.get("flags", []) if s0 else [])}
        f1 = {f.get("team"): f for f in (s1.get("flags", []) if s1 else [])}
        teams = {team for team in set(f0.keys()) | set(f1.keys()) if team is not None}
        carried = {team for team, f in f1.items() if f.get("carried_by") is not None}

        for team in list(self.flag_nodes.keys()):
            if team not in teams:
                np = self.flag_nodes.pop(team, None)
                if np is not None:
                    np.removeNode()

        for team in teams:
            a0 = f0.get(team)
            a1 = f1.get(team) if s1 is not s0 else f0.get(team)
            if a0 is None and a1 is None:
                continue

            if a0 is None:
                x = a1["x"]; y = a1["y"]; z = a1["z"]
            elif a1 is None:
                x = a0["x"]; y = a0["y"]; z = a0["z"]
            else:
                x = (1 - alpha) * a0["x"] + alpha * a1["x"]
                y = (1 - alpha) * a0["y"] + alpha * a1["y"]
                z = (1 - alpha) * a0["z"] + alpha * a1["z"]
            carrier = (a1 or a0).get("carried_by")
            if carrier is not None and carrier == self.client.pid and self.predictor is not None and self.predictor.active:
                x, y, z = self.predictor.position()  # a flag you carry stays with you
                z += FLAG_CARRY_HEIGHT

            root = self.flag_nodes.get(team)
            if root is None:
                root = self.render.attachNewNode(f"flag-{team}")
                self.flags.put_up(root, team, self._get_flag_color(TEAM_RED if self.mapdata.assault else team))
                self.flag_nodes[team] = root

            root.setPos(x, y, z)
            self.flags.wave(team, (x, y, z), ClockObject.getGlobalClock().getDt())
            # After a capture it is away for a while, and while another is carried it is locked. Then it shows as a ghost.
            away = float((a1 or a0).get("back_in", 0.0)) > 0.0 or (bool(carried) and team not in carried)
            root.setTransparency(TransparencyAttrib.MAlpha if away else TransparencyAttrib.MNone)
            root.setAlphaScale(0.18 if away else 1.0)

    def _update_spectator_controls(self, dt: float) -> None:
        if self.spec_pos is None:
            self.spec_pos = Vec3(self.camera.getPos())
        speed = 12.0
        if "shift" in self.keys:
            speed *= 2.0
        yaw_rad = math.radians(self.yaw)
        forward = Vec3(-math.sin(yaw_rad), math.cos(yaw_rad), 0.0)
        if forward.lengthSquared() > 0:
            forward.normalize()
        right = Vec3(forward.getY(), -forward.getX(), 0.0)
        if right.lengthSquared() > 0:
            right.normalize()
        move = Vec3(0, 0, 0)
        if "w" in self.keys:
            move += forward
        if "s" in self.keys:
            move -= forward
        if "a" in self.keys:
            move -= right
        if "d" in self.keys:
            move += right
        if move.lengthSquared() > 0:
            move.normalize()
        move *= speed * dt
        vertical = 0.0
        if "space" in self.keys:
            vertical += speed * dt
        if "control" in self.keys:
            vertical -= speed * dt
        self.spec_pos += move
        self.spec_pos.z = max(1.0, self.spec_pos.z + vertical)
        self.camera.setPos(self.spec_pos)

    def _watch_a_teammate(self, me: Dict[str, Any], latest: Dict[str, Any]) -> None:
        """Look over a teammate's shoulder while out of a round. The fire button moves on to the next."""
        pressed = self.mouseWatcherNode.is_button_down(MouseButton.one())
        pid = self.watching.update(time.time(), me, latest.get("players", []), pressed) if latest.get("rounds") else None
        node = self.player_nodes.get(pid)
        if node is not None:
            at = node.getPos(self.render)
            self.camera.setPos(*camera_behind((at.x, at.y, at.z), self.yaw, self.pitch, self._solid_cells, self._cube))

    def _clip_to_obstacles(self, x, y, z, radius=0.38, epsilon=0.02):
        """
        Keep (x,y) out of any block AABB that intersects height z by pushing it
        to the nearest boundary of the 'inflated' rectangle (inflated by radius).
        Iterates a couple passes to resolve corner overlaps.
        """
        changed = True
        iters = 0
        blocks = getattr(self.mapdata, "blocks", [])
        while changed and iters < 4:
            changed = False
            iters += 1
            for b in blocks:
                cx, cy, cz = b.pos
                sx, sy, sz = b.size
                hx = sx * 0.5 + radius
                hy = sy * 0.5 + radius
                hz = sz * 0.5
                # Only blocks that overlap the camera height matter
                if not (cz - hz <= z <= cz + hz):
                    continue
                dx = x - cx
                dy = y - cy
                if abs(dx) <= hx and abs(dy) <= hy:
                    # Inside -> push out along least-penetration axis
                    push_x = (hx - abs(dx)) + epsilon
                    push_y = (hy - abs(dy)) + epsilon
                    if push_x < push_y:
                        x = cx + (hx if dx >= 0 else -hx)
                        x += (epsilon if dx >= 0 else -epsilon)
                    else:
                        y = cy + (hy if dy >= 0 else -hy)
                        y += (epsilon if dy >= 0 else -epsilon)
                    changed = True
        return x, y

    # --- Per-frame update -------------------------------------------------

    # legacy helpers replaced by HudFeed

    def update_task(self, task):
        if self.server_is_back:
            self.taskMgr.stop()  # ends run(), so that main() can go on
            return task.cont
        if self.notice_text.getText() != self.notice:
            self.notice_text.setText(self.notice)
        # Update camera orientation based on relative mouse input
        dx = dy = 0.0
        if (
            self.mouse_locked
            and self.win is not None
            and getattr(self, "mouseWatcherNode", None) is not None
        ):
            try:
                dx, dy = self.poll_mouse()
            except Exception:
                dx = dy = 0.0

        if dx or dy:
            self.yaw = (self.yaw - dx) % 360.0
            pitch_delta = -dy if self._invert_y else dy
            self.pitch = max(-89.0, min(89.0, self.pitch + pitch_delta))

        # Apply latest orientation to the active camera every frame
        try:
            self.camera.setHpr(self.yaw, self.pitch, 0.0)
        except Exception:
            pass

        # advance smoothed render_time toward latest snapshot time
        target = self.latest_server_time - self.interp_delay + self.interp_predict
        dt = ClockObject.getGlobalClock().getDt()
        # If we're far behind (e.g., after joining or a hiccup), snap to target
        if self.render_time == 0.0 or (target - self.render_time) > 0.5:
            self.render_time = target
        else:
            self.render_time = min(target, self.render_time + dt)
        self._predict_movement(dt)
        # === Interpolate and render ===
        s0, s1, a = self._get_interp_pair()

        present = set()
        my_pid = self.client.pid

        def _players_by_pid(state):
            return {p["pid"]: p for p in state.get("players", [])} if state else {}

        d0 = _players_by_pid(s0)
        d1 = _players_by_pid(s1)

        union_pids = set(d0.keys()) | set(d1.keys())

        # Create/update nodes
        for pid in union_pids:
            # Do not render the local player's own model
            if my_pid is not None and pid == my_pid:
                continue
            p0 = d0.get(pid)
            p1 = d1.get(pid) if s1 is not s0 else d0.get(pid)

            if p0 is None and p1 is None:
                continue

            if p0 is None:
                # Only in later snapshot
                px, py, pz = p1["x"], p1["y"], p1["z"]
                roll = p1["roll"]
                pitch = p1["pitch"]
                yaw = p1["yaw"]
            elif p1 is None:
                # Only in earlier snapshot
                px, py, pz = p0["x"], p0["y"], p0["z"]
                roll = p0["roll"]
                pitch = p0["pitch"]
                yaw = p0["yaw"]
            elif teleported(p0, p1):
                px, py, pz = p1["x"], p1["y"], p1["z"]
                roll, pitch, yaw = p1["roll"], p1["pitch"], p1["yaw"]
            else:
                # Interpolate positions & yaw
                px = (1 - a) * p0["x"] + a * p1["x"]
                py = (1 - a) * p0["y"] + a * p1["y"]
                pz = (1 - a) * p0["z"] + a * p1["z"]
                roll = _angle_lerp_deg(p0["roll"], p1["roll"], a)
                pitch = _angle_lerp_deg(p0["pitch"], p1["pitch"], a)
                yaw = _angle_lerp_deg(p0["yaw"], p1["yaw"], a)

            # Ensure a node exists
            node = self.player_nodes.get(pid)
            if node is None:
                # Create a container so we can drop in the robot model (or fallback box)
                node = self.render.attachNewNode(f"player-{pid}")
                pr = float(self.cfg.get("gameplay", {}).get("player_radius", 0.5))
                ph = float(self.cfg.get("gameplay", {}).get("player_height", 2.0))
                team = (p1 or p0)["team"]
                col = (1.0, 0.5, 0.1, 1) if team == TEAM_RED else (0.1, 0.5, 1.0, 1)

                if self.robot_template is not None:
                    try:
                        model = self.robot_template.copyTo(node)
                        # No rotation or scaling; just shift Z so the model's center aligns with the node origin.
                        # With origin at floor center, offset by -half height.
                        if self._robot_bounds is not None:
                            min_v, max_v = self._robot_bounds
                            cz = 0.5 * (min_v.z + max_v.z)
                            if abs(cz) > 1e-6:
                                model.setZ(-cz)
                        else:
                            # Fallback: use configured player height to approximate half-height offset
                            model.setZ(-0.5 * ph)
                        # Apply team tint to specific materials on the copied model
                        try:
                            self.robot_skin.apply(model, self._get_flag_color(team))
                        except Exception as e:
                            print(f"[players] tinting materials failed: {e}")
                        # Cache references to articulated parts by name for later animation
                        def _part(np, name):
                            try:
                                p = np.find(f"**/{name}")
                                return None if p.isEmpty() else p
                            except Exception:
                                return None
                        parts = {
                            "root": node,
                            "model": model,
                            "base": _part(model, "Base"),
                            "body": _part(model, "Body"),
                            "head": _part(model, "Head"),
                            "shoulder_r": _part(model, "Shoulder.R"),
                            "blaster": _part(model, "Blaster"),
                        }
                        parts["muzzle"] = parts["blaster"]
                        self.robot_parts[pid] = parts
                    except Exception as e:
                        print(f"[players] Robot copy failed: {e}. Using box fallback.")
                        model = None
                else:
                    model = None

                if model is None:
                    # Fallback simple box scaled to radius/height
                    box = self.loader.loadModel("models/box.egg")
                    box.setScale(2.0 * pr, 2.0 * pr, ph)
                    # Center about origin (box.egg is unit cube at +/-0.5, so this keeps origin centered already)
                    box.reparentTo(node)

                # For the fallback box, tint the whole node so it's readable
                if model is None:
                    node.setColor(*col)

                self.player_nodes[pid] = node

                # attach cosmetics (headgear, nameplate, teammate caret)
                name = (p1 or p0).get("name", f"PID{pid}")
                self.cosmetics.attach(pid, node, name, team, (p1 or p0).get("hat"))

            node.setPos(px, py, pz)
            # Animate articulated parts if present; else rotate whole node
            parts = self.robot_parts.get(pid)
            if parts and any(parts.get(k) for k in ("base","body","head","shoulder_r")):
                # Rotate the whole robot to match view yaw (root yaw)
                node.setHpr(yaw, 0.0, 0.0)
                self._animate_robot_parts(pid, parts, yaw, pitch, roll, p0, p1, s0, s1, a, px, py)
            else:
                node.setHpr(yaw, pitch, roll)

            has = known((p1 or p0).get("blaster"))
            if parts and parts.get("blaster") is not None and parts.get("has") != has and self.blaster_models is not None:
                parts["has"], parts["muzzle"] = has, self.blaster_models.fit(parts["blaster"], has, self._get_flag_color((p1 or p0)["team"]))

            alive_state = bool(((p1 or p0) or {}).get("alive", True))
            if not alive_state:
                node.setRenderModeWireframe()
            else:
                node.setRenderModeFilled()

            present.add(pid)

        # Remove nodes for players no longer present
        for pid in list(self.player_nodes.keys()):
            if pid not in present:
                # remove cosmetics first to avoid orphaned overlays
                if hasattr(self, "cosmetics"):
                    self.cosmetics.detach(pid)
                self.player_nodes[pid].removeNode()
                del self.player_nodes[pid]
                # clear part caches
                if pid in self.robot_parts:
                    del self.robot_parts[pid]
                if pid in self._prev_pos:
                    del self._prev_pos[pid]
                if pid in self._last_base_h:
                    del self._last_base_h[pid]

        # --- Grenades ---
        latest = s1 or s0
        if latest:
            self.grenades.update(
                self.render_time, dt, s0 or latest, latest, a,
                lambda kind: float(gadgets.rules_for(self.client.gameplay or self.cfg["gameplay"], kind).get("grenade_fuse", 3.0)),
                lambda at: distance_to_wall(self._solid_cells, self._cube, at, (0.0, 0.0, -1.0), 6.0) if self._solid_cells else None,
            )

        if latest:
            self.arena_props.update(time.time(), latest)
            self.smokes.update(latest, dt)
            self.sensors.update(latest, self.render_time)
            for e in latest.get("explosions", []):
                if e.get("id") in self._seen_explosions:
                    continue
                self._seen_explosions = {*sorted(self._seen_explosions)[-20:], e.get("id")}  # each is in many updates
                reach = float(self.cfg.get("gameplay", {}).get("grenade_radius", 5.0))
                self.blasts.append(Blast(self.render, (e.get("x", 0.0), e.get("y", 0.0), e.get("z", 0.0)), reach, self.render_time, make_glow))
        self.blasts = [b for b in self.blasts if b.update(self.render_time)]

        # Smooth camera **position** using our interpolated "me" (orientation from live mouse)
        if my_pid is not None:
            me0 = d0.get(my_pid)
            me1 = d1.get(my_pid) if s1 is not s0 else d0.get(my_pid)
            if me0 or me1:
                # Interpolated position for local player
                if me0 is None:
                    px, py, pz = me1["x"], me1["y"], me1["z"]
                elif me1 is None:
                    px, py, pz = me0["x"], me0["y"], me0["z"]
                elif teleported(me0, me1):
                    px, py, pz = me1["x"], me1["y"], me1["z"]
                else:
                    px = (1 - a) * me0["x"] + a * me1["x"]
                    py = (1 - a) * me0["y"] + a * me1["y"]
                    pz = (1 - a) * me0["z"] + a * me1["z"]
                px, py, pz = self._own_position((px, py, pz), dt)
                cx, cy, cz = px, py, pz

                # Place camera near head height
                ph = float(self.cfg.get("gameplay", {}).get("player_height", 2.0))
                cz = cz + 0.30 * ph  # ~eye height

                # === NEW: obstacle-aware camera clipping so we can't see inside blocks ===
                # Prefer configured radius if present; fallback to ~player capsule radius.
                try:
                    radius = float(self.cfg.get("gameplay", {}).get("player_radius", 0.5))
                except Exception:
                    radius = 0.5
                cx, cy = self._clip_to_obstacles(cx, cy, cz, radius=radius, epsilon=0.02)

                self.camera.setPos(cx, cy, cz)
                self._watch_a_teammate(me1 or me0, latest)

                if self.blaster_view is not None:
                    if (me1 or me0).get("alive", True):
                        team = self.local_team if self.local_team is not None else self.client.team
                        self.blaster_view.paint(self._get_flag_color(team), self.blaster)
                        self.blaster_view.update(
                            dt, self.yaw, self.pitch, self.predictor.velocity() if self.predictor is not None else (0.0, 0.0, 0.0)
                        )
                    else:
                        self.blaster_view.hide()

        # draw recent beams from the current snapshots
        self._render_beams(dt)
        # draw flags (neutral/team)
        self._render_flags(s0, s1, a)

        # update cosmetics (distance fade + billboards)
        if hasattr(self, "cosmetics"):
            self.cosmetics.update()

        # --- Killfeed ingest & prune ---
        latest = s1 or s0
        if latest:
            # map pid -> team for coloring names
            pid_team = {p.get("pid"): p.get("team") for p in latest.get("players", [])}

            feed = latest.get("killfeed", [])
            for ev in feed:
                key = (int(float(ev.get("t", 0.0)) * 1000), ev.get("attacker"), ev.get("victim"))
                if key in self._kill_seen:
                    continue
                self._kill_seen.add(key)
                cause = ev.get('cause')
                att = ev.get('attacker_name','?')
                vic = ev.get('victim_name','?')
                att_t = pid_team.get(ev.get('attacker'))
                vic_t = pid_team.get(ev.get('victim'))
                if cause == 'grenade':
                    parts = [(att, att_t), " [grenade] ", (vic, vic_t)]
                elif cause == 'fall':
                    parts = [(vic, vic_t), " fell off the arena"]
                else:
                    parts = [(att, att_t), " eliminated ", (vic, vic_t)]
                # normalize to (text, team) tuples and add
                norm = [(p, None) if isinstance(p, str) else p for p in parts]
                self.kill_feed.add_parts(norm)

            # Message feed
            msgs = latest.get("messages", [])
            for ev in msgs:
                key = (int(float(ev.get("t", 0.0)) * 1000), ev.get("actor"), ev.get("event"))
                if key in self._msg_seen:
                    continue
                self._msg_seen.add(key)
                name = ev.get('actor_name', '?')
                team = pid_team.get(ev.get('actor'))
                evt = ev.get('event')
                if evt == 'pickup':
                    parts = [(name, team), " picked up the flag"]
                elif evt == 'drop':
                    parts = [(name, team), " dropped the flag"]
                elif evt == 'capture':
                    parts = [(name, team), " captured the flag!"]
                elif evt == 'flag_back':
                    parts = ["The flag is back"]
                elif evt == 'match_start':
                    parts = ["New match started"]
                elif evt == 'round_start':
                    parts = [f"Round {ev.get('round')}: go!"]
                elif evt == 'capturing':
                    parts = [(name, team), f" is on point {POINT_NAMES[ev.get('point') or 0]}!"]
                elif evt in ('round_win', 'round_draw'):
                    continue  # the banner says so
                else:
                    parts = [(name, team), f" {evt}"]
                norm = [(p, None) if isinstance(p, str) else p for p in parts]
                self.msg_feed.add_parts(norm)

        self._update_round_hud(latest)
        self._update_match_banner(latest)
        if latest:
            me = next((p for p in latest["players"] if p["pid"] == my_pid), None)
            playing = me is not None and me.get("alive", False)
            at = self.camera.getPos(self.render)
            watched = next((p for p in latest["players"] if p["pid"] == self.watching.pid), None)
            x, y = (watched["x"], watched["y"]) if watched is not None and not playing else (at.x, at.y)
            self.mini_map.update(latest, self.local_team, my_pid if playing else self.watching.pid, (x, y, self.yaw), playing)

        # expire old killfeed entries (no fade, simple TTL)
        nowt = time.time()
        # Prune feeds
        self.kill_feed.prune(nowt)
        self.msg_feed.prune(nowt)

        if latest and my_pid is not None:
            me_latest = next((p for p in latest.get("players", [] ) if p["pid"] == my_pid), None)
            if me_latest:
                self._show_hits(me_latest)
                self._show_blasters(me_latest, latest.get("rounds") or {})
                self.shots_left = int(me_latest.get("shots", self.shots_left))
                if self._own_ammo is not None:
                    # Leave out shots the server has yet to hear about, or they could be fired twice.
                    done, left = self._own_ammo
                    self.shots_left = max(0, left - (self.role.last_shot - done))
                ready, wait = int(me_latest.get("grenades", 0)), float(me_latest.get("grenade_in", 0.0))
                name = gadgets.ABOUT.get(me_latest.get("gadget"), gadgets.ABOUT[gadgets.USUAL])[0].upper()
                self.grenade_text.setText(name if ready == 1 else f"{name} {ready}" if ready else f"{name} IN {math.ceil(wait)}")
                self.grenade_text.setFg((1.0, 1.0, 1.0, 1.0) if ready else (1.0, 1.0, 1.0, 0.45))
                reload_left = float(me_latest.get("reload", 0.0))
                if reload_left > 0:
                    self.reload_end = self.render_time + reload_left
                if self.render_time >= self.reload_end and self.shots_left == 0:
                    self.shots_left = int(self.blaster_rules().get("shots_per_mag", 20))

        if "tab" in self.keys:
            self.scoreboard.show()
            self.scoreboard.update(self.client.state)
        else:
            self.scoreboard.hide()

        # === Build & send inputs handled by role ===
        fire_pressed = False
        mouse_watcher = getattr(self, "mouseWatcherNode", None)
        if mouse_watcher is not None:
            try:
                fire_pressed = mouse_watcher.is_button_down(MouseButton.one())
            except Exception:
                fire_pressed = False
        reloading_now = self.render_time < self.reload_end

        # Update edge trackers for next frame
        self.prev_fire_pressed = fire_pressed
        self.was_reloading = reloading_now

        # Update debug netgraph overlay

        data = self.role.update_post_render(dt, latest)
        if data and self.client.writer:
            self.net_runner.run_coro(self.client.send_input(data))
        self._listen(dt, latest)

        if self._netgraph_enabled and self._netgraph is not None:
            try:
                ping = 0
                if self.client and self.client.state and self.client.pid is not None:
                    me = next((p for p in self.client.state.get("players", []) if p.get("pid") == self.client.pid), None)
                    ping = int(me.get("ping", 0)) if me else 0
                snaps = len(self.snapshots)
                self._netgraph.setText(f"ping: {ping} ms\nsnaps: {snaps}\nrt: {self.render_time:.2f}")
            except Exception:
                pass

        self._update_bot_debug_overlay()

        if self.chunk_manager is not None:
            try:
                focus = self.camera.getPos(self.render)
                self.chunk_manager.update((focus.x, focus.y, focus.z))
            except Exception:
                pass
        return task.cont

    def _initiate_connection(self, host: str, port: int, *, skip_last: bool = False) -> None:
        """Try to connect and optionally fall back to LAN discovery when the cache fails."""
        future = self.net_runner.run_coro(self.client.connect(host, port))

        def _after_connect(fut: asyncio.Future):
            try:
                fut.result()
            except Exception as e:
                print(f"[net] connect failed: {e}")
                if not self.manual_host and not skip_last:
                    _forget_last_server_state()
                    alt_host, alt_port = pick_server(self.settings or {}, self.cfg, skip_last=True)
                    if alt_host and alt_port and (alt_host != host or alt_port != port):
                        print(f"[net] retrying via LAN discovery: {alt_host}:{alt_port}")
                        self.host, self.port = alt_host, alt_port
                        self._initiate_connection(alt_host, alt_port, skip_last=True)
                        return
                if isinstance(e, Refused):
                    self.notice = str(e)
                else:
                    self.net_runner.run_coro(self._look_for_next_match("Cannot reach the server. Trying again..."))
                return

            self.host, self.port = host, port
            self.role.on_connected({"pid": self.client.pid, "team": self.client.team})
            if self._bot_debug_enabled:
                self.net_runner.run_coro(self.client.ask_for_bot_debug(True))
            receiving = self.net_runner.run_coro(self.client.recv_state_loop(self.on_state))
            receiving.add_done_callback(lambda _: self.net_runner.run_coro(self._look_for_next_match()))

        future.add_done_callback(_after_connect)

    async def _look_for_next_match(self, notice: str = "Waiting for the server...") -> None:
        """Wait for the server to come back after it hung up. It does so to go on to another arena."""
        self.notice = notice
        while True:
            await asyncio.sleep(0.5)
            arena, _ = await asyncio.to_thread(arena_from_server, self.host, self.port)
            if arena:
                self.server_is_back = True
                return


STATE_FILE = os.path.join("configs", "client_state.json")


def from_state(name: str, default: Any) -> Any:
    """Return something the client remembered."""
    return _load_client_state(STATE_FILE).get(name, default)


def keep_in_state(name: str, value: Any) -> None:
    """Remember something for the next time."""
    _save_client_state(STATE_FILE, {**_load_client_state(STATE_FILE), name: value})


def _load_client_state(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_client_state(path: str, state: Dict[str, Any]):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f"[settings] failed to save client state: {e}")


def run_server_browser(cfg: Dict[str, Any], settings: Dict[str, Any], default_port: int, state: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    """Let the player choose a server. Remembers their name and join codes in ``state``. Returns None if they would rather not play."""
    codes = state.get("join_codes")
    browser = ServerBrowserApp(cfg, settings, default_port=default_port, known_path=KNOWN_SERVERS_FILE, name=name, codes=codes if isinstance(codes, dict) else {})
    try:
        browser.run()
    finally:
        try:
            browser.cleanup()
        except Exception:
            pass
        try:
            browser.destroy()
        except Exception:
            pass
    if browser.cancelled:
        return None
    state["join_codes"] = browser.codes
    if browser.name:
        state["name"] = browser.name
    return browser.selected_server


def pick_server(settings: Dict[str, Any], shared_cfg: Dict[str, Any], skip_last: bool = False):
    net = settings.get("network", {}) if settings else {}
    srv = net.get("server", {})
    host = srv.get("host")
    port = int(srv.get("port", shared_cfg.get("server", {}).get("port", 50007)))
    disc = net.get("discovery", {})
    discovery_enabled = bool(disc.get("enabled", True))
    prefs = settings.get("server_prefs", {}) if settings else {}

    # If host is explicit (not "auto"), use it directly
    if host and isinstance(host, str) and host != "auto":
        return host, port

    # If remember_last_server is enabled and we have one saved, use it
    if (not skip_last) and bool(prefs.get("remember_last_server", True)):
        state = _load_client_state(os.path.join("configs", "client_state.json"))
        last = state.get("last_server")
        if last and isinstance(last, dict) and last.get("host") and last.get("port"):
            return last.get("host"), int(last.get("port"))

    if not discovery_enabled:
        return None, None

    # Otherwise, discover on LAN with preferences and optional retry
    lan_port = int(shared_cfg.get("server", {}).get("lan_discovery_port", 50000))
    preferred = disc.get("preferred_server_names", []) or []
    retry_ms = int(disc.get("retry_ms", 1000))
    timeout_s = max(0.2, retry_ms / 1000.0)

    loop = asyncio.get_event_loop()
    tried = 0
    while True:
        servers = loop.run_until_complete(lan_discovery_broadcast(lan_port, timeout=timeout_s))
        pick = None
        if servers:
            # Choose by preference list order first
            if preferred:
                for pref in preferred:
                    for s in servers:
                        if str(s.get("name", "")) == str(pref):
                            pick = s
                            break
                    if pick is not None:
                        break
            # Fallback: first
            if pick is None:
                pick = servers[0]
        if pick is not None:
            return pick.get("addr"), int(pick.get("tcp_port", port))
        tried += 1
        # If auto-join is disabled, stop after first attempt
        if not bool(prefs.get("auto_join_on_match", True)):
            break
        print("[discovery] no servers yet; retrying...")
        time.sleep(timeout_s)
    return None, None


def _forget_last_server_state(path: str | None = None) -> bool:
    """Remove the cached last_server entry so subsequent runs can rediscover."""
    if path is None:
        path = os.path.join("configs", "client_state.json")
    try:
        state = _load_client_state(path)
        if "last_server" in state:
            state.pop("last_server", None)
            _save_client_state(path, state)
            return True
    except Exception:
        pass
    return False


GO_ON = 75  # exit code of a match after which there is another
NEXT_SERVER = "LASERTAG_NEXT_SERVER"  # environment variable with the file to write in where that is


def main() -> None:
    """Play match after match, each in a process of its own: what an arena takes in memory is only sure to be freed that way."""
    if NEXT_SERVER in os.environ:
        play()
        return
    where: List[str] = []
    with tempfile.TemporaryDirectory(prefix="lasertag-") as folder:
        note = Path(folder) / "server.json"
        while True:
            match = subprocess.Popen([sys.executable, *sys.orig_argv[1:], *where], env={**os.environ, NEXT_SERVER: str(note)})
            while True:
                try:
                    code = match.wait()
                    break
                except KeyboardInterrupt:
                    pass  # the match hears it too, and ends
            if code != GO_ON:
                break
            server = json.loads(note.read_text(encoding="utf-8"))
            where = ["--host", server["host"], "--port", str(server["port"])]
    sys.exit(code)


def play() -> None:
    """Choose a server and play one match on it."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/defaults.json")
    ap.add_argument("--settings", default="configs/client_settings.json")
    ap.add_argument("--name", default=None)
    ap.add_argument("--host", default=None, help="Server host; omit to auto-discover on LAN")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--code", default=None, help="Join code, if the server asks for one")
    ap.add_argument("--spectator", action="store_true", help="Join without spawning and free-fly the camera")
    ap.add_argument(
        "--interp_delay",
        type=float,
        default=0.10,
        help="Seconds of render-time interpolation delay buffer (e.g., 0.10 = 100 ms)",
    )
    ap.add_argument(
        "--interp_predict",
        type=float,
        default=0.0,
        help="Seconds of render-time prediction/extrapolation",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    settings = load_settings(args.settings)
    state_file = os.path.join("configs", "client_state.json")
    state = _load_client_state(state_file)

    # Apply PRC (window, vsync, audio device) before engine init
    apply_prc_from_settings(settings)

    # Name and team preference
    prof = settings.get("profile", {}) if settings else {}
    profile_name = args.name or state.get("name") or prof.get("name", "Player")
    team_pref = str(prof.get("team_preference", "auto")) if prof else "auto"

    # Choose server
    host, port = args.host, args.port
    default_port = int(cfg.get("server", {}).get("port", 50007))
    selection = None
    if host is None or host == "":
        try:
            selection = run_server_browser(cfg, settings, default_port, state, profile_name)
            if selection is None:
                return  # they closed the window
        except Exception as e:
            print(f"[browser] failed to open server browser: {e}")
        if selection:
            profile_name = args.name or state.get("name") or profile_name
            host = selection.get("host") or host
            sel_port = selection.get("port")
            if sel_port is not None:
                try:
                    port = int(sel_port)
                except Exception:
                    port = sel_port
    if host is None or host == "":
        host2, port2 = pick_server(settings, cfg)
        host = host2 or host
        port = port2 or port
        if not host:
            print("No server available. Provide --host/--port or enable discovery.")
            sys.exit(1)
    if not port:
        port = default_port

    manual_host_flag = (args.host is not None and args.host != "")
    if selection and selection.get("manual"):
        manual_host_flag = True

    # Interp delay: CLI overrides settings; only use settings if CLI default used
    if args.interp_delay == 0.10:
        try:
            args.interp_delay = float(settings.get("network", {}).get("interp_delay", args.interp_delay))
        except Exception:
            pass

    code = args.code or (state.get("join_codes") or {}).get(f"{host}:{port}")
    if code:
        settings.setdefault("network", {})["join_code"] = code

    # Remember the name, the codes and the last server
    if bool((settings.get("server_prefs") or {}).get("remember_last_server", True)):
        state["last_server"] = {"host": host, "port": int(port)}
    _save_client_state(state_file, state)

    arena, theme = arena_from_server(host, port)
    if arena:
        cfg.setdefault("map", {})["file"] = arena
    if theme:
        cfg["theme"] = theme
    app = GameApp(
        cfg,
        host=host,
        port=port,
        name=profile_name,
        interp_delay=args.interp_delay,
        interp_predict=args.interp_predict,
        settings=settings,
        team_pref=team_pref,
        manual_host=manual_host_flag,
        spectator=args.spectator,
    )
    _limit_frames(app, settings)
    app.run()
    if app.server_is_back:
        Path(os.environ[NEXT_SERVER]).write_text(json.dumps({"host": app.host, "port": app.port}), encoding="utf-8")
        sys.exit(GO_ON)


def _limit_frames(app: GameApp, settings: Optional[Dict[str, Any]]) -> None:
    """Apply the frame rate settings."""
    try:
        vid = settings.get("video", {}) if settings else {}
        if bool(vid.get("show_fps", False)):
            app.setFrameRateMeter(True)
        fps = float(vid.get("max_fps", 0))
        if fps > 0:
            clock = ClockObject.getGlobalClock()
            clock.setMode(ClockObject.MLimited)
            clock.setFrameRate(fps)
    except Exception:
        pass


if __name__ == "__main__":
    main()
