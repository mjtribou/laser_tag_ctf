"""Shots are checked against what the shooter saw, however slow the connection."""
import json
import math
from types import SimpleNamespace

import pytest

from game.constants import TEAM_BLUE, TEAM_RED
from game.rewind import SentUpdates

ACCURATE = {"base_spread_deg": 0.0, "spread_move_factor": 0.0, "recoil_per_shot_deg": 0.0}
EYES = 0.3 * 1.8


class Shooter:
    """Sees the game through a slow connection, using the real client's own code to decide what is where."""

    BUFFER = 0.1

    def __init__(self, server, clock, pid, there, back):
        self.server, self.clock, self.pid, self.there, self.back = server, clock, pid, there, back
        self.coming, self.going, self.beams = [], [], []
        self.screen = SimpleNamespace(snapshots=[], snap_times=[], render_time=0.0)
        self.next_update = clock.t

    def between_ticks(self):
        self.beams += [b for b in self.server.recent_beams if b not in self.beams]
        if self.clock.t >= self.next_update:
            self.next_update += 1 / 30
            self.coming.append((self.clock.t + self.back, json.dumps(self.server.build_snapshot())))
        while self.coming and self.coming[0][0] <= self.clock.t:
            update = json.loads(self.coming.pop(0)[1])
            self.screen.snapshots.append(update)
            self.screen.snap_times.append(update["time"])
        while self.going and self.going[0][0] <= self.clock.t:
            self.server.apply_client_input(self.pid, self.going.pop(0)[1])

    def sees(self, pid):
        from client import GameApp, teleported

        self.screen.render_time = self.screen.snap_times[-1] - self.BUFFER
        before, after, share = GameApp._get_interp_pair(self.screen)
        a, b = (next(p for p in s["players"] if p["pid"] == pid) for s in (before, after))
        if teleported(a, b):
            a = b
        return [(1 - share) * a[k] + share * b[k] for k in "xyz"]

    def fire_at(self, spot):
        me = self.server.gs.players[self.pid]
        dx, dy, dz = spot[0] - me.x, spot[1] - me.y, spot[2] - me.z - EYES
        aim = {"yaw": math.degrees(math.atan2(-dx, dy)), "pitch": math.degrees(math.atan2(dz, math.hypot(dx, dy)))}
        self.going.append((self.clock.t + self.there, {**aim, "fire": True, "fire_t": self.screen.render_time}))


@pytest.fixture
def range_(make_server, run_ticks, clock, tmp_path):
    """A shooter at one end of an open floor, and a target running across it 20 m away."""

    def _make(there=0.05, back=0.05, **changes):
        data = {
            "bounds": [80, 60], "red_base": [-35, 0, 0], "blue_base": [35, 0, 0], "neutral_flag_stand": [0, 28, 0],
            "blocks": [{"pos": [0, 0, -0.5], "size": [80, 60, 1]}], **changes,
        }
        path = tmp_path / "range.json"
        path.write_text(json.dumps(data))
        server = make_server(map_file=str(path), gameplay=ACCURATE, server={"respawn_seconds": 1.0})
        a, b = server.add_player("A", team=TEAM_RED), server.add_player("B", team=TEAM_BLUE)
        server.move_player(a, 0.0, -20.0, 0.95)
        server.move_player(b, -20.0, 0.0, 0.95)
        server.inputs[b] = {"yaw": -90.0, "mz": 1.0}
        shooter = Shooter(server, clock, a, there, back)
        run_ticks(server, 2.0, shooter.between_ticks)
        return server, shooter, server.gs.players[b]

    return _make


@pytest.mark.parametrize("there, back", [(0.0, 0.0), (0.02, 0.03), (0.05, 0.05), (0.12, 0.12)])
def test_aiming_straight_at_a_runner_hits(range_, run_ticks, there, back):
    server, shooter, target = range_(there, back)
    seen = shooter.sees(target.pid)
    assert target.x - seen[0] > 0.5  # really is somewhere else by now
    # Just inside the edge, so that being a little out would miss.
    shooter.fire_at((seen[0] - 0.3, seen[1], seen[2]))
    run_ticks(server, there + 0.1, shooter.between_ticks)
    assert not target.alive
    beam = shooter.beams[-1]
    # It stops at the front of the body, on a straight line to the spot aimed at.
    assert beam["ey"] == pytest.approx(-0.4, abs=0.15)
    assert beam["ex"] == pytest.approx((seen[0] - 0.3) * (beam["ey"] + 20.0) / 20.0, abs=0.01)


def test_aiming_ahead_of_a_runner_now_misses(range_, run_ticks):
    server, shooter, target = range_()
    seen = shooter.sees(target.pid)
    shooter.fire_at((seen[0] + 1.75, seen[1], seen[2]))  # where they really are when it arrives
    run_ticks(server, 0.2, shooter.between_ticks)
    assert target.alive and shooter.beams


def test_there_is_a_limit_to_looking_back(range_, run_ticks):
    server, shooter, target = range_(there=0.5, back=0.3)
    shooter.fire_at(shooter.sees(target.pid))
    run_ticks(server, 0.7, shooter.between_ticks)
    assert target.alive and shooter.beams


def test_walls_still_stop_shots(range_, run_ticks):
    server, shooter, target = range_(
        blocks=[{"pos": [0, 0, -0.5], "size": [80, 60, 1]}, {"pos": [0, -10, 2], "size": [80, 2, 4]}]
    )
    shooter.fire_at(shooter.sees(target.pid))
    run_ticks(server, 0.2, shooter.between_ticks)
    assert target.alive and shooter.beams[-1]["ey"] == pytest.approx(-11.0, abs=0.05)


def test_the_ragdoll_is_hit_where_it_is_now(range_, run_ticks, monkeypatch):
    server, shooter, target = range_()
    hits = []
    original = server._handle_player_death
    monkeypatch.setattr(
        server, "_handle_player_death",
        lambda pid, **how: (hits.append(math.dist(how["hit_point"], (target.x, target.y, target.z))), original(pid, **how)),
    )
    shooter.fire_at(shooter.sees(target.pid))
    run_ticks(server, 0.2, shooter.between_ticks)
    assert hits and hits[0] < 1.0


def test_bots_shoot_at_where_players_are_now(range_, run_ticks):
    server, shooter, target = range_()
    me = server.gs.players[shooter.pid]
    yaw = math.degrees(math.atan2(-(target.x - me.x), target.y - me.y))
    server.inputs[shooter.pid] = {"yaw": yaw, "pitch": math.degrees(math.atan2(-EYES, 20.0)), "fire": True}
    run_ticks(server, 0.02)
    assert not target.alive


def _player(x, alive=True, pid=1):
    return {"pid": pid, "x": x, "y": 0.0, "z": 0.0, "alive": alive}


def test_what_was_shown_between_updates():
    sent = SentUpdates()
    assert sent.shown_at(9.0, 10.0) is None  # nothing sent, so use where everyone is now
    sent.add(10.0, [_player(0.0), _player(5.0, pid=2), _player(0.0, pid=3), _player(0.0, alive=False, pid=4)])
    sent.add(10.1, [_player(1.0), _player(50.0, pid=2), _player(0.5, alive=False, pid=3), _player(9.0, pid=4), _player(7.0, pid=5)])
    shown = sent.shown_at(10.05, 10.2)
    assert shown[1][0] == pytest.approx(0.5)
    assert shown[2][0] == 50.0  # through a portal, not halfway across the arena
    assert 3 not in shown and 4 not in shown  # going out, or just coming back in
    assert shown[5][0] == 7.0
    assert sent.shown_at(10.15, 10.2) is None
    assert sent.shown_at(-5.0, 10.2)[1][0] == 0.0


def test_only_recent_updates_are_kept():
    sent = SentUpdates()
    for i in range(1000):
        sent.add(i / 30, [_player(float(i % 3))])
    assert len(sent._updates) < 20
    assert sent._updates[0][0] <= 999 / 30 - sent.LIMIT
