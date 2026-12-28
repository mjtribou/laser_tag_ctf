"""A client that predicts its own movement must agree with the server, however bad the connection."""
import json
import math
import random

import pytest

from conftest import ROOT, TICK_DT
from game.arena_features import ArenaFeatures
from game.constants import TEAM_RED
from game.ecs import PlayerInput
from game.player_movement import PlayerMover
from game.prediction import JUMP, MOVE_DT, MOVE_HZ, Move, MoveQueue, Predictor

ARENAS = sorted(p.stem for p in (ROOT / "configs" / "maps").glob("*.json"))


class LaggyPlayer:
    """The client's half of the game, joined to a real server by a slow connection."""

    def __init__(self, server, clock, there=0.05, back=0.05, jitter=0.0, fps=100.0, seed=1):
        self.server, self.clock, self.random = server, clock, random.Random(seed)
        self.delays, self.jitter, self.fps = {"there": there, "back": back}, jitter, fps
        self.pid = server.add_player("Tester", team=TEAM_RED)
        mover = PlayerMover(server.nav.solid, server.nav.cube, json.loads(json.dumps(server.cfg["gameplay"])))
        self.predictor = Predictor(mover, ArenaFeatures(server.mapdata, mover.height))
        self.lines = {"there": [], "back": []}
        self.last = {"there": 0.0, "back": 0.0}
        self.next_frame = self.next_update = clock.t
        self.held = (0.0, 0.0, 0.0, 0)  # strafe, forward, yaw, keys
        self.shown = []
        server.apply_client_input(self.pid, {"moves": []})

    @property
    def player(self):
        return self.server.gs.players[self.pid]

    def _send(self, line, message):
        # Like TCP, a late message holds up the ones behind it.
        arrives = self.clock.t + self.delays[line] + self.random.uniform(0.0, self.jitter)
        self.last[line] = max(self.last[line], arrives)
        self.lines[line].append((self.last[line], json.dumps(message)))

    def _arrived(self, line):
        waiting = self.lines[line]
        while waiting and waiting[0][0] <= self.clock.t:
            yield json.loads(waiting.pop(0)[1])

    def between_ticks(self):
        for message in self._arrived("there"):
            self.server.apply_client_input(self.pid, message)
        if self.clock.t >= self.next_update:
            self.next_update += 1 / 30
            self._send("back", self.server.own_state(self.pid))
        while self.clock.t >= self.next_frame:
            self.next_frame += 1.0 / self.fps
            for state in self._arrived("back"):
                self.predictor.check(state) if state else self.predictor.stop()
            moves = self.predictor.advance(1.0 / self.fps, *self.held)
            self._send("there", {"moves": moves})
            if self.predictor.active:
                self.shown.append(self.predictor.position())


def _wander(client, seconds, run_ticks, seed=3):
    """Run, turn and jump about at random."""
    dice, left = random.Random(seed), [0]

    def each_tick():
        left[0] -= 1
        if left[0] <= 0:
            left[0] = dice.randint(5, 50)
            client.held = (dice.choice((-1, 0, 0, 1)), dice.choice((-1, 0, 1, 1, 1)), dice.uniform(0, 360), dice.choice((0, 0, JUMP, 2, 4)))
        client.between_ticks()

    run_ticks(client.server, seconds, each_tick)


@pytest.mark.parametrize("arena", ARENAS)
def test_client_and_server_agree_in_every_arena(make_server, run_ticks, clock, arena):
    server = make_server(map_file=f"configs/maps/{arena}.json", server={"respawn_seconds": 0.5})
    client = LaggyPlayer(server, clock, jitter=0.1)
    random.seed(arena)  # for where players come back in
    for seed in range(3):
        # Start by a portal or pad where there is one, so that those are covered too.
        spots = [p.a for p in server.mapdata.portals] + [p.pos for p in server.mapdata.pads] or [server.mapdata.red_base]
        spot = spots[seed % len(spots)]
        client.held = (0.0, 0.0, 0.0, 0)
        run_ticks(server, 0.8, client.between_ticks)
        while not client.player.alive:
            run_ticks(server, 0.1, client.between_ticks)
        server.move_player(client.pid, spot[0], spot[1], spot[2] + 0.95)
        run_ticks(server, 0.8, client.between_ticks)
        client.predictor.corrections = 0
        _wander(client, 8.0, run_ticks, seed)
        assert client.predictor.corrections == 0
    client.held = (0.0, 0.0, 0.0, 0)
    run_ticks(server, 3.0, client.between_ticks)
    player = client.player
    assert player.alive and math.dist(client.predictor.position(), (player.x, player.y, player.z)) < 0.01


def test_you_move_at_once_whatever_the_delay(make_server, run_ticks, clock, place):
    server = make_server()
    client = LaggyPlayer(server, clock, there=0.3, back=0.3)
    place(server, client.pid, 0.0, -10.0)
    run_ticks(server, 1.0, client.between_ticks)
    start = client.shown[-1]
    client.held = (0.0, 1.0, 0.0, 0)
    run_ticks(server, 0.1, client.between_ticks)
    assert math.dist(client.shown[-1], start) > 0.05
    assert math.dist((client.player.x, client.player.y, client.player.z), start) < 0.01


def test_being_pushed_is_blended_in_rather_than_jumping(make_server, run_ticks, clock, place):
    server = make_server()
    client = LaggyPlayer(server, clock)
    place(server, client.pid, 0.0, -10.0)
    run_ticks(server, 0.5, client.between_ticks)
    client.shown.clear()
    client.player.x += 0.5
    run_ticks(server, 1.0, client.between_ticks)
    steps = [math.dist(a, b) for a, b in zip(client.shown, client.shown[1:])]
    assert client.predictor.corrections == 1
    assert max(steps) < 0.08
    assert client.shown[-1][0] == pytest.approx(client.player.x, abs=0.01)


def test_nobody_predicts_while_out(make_server, run_ticks, clock):
    server = make_server(server={"respawn_seconds": 0.5})
    client = LaggyPlayer(server, clock)
    run_ticks(server, 0.5, client.between_ticks)
    client.held = (0.0, 1.0, 0.0, 0)
    server._handle_player_death(client.pid)
    run_ticks(server, 0.3, client.between_ticks)
    assert not client.predictor.active
    run_ticks(server, 0.6, client.between_ticks)
    assert client.predictor.active and client.player.alive


def test_keys_pressed_before_going_out_do_nothing_afterwards(make_server, run_ticks):
    server = make_server(server={"respawn_seconds": 0.5})
    pid = server.add_player("A", team=TEAM_RED)
    server.apply_client_input(pid, {"moves": []})
    run_ticks(server, 0.5)
    server._handle_player_death(pid)
    server.apply_client_input(pid, {"moves": [[n, 0, 1, 0, 0] for n in range(20)]})
    run_ticks(server, 0.6)
    player = server.gs.players[pid]
    assert player.alive and server.own_state(pid)["done"] == 19
    assert player.vx == player.vy == 0.0


# ---------- Limits on what a client may send ----------
def _distance(server, run_ticks, pid, per_tick, seconds=4.0):
    """Send ``per_tick`` moves of running forward each tick and return how far they took the player."""
    number = [0]

    def send():
        moves = [[number[0] + i, 0, 1, -90, 0] for i in range(per_tick)]
        number[0] += per_tick
        server.apply_client_input(pid, {"moves": moves})

    start = server.gs.players[pid].x
    run_ticks(server, seconds, send)
    return server.gs.players[pid].x - start


def test_sending_more_moves_does_not_make_you_faster(make_server, run_ticks, place, tmp_path):
    strip = tmp_path / "strip.json"
    strip.write_text(json.dumps({
        "bounds": [120, 10], "red_base": [-55, 0, 0], "blue_base": [55, 0, 0], "neutral_flag_stand": [0, 4, 0],
        "blocks": [{"pos": [0, 0, -0.5], "size": [120, 10, 1]}],
    }))
    went = []
    for per_tick in (1, 5):
        server = make_server(map_file=str(strip))
        pid = server.add_player("A", team=TEAM_RED)
        place(server, pid, -30.0, -2.0)
        went.append(_distance(server, run_ticks, pid, per_tick))
    honest, cheating = went
    assert honest > 25.0  # nothing in the way
    assert cheating - honest < 5.0  # only the half second kept for catching up after a delay


@pytest.mark.parametrize(
    "moves",
    [None, 7, "text", {"a": 1}, [None], [[1]], [[1, 2, 3]], [["a", 0, 0, 0, 0]], [[1, float("nan"), 0, 0, 0]],
     [[1, 0, 0, float("inf"), 0]], [[float("inf"), 0, 0, 0, 0]], [[1, 0, 0, 0, 1e400]], [[10 ** 400, 10 ** 400, 0, 0, 0]]],
)
def test_bad_moves_are_ignored(make_server, run_ticks, moves):
    server = make_server()
    pid = server.add_player("A", team=TEAM_RED)
    server.apply_client_input(pid, {"moves": moves})
    run_ticks(server, 0.2)
    player = server.gs.players[pid]
    assert all(math.isfinite(v) for v in (player.x, player.y, player.z))
    assert not server.ecs.get_component(server.pid_to_entity[pid], PlayerInput).moves._waiting


def test_moves_are_limited_repeats_dropped_and_huge_numbers_harmless():
    queue = MoveQueue(0.0)
    queue.add([[0, 5, -5, 0, 0], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], 0.0)
    moves = queue.take(MOVE_DT)
    assert [m.number for m in moves] == [0, 1] and moves[0][1:3] == (1.0, -1.0)
    queue.add([[n, 0, 1, 0, 0] for n in range(2, 5000)], MOVE_DT)
    assert len(queue._waiting) <= MoveQueue.MOST_IN_MESSAGE
    assert len(queue.take(2 * MOVE_DT)) <= MoveQueue.MOST_AT_ONCE
    assert len(queue._waiting) <= MoveQueue.MOST_WAITING


def test_a_silent_player_still_falls(make_server, run_ticks, place):
    server = make_server()
    pid = server.add_player("A", team=TEAM_RED)
    place(server, pid, 0.0, -10.0)
    server.apply_client_input(pid, {"moves": [[0, 0, 0, 0, 0]]})
    server.move_player(pid, 0.0, -10.0, 6.0)
    run_ticks(server, 0.3)
    assert server.gs.players[pid].z > 5.5  # waiting for word from the player
    run_ticks(server, 2.0)
    assert server.gs.players[pid].on_ground


def test_steady_moves_are_all_carried_out():
    queue, number, done = MoveQueue(0.0), 0, []
    for tick in range(1, 601):
        queue.add([Move(number, 0, 0, 0, 0)], tick * TICK_DT)
        number += 1
        done += queue.take(tick * TICK_DT)
    assert [m.number for m in done] == list(range(600)) and MOVE_HZ == 60.0


def test_being_pulled_back_is_noted_for_the_log(make_server, run_ticks, clock, place):
    server = make_server()
    client = LaggyPlayer(server, clock)
    place(server, client.pid, 0.0, -10.0)
    run_ticks(server, 0.5, client.between_ticks)
    client.player.x += 0.5
    run_ticks(server, 0.5, client.between_ticks)
    (pull,) = client.predictor.pulled
    assert pull[0] == pytest.approx(0.5, abs=0.01) and 3 <= pull[1] <= 12

    # The server hears nothing more, so the player runs on alone for two seconds and then comes back
    client.predictor.pulled.clear()
    client.delays["there"], client.held = 60.0, (0.0, 1.0, 180.0, 0)
    run_ticks(server, 3.0, client.between_ticks)
    pull = client.predictor.pulled[0]
    assert pull[0] > 1.0 and pull[1] == Predictor.MOST_WAITING

    # Going out while waiting for an answer is not being pulled back
    client.predictor.pulled.clear()
    client.predictor._left = (0.0, 0.0, 0.0)
    client.predictor.stop()
    client.predictor.check(server.own_state(client.pid))
    assert not client.predictor.pulled
