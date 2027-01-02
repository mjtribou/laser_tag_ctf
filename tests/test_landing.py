"""Gadgets that land where a commander wants them: the throws, the robots and the commanders."""
import math
import random

import numpy as np
import pytest

from game.bot_skill import PERFECT
from game.commander.orders import Job, Order, Stance
from game.commander.plans import AIM_NEAR, LAND_COLUMN, LAYOUT
from game.commander.spots import STEPS_ASIDE
from game.ecs import Weapon
from game.gadgets import GADGETS, rules_for
from game.throw_book import Blocks, adjust, book_for, flights
from game.throwing import RADIUS, Arm, flight
from training.match import Match, Setup
from training.plan import KINDS

TOWNS = tuple(KINDS["assault"].arenas)


@pytest.fixture(scope="module")
def town():
    return Match(Setup("terraces", "none", "none", seed=1, per_team=1, pauses=False))


def _spots(match):
    return match.server.commander_desk.ground.spots


@pytest.mark.parametrize("arena", TOWNS)
def test_every_town_has_throws_that_belong_to_it(arena):
    """If this fails after a town was changed: python -m tools.make_throws"""
    match = Match(Setup(arena, "none", "none", seed=1, per_team=1))
    spots = _spots(match)
    assert spots.throws is not None and spots.lands.shape == (len(GADGETS), 160, 160) and spots.lands.any(axis=2).mean() > 0.85
    for g in GADGETS:
        assert spots.throws.fuses[g] == pytest.approx(Arm(rules_for(match.server.cfg["gameplay"], g)).fuse)


def test_another_arena_has_none_of_them(town):
    nav, places = _spots(town).nav, _spots(town).places
    assert book_for("terraces", nav.solid, nav.cube, places) is not None
    assert book_for("terraces", set(list(nav.solid)[1:]), nav.cube, places) is None and book_for("nowhere", nav.solid, nav.cube, places) is None
    assert book_for("terraces", nav.solid, nav.cube, places[::-1]) is None  # the same spots with other numbers


def test_many_flights_are_the_same_as_one_at_a_time(town):
    nav, dice = _spots(town).nav, np.random.default_rng(1)
    starts = _spots(town).places[dice.integers(160, size=40)].astype(float) + [0.0, 0.0, 1.5]
    speeds = dice.uniform((-25, -25, -5), (25, 25, 25), (40, 3))
    ends = flights(Blocks(nav.solid, nav.cube), starts, speeds, 2.2, 9.81)
    assert np.allclose(ends, [flight(nav.solid, nav.cube, tuple(a), tuple(v), 2.2)[-1] for a, v in zip(starts, speeds)], atol=1e-6)


def test_throws_land_there_in_the_real_game(town):
    from tools.throw_trial import throw_it

    spots, dice, off = _spots(town), random.Random(2), []
    for gadget in GADGETS * 5:
        arm = Arm(rules_for(town.server.cfg["gameplay"], gadget))
        start, end = dice.choice(np.argwhere(spots.throws.can[gadget]).tolist())
        x, y, z = (float(v) for v in spots.places[start])
        target = tuple(float(v) for v in spots.places[end])
        throw = adjust(arm, spots.nav.solid, spots.nav.cube, (x, y, z + 0.9), target, spots.throws.throw(gadget, arm, start, end))
        off.append(math.dist(throw_it(town, (x, y, z), throw, gadget), (*target[:2], target[2] + RADIUS)))
    assert sorted(off)[-2] <= 1.6  # they are stored in steps, so one may just miss


@pytest.mark.parametrize("gadget", GADGETS)
def test_a_robot_walks_to_where_it_can_throw_from(gadget):
    match = Match(Setup("terraces", "none", "none", seed=1, per_team=1, pauses=False))
    server, spots = match.server, _spots(match)
    red, blue = (next(p for p in server.gs.players.values() if p.team == team) for team in (0, 1))
    can, walk = spots.throws.can[gadget], spots.walk
    far = np.linalg.norm(spots.places[:, None] - spots.places[None], axis=2)
    here, land = next((i, j) for i, j in np.argwhere(spots.lands[GADGETS.index(gadget)]).tolist()
                      if i > 20 and not can[i, j] and far[i, j] > 12.0 and not can[np.argsort(far[i])[:3], j].any() and walk[i][can[:, j]].min() < 0.8 * STEPS_ASIDE)
    thrown, ends, spawn = [], {}, server._spawn_grenade
    server._spawn_grenade = lambda owner, power, kind="blast": (thrown.append((owner.pid, kind)), spawn(owner, power, kind))
    with match.world():
        while server.game_mode.phase != "live":
            match.tick()
        x, y, z = spots.stand(0, here)
        server.move_player(red.pid, x, y, z + 0.95)
        server.move_player(blue.pid, *server.mapdata.blue_base[:2], server.mapdata.blue_base[2] + 0.95)
        server.want_gadget(red.pid, gadget)
        server.ecs.get_component(server.pid_to_entity[red.pid], Weapon).gadget = gadget
        brain = server.bot_brains[red.pid]
        brain.hands.skill = PERFECT
        order = Order(Job.GO, 7, stance=Stance.STEADY, grenade=True, spot=here, land=land)
        for _ in range(60 * 9):
            if brain.order is not order:
                brain.follow(order, 0, server.commander_desk.ground)
            match.tick()
            ends.update({gid: g["ball"].at for gid, g in server._grenades.items()})
    assert thrown[:1] == [(red.pid, gadget)] and math.dist(ends[min(ends)], spots.places[land]) < 2.5


def _commander(says_throw=True):
    from game.commander.policy import command, learned, load

    weights, about = load(learned(side="attack")["Raider"])
    weights = {k: v.copy() for k, v in weights.items()}
    if says_throw:
        weights["orders.bias"][LAYOUT.slices["grenade"].start + 1] += 50.0
        weights["orders.bias"][LAYOUT.slices["keep"].start] += 50.0
    return command("Raider", weights, about["version"], 3, mirror=False)


def test_a_commander_says_where_and_only_where_a_robot_can_throw_to():
    said, chief = [], _commander()
    note = chief.note
    chief.note = lambda view, actions, *rest: (said.append((view, actions)), note(view, actions, *rest))
    match = Match(Setup("quayside", chief, "Hawk", seed=2, seconds=12.0, pauses=False))
    lands, orders = _spots(match).lands, []
    match.server.commander_desk.watchers.append(lambda s, c, o: orders.extend(o.values()) if c is chief else None)
    match.run()
    picked = 0
    for view, actions in said:
        for row, mate, at in zip(actions, view.mates, view.at):
            if row[LAND_COLUMN] >= 0:
                picked += 1
                assert row[0] == 0 and lands[mate[-len(GADGETS):].argmax(), at, row[LAND_COLUMN]]
    assert picked > 5 and any(o.land >= 0 and "gadget to" in o.extras for o in orders)
    assert all(o.grenade for o in orders if o.land >= 0)


def test_learning_sees_the_same_chances_as_playing(tmp_path):
    torch = pytest.importorskip("torch")
    from game.commander.policy import learned, read
    from game.constants import TEAM_BLUE, TEAM_RED
    from training.learn import _batches, _look
    from training.net import network
    from training.rollout import Game, Player, pack, play

    files = {TEAM_RED: learned(side="attack")["Raider"], TEAM_BLUE: learned(side="defend")["Hawk"]}
    played = play(Game(Setup("saltmarket", seed=3, seconds=40.0, pauses=False), Player("Raider", str(files[TEAM_RED])), Player("Hawk", str(files[TEAM_BLUE])), keep=(TEAM_RED, TEAM_BLUE)))
    landings = 0
    for team, trace in played.traces.items():
        net = network(LAYOUT)
        net.set_weights(read(files[team])[0])
        for b in _batches(pack([trace]), 4096):
            likely, choice, *_ = _look(net, b)
            bots = b["is_bot"].bool()
            assert torch.allclose(likely[bots], b["likely"][bots], atol=1e-3)
            landings += int((b["actions"][..., LAND_COLUMN] >= 0)[bots].sum())
            choice[bots].sum().backward()
        assert net.lob.weight.grad.abs().sum() > 0
    assert landings > 0


def test_an_older_commander_throws_near_where_robots_go(tmp_path):
    from game.commander.policy import learned, read
    from training.upgrade import upgrade

    weights, _ = read(learned(side="attack")["Raider"])
    old = {k: v for k, v in weights.items() if k.partition(".")[0] not in ("lob", "aimed")}
    new = upgrade(old, to=LAYOUT)
    assert new["aimed.weight"][0, 0] == AIM_NEAR and not new["lob.weight"].any() and set(new) == set(weights)
    assert all(np.array_equal(new[k], old[k]) for k in old)
