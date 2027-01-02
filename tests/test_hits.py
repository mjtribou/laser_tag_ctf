"""Robots that can take several hits."""
import math

import pytest

from game.commander.situation import look
from game.constants import TEAM_BLUE, TEAM_RED
from training.match import Match, Setup


def _duel(hits=3, **gameplay):
    """Two robots facing each other on open ground, who do nothing by themselves."""
    match = Match(Setup("crossroads", "none", "none", seed=3, seconds=60.0, per_team=1, pauses=False),
                  lambda cfg: cfg["gameplay"].update(hits_to_tag=hits, **gameplay))
    server = match.server
    red, blue = (next(p for p in server.gs.players.values() if p.team == t) for t in (TEAM_RED, TEAM_BLUE))
    return match, server, red, blue


def _hit(server, attacker, victim):
    """Land one shot, by the rules for shots."""
    combat, ids = server.combat_system, server.pid_to_entity
    combat._apply_hitscan = lambda *a: (ids[victim.pid], (victim.x, victim.y, victim.z), (1.0, 0.0, 0.0))
    from game.ecs import PlayerInput, Weapon

    server.ecs.get_component(ids[attacker.pid], PlayerInput).fire = True
    weapon = server.ecs.get_component(ids[attacker.pid], Weapon)
    weapon.last_fire_time, weapon.reload_end = 0.0, 0.0
    combat.update(1 / 60)
    server.ecs.get_component(ids[attacker.pid], PlayerInput).fire = False


def test_it_takes_three_hits_and_a_new_round_makes_up_for_them():
    match, server, red, blue = _duel()
    with match.world():
        for left in (2, 1):
            _hit(server, red, blue)
            assert blue.alive and round(3 * blue.health) == left and red.health == 1.0
        _hit(server, red, blue)
        assert not blue.alive and blue.health == 0.0
        server.game_mode.respawn_player(blue.pid)
        assert blue.alive and blue.health == 1.0


def test_one_hit_is_enough_if_the_settings_say_so():
    match, server, red, blue = _duel(hits=1)
    with match.world():
        _hit(server, red, blue)
        assert not blue.alive


def test_who_is_hit_learns_where_that_came_from():
    match, server, red, blue = _duel()
    with match.world():
        while server.game_mode.phase != "live":
            match.tick()
        assert red.pid not in server.commander_desk.sightings(TEAM_BLUE)
        server._feel_hit(blue.pid, red.pid)
        spot, _ = server.commander_desk.sightings(TEAM_BLUE)[red.pid]
        assert math.dist(spot, (red.x, red.y, red.z)) < 0.01 and server.bot_brains[blue.pid].hit_from is not None


@pytest.mark.parametrize("costs, alive", [(2, True), (3, False)])
def test_what_a_grenade_costs(costs, alive):
    match, server, red, blue = _duel(grenade_hits=costs, grenade_fuse=0.0)
    with match.world():
        while server.game_mode.phase != "live":
            match.tick()
        server._spawn_grenade(red, 0.0)
        grenade = next(iter(server._grenades.values()))
        grenade["ball"].at = (blue.x + 1.0, blue.y, blue.z)
        server._update_grenades()
        assert blue.alive is alive and red.alive


def test_in_the_game_one_blast_hurts_and_two_take_out():
    match, server, red, blue = _duel(grenade_fuse=0.0)
    with match.world():
        while server.game_mode.phase != "live":
            match.tick()
        for left in (1, 0):
            server._spawn_grenade(red, 0.0)
            list(server._grenades.values())[-1]["ball"].at = (blue.x + 1.0, blue.y, blue.z)
            server._update_grenades()
            assert blue.alive is bool(left) and round(3 * blue.health) == left


def test_commanders_know_how_much_their_robots_can_take():
    match, server, red, blue = _duel()
    with match.world():
        while server.game_mode.phase != "live":
            match.tick()
        _hit(server, red, blue)
        desk = server.commander_desk
        ours = desk.situation(TEAM_BLUE, match.clock)
        theirs = desk.situation(TEAM_RED, match.clock)
        assert ours.mates[0].health == pytest.approx(2 / 3) == theirs.enemies[0].health


def test_clients_are_told():
    match, server, red, blue = _duel()
    with match.world():
        _hit(server, red, blue)
        players = {p["pid"]: p for p in server.build_snapshot()["players"]}
        assert (players[blue.pid]["hp"], players[blue.pid]["max_hp"], players[red.pid]["landed"], players[blue.pid]["landed"]) == (2, 3, 1, 0)
