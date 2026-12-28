"""Which bots go for, escort, chase and guard the flag."""
from types import SimpleNamespace

import pytest

from game import nav_grid as ng
from game.bot_ai import AStarBotBrain, BotContext
from game.constants import TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED

BASES = {TEAM_RED: (-70.0, 0.0, 0.0), TEAM_BLUE: (70.0, 0.0, 0.0)}


def _player(pid, team, x, y=0.0, alive=True, is_bot=True):
    return SimpleNamespace(pid=pid, team=team, x=x, y=y, z=1.9, alive=alive, is_bot=is_bot, carrying_flag=None)


def _jobs(players, *, x=0.0, y=0.0, carrier=None, at_base=False, team=TEAM_NEUTRAL):
    """Return {pid: decision} for every player's flag job."""
    if carrier is not None:
        holder = next(p for p in players if p.pid == carrier)
        holder.carrying_flag, x, y = team, holder.x, holder.y
    flag = SimpleNamespace(team=team, x=x, y=y, z=1.0, carried_by=carrier, at_base=at_base)
    gs = SimpleNamespace(players={p.pid: p for p in players}, flags={team: flag})
    jobs = {}
    for p in players:
        enemy = TEAM_BLUE if p.team == TEAM_RED else TEAM_RED
        brain = AStarBotBrain(p.team, base_pos=BASES[p.team], enemy_base=BASES[enemy])
        ctx = BotContext(brain=brain, me=p, gs=gs, mapdata=None, nav_graph=None, now=0.0)
        jobs[p.pid] = brain._beh_flag_objective(ctx)
    return jobs


def _names(jobs):
    return {pid: d.name if d else None for pid, d in jobs.items()}


def test_two_nearest_bots_per_team_fetch_a_loose_flag():
    players = [_player(i, TEAM_RED, -10.0 * i) for i in (1, 2, 3)] + [_player(i, TEAM_BLUE, 5.0 * i) for i in (4, 5, 6)]
    jobs = _jobs(players, at_base=True)
    assert _names(jobs) == {1: "get_flag", 2: "get_flag", 3: None, 4: "get_flag", 5: "get_flag", 6: None}
    assert jobs[1].target[:2] == (0.0, 0.0)


def test_fallen_bots_and_humans_do_not_take_up_places():
    players = [
        _player(1, TEAM_RED, -5.0, alive=False),
        _player(2, TEAM_RED, -6.0, is_bot=False),
        _player(3, TEAM_RED, -20.0),
        _player(4, TEAM_RED, -30.0),
    ]
    names = _names(_jobs(players))
    assert names[3] == names[4] == "get_flag"


def test_carrier_runs_home_with_escorts_behind():
    players = [_player(1, TEAM_RED, -10.0)] + [_player(i, TEAM_RED, -10.0 - 5 * i) for i in (2, 3, 4)]
    jobs = _jobs(players, carrier=1)
    assert _names(jobs) == {1: None, 2: "escort_carrier", 3: "escort_carrier", 4: None}
    assert jobs[2].target[0] == pytest.approx(-7.0)  # on the enemy's side of the carrier


def test_enemies_cut_off_the_carrier():
    players = [_player(1, TEAM_RED, 10.0), _player(2, TEAM_BLUE, -40.0, 10.0), _player(3, TEAM_BLUE, 40.0)]
    jobs = _jobs(players, carrier=1)
    assert _names(jobs) == {1: None, 2: "chase_carrier", 3: "chase_carrier"}
    assert -40.0 < jobs[2].target[0] < 0.0  # meets the carrier on their way home
    assert jobs[3].target[0] == pytest.approx(10.0)  # too late to get ahead, so stay on them


def test_rounds_flag_at_a_base_is_guarded_and_attacked():
    players = [_player(i, TEAM_RED, -60.0 + i) for i in (1, 2, 3)] + [_player(i, TEAM_BLUE, 10.0 * i) for i in (4, 5, 6, 7)]
    jobs = _jobs(players, x=-70.0, at_base=True)
    names = _names(jobs)
    assert [names[i] for i in (1, 2, 3)] == ["guard_flag", "guard_flag", None]
    assert [names[i] for i in (4, 5, 6, 7)] == ["get_flag"] * 3 + [None]
    assert abs(jobs[1].target[0] + 70.0) > 2.0  # guards do not stand on the flag


def test_two_flag_mode_goes_for_the_enemy_flag():
    names = _names(_jobs([_player(1, TEAM_RED, 0.0)], team=TEAM_BLUE, x=70.0, at_base=True))
    assert names == {1: "get_flag"}


def _grid(blocked=()):
    occ = [[(x, y) in blocked for x in range(20)] for y in range(20)]
    return ng.NavGrid(origin_x=0.0, origin_y=0.0, cell=1.0, nx=20, ny=20, occ=occ)


def _brain_on(path, grid):
    brain = AStarBotBrain(TEAM_RED, base_pos=(0, 0, 0), enemy_base=(20, 0, 0))
    brain._nav, brain._path, brain._path_i = grid, path, 0
    return brain


def test_waypoints_behind_the_bot_are_skipped():
    brain = _brain_on([(2.5, 5.5), (12.5, 5.5), (18.5, 5.5)], _grid())
    brain._skip_passed_waypoints((5.0, 5.5))
    assert brain._current_target() == (12.5, 5.5)


def test_detours_that_double_back_are_skipped():
    brain = _brain_on([(7.5, 5.5), (8.5, 5.5), (2.5, 5.5)], _grid())
    brain._skip_passed_waypoints((6.0, 5.5))
    assert brain._current_target() == (2.5, 5.5)


def test_waypoints_ahead_are_kept():
    brain = _brain_on([(7.5, 6.5), (12.5, 5.5)], _grid())
    brain._skip_passed_waypoints((5.0, 5.5))
    assert brain._current_target() == (7.5, 6.5)


def test_waypoints_are_kept_when_a_wall_is_in_the_way():
    brain = _brain_on([(2.5, 5.5), (12.5, 5.5)], _grid({(8, 7), (8, 8), (8, 6)}))
    brain._skip_passed_waypoints((5.0, 9.5))
    assert brain._current_target() == (2.5, 5.5)


@pytest.mark.parametrize("map_name,most_blocked", [("ai_test", 0.25), ("csg_showcase", 0.25), ("arena_demo", 0.25)])
def test_walkable_ground_matches_the_map(map_name, most_blocked):
    from game.map_gen import load_from_file

    mapdata = load_from_file(f"configs/maps/{map_name}.json")
    grid = ng.build_navgrid(mapdata, cell=1.0, agent_radius=0.5)
    blocked = sum(map(sum, grid.occ)) / (grid.nx * grid.ny)
    assert 0.02 < blocked < most_blocked
    for base in (mapdata.red_base, mapdata.blue_base):
        assert grid.passable(grid.world_to_cell(*base[:2]))
