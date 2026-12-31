"""Every shipped arena must be playable and fair."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.bot_vision import open_between
from game.constants import CAPTURE_POINT_RADIUS, TEAM_RED
from game.surface_nav import SurfaceNav
from tools import make_arenas

MAPS = sorted((ROOT / "configs" / "maps").glob("*.json"))


def other(m, x, y):
    """Return the matching position on the other team's side: turned half way round, or mirrored if they share capture points."""
    return (-x, y) if m.capture_points else (-x, -y)


every_map = pytest.mark.parametrize("path", MAPS, ids=lambda p: p.stem)
DIFFERENT = [p for p in MAPS if len(json.loads(p.read_text()).get("flag_stands", ())) == 1]  # one team attacks there
every_even_map = pytest.mark.parametrize("path", [p for p in MAPS if p not in DIFFERENT], ids=lambda p: p.stem)


@every_map
def test_players_spawn_on_solid_ground(make_server, run_ticks, path):
    server = make_server(map_file=str(path))
    pids = [server.add_player(f"P{i}") for i in range(6)]
    run_ticks(server, 2.0)
    for pid in pids:
        player = server.gs.players[pid]
        assert player.on_ground, f"{player.name} is falling at z={player.z:.1f}"
        assert not server._point_inside_any_block(player.x, player.y, player.z, margin=0.05)


@every_map
def test_both_teams_can_fetch_the_flag_every_way(make_server, path):
    server = make_server(map_file=str(path))
    m = server.mapdata
    lengths = {}
    for team, base in (("red", m.red_base), ("blue", m.blue_base)):
        flag = m.flag_stands[team == "blue"] if m.flags_at_home else m.neutral_flag_stand
        for lane in (-1, 0, 1):
            there = server.nav.route(base, flag, lane)
            back = server.nav.route(flag, base, lane)
            assert there and back, f"{team} cannot fetch the flag"
            lengths[team, lane] = server.nav.route_length(base, there) + server.nav.route_length(flag, back)
    # The other half swaps the teams and the side lanes.
    for lane in (-1, 0, 1) if path not in DIFFERENT else ():
        assert lengths["red", lane] == pytest.approx(lengths["blue", -lane], rel=0.12)


@every_even_map
def test_arena_is_the_same_for_both_teams(make_server, path):
    m = make_server(map_file=str(path)).mapdata
    blocks = {tuple(round(v, 2) for v in b.pos): b.box_type for b in m.blocks}
    assert all(blocks.get((*other(m, x, y), z)) == look for (x, y, z), look in blocks.items())
    points = {tuple(round(v, 2) for v in n.pos) for n in m.nav_nodes}
    assert points == {(*other(m, x, y), z) for x, y, z in points}
    pads = {(*pad.pos, pad.speed) for pad in m.pads}
    assert pads == {(*other(m, x, y), z, speed) for x, y, z, speed in pads}
    portals = {frozenset((tuple(p.a), tuple(p.b))) for p in m.portals}
    assert portals == {frozenset((*other(m, x, y), z) for x, y, z in ends) for ends in portals}


@every_map
def test_pads_and_portals_can_be_used(make_server, path):
    server = make_server(map_file=str(path))
    nav, m = server.nav, server.mapdata
    for pos in [pad.pos for pad in m.pads] + [end for p in m.portals for end in (p.a, p.b)]:
        assert nav.cell_at(pos) in nav.reachable, f"nobody can stand at {pos}"
    for pad in m.pads:
        assert nav.moves(nav.cell_at(pad.pos)), f"the pad at {pad.pos} leads nowhere"


@every_map
def test_tactical_points_are_spread_out(make_server, path):
    """They used to pile up under low ceilings, which were taken for walls."""
    points = [n.pos for n in make_server(map_file=str(path)).mapdata.nav_nodes]
    assert len(points) >= 100
    crowds = [sum(math.dist(p, q) < 4.0 for q in points) for p in points]
    assert max(crowds) <= 8, f"{max(crowds)} points within 4 m of each other"


@every_even_map
def test_both_teams_have_matching_lookouts_that_can_be_reached(make_server, run_ticks, path):
    server = make_server(map_file=str(path), bots=1)
    server.commander_desk.commanders = {0: None, 1: None}  # only bots without a commander need lookouts
    run_ticks(server, 0.1)
    nodes, m = {n.node_id: n.pos for n in server.mapdata.nav_nodes}, server.mapdata
    red, blue = ([nodes[n] for n in server.squad_coordinators[t].lookouts] for t in (0, 1))
    assert len(red) >= 2 and red == [(*other(m, x, y), z) for x, y, z in blue]
    for spot in red:
        assert server.nav.route(m.red_base, spot)
        assert math.dist(spot, m.red_base) < math.dist(spot, m.blue_base)


for_rounds = pytest.mark.parametrize("path", [p for p in MAPS if len(json.loads(p.read_text()).get("flag_stands", ())) == 2], ids=lambda p: p.stem)  # towns are in test_assault.py


@for_rounds
@pytest.mark.parametrize("end", [0, 1], ids="AB")
def test_a_capture_point_has_cover_and_more_than_one_way_in(make_server, path, end):
    server = make_server(map_file=str(path))
    m, ground = server.mapdata, server.commander_desk.ground
    spot, point = ground.holding(TEAM_RED, end), m.capture_points[end]
    assert server.nav.cell_at(spot) in server.nav.reachable
    assert math.dist(spot[:2], point[:2]) < CAPTURE_POINT_RADIUS and abs(spot[2] - point[2]) < 1.0
    low = (spot[0], spot[1], spot[2] + 0.9)
    near = [(x, y, z + 1.5) for x, y, z in (n.pos for n in m.nav_nodes) if math.dist((x, y), point[:2]) < 20.0]
    seen = sum(open_between(server.nav.solid, server.nav.cube, eye, low) for eye in near)
    assert seen < 0.45 * len(near), "whoever captures the flag is in full view"
    # The last few metres can be done from several directions.
    ways = [server.nav.route(m.flag_stands[1 - end], point, lane) for lane in (-1, 0, 1)]
    before = [next(s.pos for s in reversed(way) if math.dist(s.pos[:2], point[:2]) > 8.0) for way in ways]
    assert math.dist(before[0], before[2]) > 8.0


@for_rounds
def test_flags_and_points_make_for_a_choice(make_server, path):
    server = make_server(map_file=str(path))
    m, nav = server.mapdata, server.nav

    def seconds(a, b):
        return nav.route_length(a, nav.route(a, b)) / 7.0

    assert len(m.flag_stands) == len(m.capture_points) == 2
    if m.flags_at_home:
        for base, own, other in ((m.red_base, *m.flag_stands), (m.blue_base, *m.flag_stands[::-1])):
            assert seconds(base, own) < 4.0 and seconds(base, other) > 4 * seconds(base, own), "nobody can stop a team from taking its own"
            ways = [seconds(own, p) for p in m.capture_points]
            assert 10.0 < min(ways) and max(ways) < min(1.2 * min(ways), 18.0), "either point is worth it"
    for end in () if m.flags_at_home else (0, 1):
        near, far = (seconds(m.flag_stands[end], m.capture_points[e]) for e in (end, 1 - end))
        # A portal makes the far one nearer, for whoever dares.
        assert 4.0 < near < 7.0 and far > (1.2 if m.portals else 1.6) * near
        for base in (m.red_base, m.blue_base):  # someone who sets off at once can be there first
            assert seconds(base, m.capture_points[end]) < seconds(base, m.flag_stands[end]) + near + 1.0
    assert seconds(*m.capture_points) > (9.0 if m.portals else 12.0)  # too far to guard both by running back and forth
    # Nobody sees the other team before getting to a flag, or both flags from their street.
    solid, cube = server.nav.solid, server.nav.cube
    west = [(x, y, z + 1.5) for x, y, z in map(nav.point, nav.reachable) if x < -12 and abs(y) < 9][::7]
    assert not any(open_between(solid, cube, p, (-q[0], q[1], q[2])) for p in west[::3] for q in west[::4])


def test_short_cuts_are_risky(make_server):
    """Portals save time, but whoever comes out has nothing to hide behind, and is not at the point yet."""
    server = make_server(map_file="configs/maps/wormhole.json")
    m, nav = server.mapdata, server.nav
    on_foot = SurfaceNav(nav.solid, nav.cube, path=m.path)
    on_foot.limit_to(m.places())
    assert len(m.portals) == 4
    for portal in m.portals:
        into, out = sorted((portal.a, portal.b), key=lambda p: abs(p[1]))
        flag, point = (min(places, key=lambda p: math.dist(p, end)) for places, end in ((m.flag_stands, into), (m.capture_points, out)))
        quick, slow = (n.route_length(flag, n.route(flag, point)) for n in (nav, on_foot))
        assert quick < 0.8 * slow and nav.route_length(out, nav.route(out, point)) > 25.0
        near = [n for n in map(nav.point, nav.reachable) if math.dist(n, out) < 9.0]
        seen = sum(open_between(nav.solid, nav.cube, (x, y, z + 1.5), (*out[:2], out[2] + 0.9)) for x, y, z in near)
        assert seen > 0.75 * len(near)


@pytest.mark.parametrize("name", make_arenas.ARENAS)
def test_arena_files_match_the_builder(name):
    """Run tools/make_arenas.py after changing it."""
    saved = json.loads((ROOT / "configs" / "maps" / f"{name}.json").read_text())
    saved.pop("nav")
    assert saved == json.loads(json.dumps(make_arenas.ARENAS[name]().to_dict()))
