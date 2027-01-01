"""The show at the start and the end of a match."""
import json
import math
import re
from pathlib import Path

import pytest

from game.commander.assault import ABOUT
from game.constants import TEAM_BLUE, TEAM_RED
from game.show import ARRIVING, LONG, MOVE, MOVES, SHORT, YOU, Records, Show, act, texts

TOWNS = ("saltmarket", "terraces", "quayside")


@pytest.fixture
def on_air(make_server, run_ticks, tmp_path):
    """Return a function that makes a server with a show, and someone who watches it."""
    def make(town="saltmarket", expected=0, watching=("me",), known=False, records=None, **server):
        bot = {"fill": True, "per_team_target": 5, "commanders": {"red": "Comet", "blue": "Warden"}, "hearing": False}
        s = make_server(map_file=f"configs/maps/{town}.json", server={"bot": bot, **server})
        s.show = Show(s, expected, str(records or tmp_path / "records.jsonl"), seed=1)
        for who in watching:
            s.spectator_clients.append(who)
            if known:
                s.show.seen_before.add(who)
        run_ticks(s, 0.1)
        return s
    return make


def solid_at(server, p):
    cube = server.nav.cube
    return tuple(math.floor(v / cube) for v in p) in server.nav.solid


@pytest.mark.parametrize("town", TOWNS)
def test_both_teams_line_up_and_the_camera_sees_them(on_air, run_ticks, town):
    s = on_air(town)
    show = s.build_snapshot()["show"]
    assert show["kind"] == "intro" and show["of"] == pytest.approx(LONG["town"] + 2 * LONG["team"]) and len(show["cast"]) == 10
    assert [c["title"] for c in show["cards"]] == [town.capitalize(), "Comet", "Warden"] and all(c["line"] for c in show["cards"])
    assert [b["t"][0] for b in show["shots"][1:]] == [a["t"][1] for a in show["shots"][:-1]], "no gap between them"
    for shot in show["shots"]:
        for i in range(21):
            eye, look = ([a + (b - a) * i / 20 for a, b in zip(*shot[what])] for what in ("eye", "look"))
            assert not solid_at(s, eye)
            if shot is not show["shots"][0]:
                assert 2.0 < math.dist(eye, look) < 7.0
                assert not any(solid_at(s, [a + (b - a) * k / 12 for a, b in zip(eye, look)]) for k in range(13)), "nothing in the way"
    run_ticks(s, 1.0)
    for team in (TEAM_RED, TEAM_BLUE):
        row = [p for p in s.gs.players.values() if p.team == team]
        assert len({round(p.z, 1) for p in row}) == 1 and max(math.dist((a.x, a.y), (b.x, b.y)) for a in row for b in row) == pytest.approx(4 * 1.55, abs=0.1)


def test_the_round_begins_once_the_show_is_over(on_air, run_ticks):
    s = on_air()
    ready = s.game_mode.ready_seconds
    run_ticks(s, s.show.lasts - 1.0)
    rounds = s.build_snapshot()["rounds"]
    assert rounds["phase"] == "ready" and rounds["seconds"] == pytest.approx(ready, abs=0.1) and rounds["round"] == 1
    assert {p["blaster"] for p in s.build_snapshot()["players"]} == {"pulse"}, "what they have is a secret"
    run_ticks(s, 1.2)
    assert s.build_snapshot()["show"]["kind"] == "you" and s.game_mode.round == 1
    base = s.mapdata.red_base
    assert all(math.dist((p.x, p.y), base[:2]) < 7.0 for p in s.gs.players.values() if p.team == TEAM_RED), "back at their base"
    assert s.build_snapshot()["rounds"]["seconds"] == pytest.approx(ready + YOU, abs=0.5)
    run_ticks(s, YOU + 1.0)
    assert "show" not in s.build_snapshot() and s.game_mode.phase == "ready"
    run_ticks(s, ready)
    assert s.game_mode.phase == "live"
    run_ticks(s, 2.0)
    assert "show" not in s.build_snapshot()


def test_people_are_last_in_line(on_air, run_ticks):
    s = on_air(watching=())
    s.show = Show(s, seed=1)
    pid = s.add_player("Fox", team=TEAM_RED)
    s.clients[pid] = "fox"
    s.game_mode.reset_match()
    run_ticks(s, 0.1)
    assert [p for p in s.show.cast if s.gs.players[p].team == TEAM_RED][-1] == pid


def test_it_is_shorter_for_those_who_know_it_and_can_be_skipped(on_air, run_ticks):
    s = on_air(watching=("a", "b"), known=True)
    assert s.show.lasts == pytest.approx(SHORT["town"] + 2 * SHORT["team"])
    s.show.skip("a")
    run_ticks(s, 0.1)
    assert s.build_snapshot()["show"]["skip"] == [1, 2], "the other one is still watching"
    s.show.skip("b")
    run_ticks(s, 0.1)
    assert s.build_snapshot()["show"]["kind"] == "you"


def test_no_show_for_nobody_and_a_while_for_those_on_their_way(on_air, run_ticks):
    s = on_air(watching=())
    assert s.show.kind is None
    run_ticks(s, s.game_mode.ready_seconds)
    assert s.game_mode.phase == "live"
    s = on_air(watching=(), expected=2)
    run_ticks(s, 6.0)
    assert s.game_mode.phase == "ready" and s.show.kind is None
    s.spectator_clients.append("one")
    run_ticks(s, 1.0)
    assert s.show.kind is None, "there was another"
    s.spectator_clients.append("two")
    run_ticks(s, 0.1)
    assert s.show.kind == "intro"
    s = on_air(watching=(), expected=1)
    run_ticks(s, ARRIVING + s.game_mode.ready_seconds + 0.3)
    assert s.game_mode.phase == "live"


def test_the_winners_pose_with_their_best_in_front(on_air, run_ticks, tmp_path):
    s = on_air(match_restart_seconds=11.0)
    s.show.skip("me")
    run_ticks(s, s.game_mode.ready_seconds + YOU + 0.5)
    blue = [p for p in s.gs.players.values() if p.team == TEAM_BLUE]
    blue[2].tags, blue[0].captures, blue[1].tags = 7, 1, 2
    s.team_captures.update({TEAM_RED: 2, TEAM_BLUE: 4})
    s.match_over, s.winner, s.game_mode.phase = True, TEAM_BLUE, "complete"
    run_ticks(s, 1.0)
    assert "show" not in s.build_snapshot()
    run_ticks(s, 1.0)
    show = s.build_snapshot()["show"]
    assert show["kind"] == "outro" and sorted(show["cast"]) == sorted(p.pid for p in blue)
    assert show["cards"][0]["title"] == blue[2].name and show["cards"][0]["line"] == "7 tags" and show["cards"][1]["over"] == "Blue wins 4 to 2"
    stage = s.show.stages["saltmarket", TEAM_BLUE]
    def ahead(p): return (p.x - stage.at[0]) * stage.ahead[0] + (p.y - stage.at[1]) * stage.ahead[1]
    assert ahead(blue[2]) > 1.0 and all(ahead(p) < 0.0 for p in blue if p is not blue[2]) and all(p.alive for p in blue)
    assert s.game_mode.frozen(blue[0].pid)
    s.show.skip("me")
    run_ticks(s, 0.8)
    assert not s.match_over and s.show.kind == "intro" and s.game_mode.round == 1, "on to the next match"
    assert json.loads((tmp_path / "records.jsonl").read_text()) == {"t": pytest.approx(0, abs=1e12), "attack": "Comet", "defend": "Warden", "won": 1, "town": "saltmarket"}


def test_commanders_remember(tmp_path, on_air):
    records = Records(str(tmp_path / "r.jsonl"))
    assert records.streak("Comet", "Warden") == (None, 0)
    for won in (0, 1, 1, 1):
        records.add("Comet", "Warden", won, "saltmarket")
    records.add("Raider", "Warden", 0, "saltmarket")
    with open(records.file, "a") as f:
        f.write('{"half a li')
    assert records.streak("Comet", "Warden") == (1, 3)
    s = on_air(records=records.file)
    names = {TEAM_RED: "Comet", TEAM_BLUE: "Warden"}
    said = {s.show._says(names, team) for _ in range(60) for team in names}
    assert any("3" in line and "Comet" in line for line in said) and any("Warden has beaten me 3 times" in line for line in said)


def test_moves_end_where_they_began():
    for move in MOVES:
        for t in (0.0, 1.0, 1.5):
            turn, arm, up = act(move, t)
            assert math.isclose(math.cos(turn), 1.0, abs_tol=1e-6) and abs(arm) < 1e-6 and abs(up) < 1e-6
        ways = [act(move, i / 40) for i in range(41)]
        assert max(abs(a[i] - b[i]) for a, b in zip(ways, ways[1:]) for i in range(3)) < 0.35
        assert all(0.0 <= up < 0.7 for _, _, up in ways)


def test_everyone_has_something_to_say():
    said = texts()
    learned = {p.stem for side in ("attack", "defend") for p in Path("configs/commanders", side).glob("*.npz")}
    assert learned | set(ABOUT) <= set(said["commanders"]) and set(TOWNS) <= set(said["towns"])
    for about in said["commanders"].values():
        assert about["lines"] and about["won"]
    lines = re.findall(r'"([^"]*)"', json.dumps([said["commanders"], said["towns"], said["anyone"], said["rivals"]]))
    assert max(map(len, lines)) <= 56, "two seconds are not long"
    for line in (line for some in said["rivals"].values() for line in some):
        assert line.format(me="A", them="B", n=3)


# ---------- How the desktop client films it ----------
class _App:
    def __init__(self):
        from panda3d.core import NodePath
        self.aspect2d = NodePath("screen")

    def getAspectRatio(self):
        return 16 / 9


def _script(began=100.0, kind="intro", **more):
    return {"show": {"kind": kind, "began": began, "of": 6.0, "long": True, "cast": [1, 2], "skip": [0, 2], "cues": [[0.0, "show_intro"], [3.0, "show_hawk"]],
                     "shots": [{"t": [0.0, 3.0], "eye": [[0, 0, 9], [6, 0, 3]], "look": [[0, 9, 0], [0, 9, 0]]}, {"t": [3.0, 6.0], "eye": [[20, 0, 2], [24, 0, 2]], "look": [[20, 3, 1], [24, 3, 1]]}],
                     "cards": [{"t": [0.3, 3.0], "over": "In", "title": "Town", "line": "Hello"}, {"t": [3.2, 6.0], "team": 1, "icon": "star", "over": "By", "title": "Hawk", "line": "Swoosh"}], **more}}


def test_the_client_films_it():
    from render.show import ShowView
    played, asked, seen = [], [], []
    view = ShowView(_App(), played.append, lambda: asked.append(1), lambda: seen.append(1))
    view.update({}, 99.0)
    assert not view.filming and view.view(99.0) is None and view.coming_home(99.0) is None
    view.update(_script(), 99.9)
    assert not view.filming, "what is on the screen is from a little earlier"
    view.update(_script(), 100.1)
    view.skip()
    assert view.filming and played == ["show_intro"] and not asked, "not by mistake"
    view.update(_script(), 100.9)
    eye, look = view.view(101.5)
    assert eye == pytest.approx((3.0, 0.0, 6.0)) and look == pytest.approx((0, 9, 0)) and "Town" in (view.update(_script(), 101.5) or view.words())
    assert view.view(103.0)[0] == pytest.approx((20, 0, 2)), "a cut"
    for i in range(1, 19):
        view.update(_script(), 101.5 + 0.1 * i)
    view.skip(), view.skip()
    view.update(_script(skip=[1, 2]), 103.4)
    assert asked == [1] and "Skipped 1 of 2" in view.words() and "Hawk" in view.words() and played == ["show_intro", "show_hawk"]
    for i in range(26):
        view.update(_script(), 103.4 + 0.1 * i)
    view.update({"show": {"kind": "you", "began": 106.0, "of": 2.0}}, 107.0)
    assert seen == [1] and not view.filming and view.coming_home(107.0) == pytest.approx(0.5) and view.coming_home(108.1) is None
    view.update({}, 109.0)
    assert seen == [1] and view.coming_home(109.0) is None


def test_a_show_that_was_mostly_missed_was_not_seen():
    from render.show import ShowView
    seen = []
    view = ShowView(_App(), lambda _: None, lambda: None, lambda: seen.append(1))
    for at in (103.0, 103.9, 104.8, 105.7):
        view.update(_script(), at)
    view.update({}, 106.1)
    assert not seen


def test_someone_who_comes_late_hears_only_what_is_new_and_a_skipped_show_was_not_seen():
    from render.show import ShowView
    played, seen = [], []
    view = ShowView(_App(), played.append, lambda: None, lambda: seen.append(1))
    view.update(_script(), 102.0)
    view.update(_script(), 103.1)
    view.update({"show": {"kind": "you", "began": 103.2, "of": 2.0}}, 103.3)
    assert played == ["show_hawk"] and not seen


def test_the_flight_ends_in_your_own_eyes():
    from render.show import BEHIND, flight
    assert flight(30.0, 0.0) == (210.0, BEHIND) and flight(30.0, 1.0) == (30.0, 0.0)
    far = [flight(0.0, i / 20)[1] for i in range(21)]
    assert far == sorted(far, reverse=True)
