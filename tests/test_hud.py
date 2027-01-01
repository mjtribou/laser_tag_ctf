"""What is on the screen during a match, and where the commander's hints point."""
import math

import pytest

from game.constants import TEAM_BLUE, TEAM_RED
from render.guide import Guide, on_screen

TAN = math.tan(math.radians(30))


@pytest.fixture(scope="module")
def app():
    from direct.showbase.ShowBase import ShowBase
    base = ShowBase(windowType="none")
    base.setupRender2d()
    yield base
    base.destroy()


@pytest.fixture
def hud(app):
    from render.hud import Hud
    return Hud(app)


def hint(**more):
    return {"n": 1, "job": "go", "text": "Hold the centre", "at": [10.0, 0.0, 0.0], **more}


def test_a_place_in_sight_is_shown_where_it_is():
    spot = on_screen(0.0, 10.0, 10.0 * TAN / 2, TAN, 1.78)
    assert spot.angle is None and (spot.x, round(spot.y, 6)) == (0.0, 0.5)


@pytest.mark.parametrize("right, ahead, side, points", [(50, 5, 1, 90), (-50, 5, 1, -90), (20, -20, -1, 90), (0.1, -20, 1, 90), (0.1, -20, -1, -90)])
def test_a_place_out_of_sight_gets_an_arrow_the_short_way_round(right, ahead, side, points):
    spot = on_screen(right, ahead, 0.0, TAN, 1.78, side)
    assert spot.angle == pytest.approx(points)
    assert 0 < abs(spot.x) < 1.3 and math.copysign(1, spot.x) == math.copysign(1, points)


def test_the_guide_points_at_what_to_watch_once_you_are_there():
    guide = Guide()
    guide.hear(hint(look=[20.0, 5.0, 2.0]), 0.0)
    guide.update(0.1, (0.0, 0.0, 0.0))
    assert guide.at == (10.0, 0.0, 1.5) and guide.distance == 10.0 and guide.clear == 1.0
    guide.update(0.1, (9.0, 0.0, 0.0))
    assert guide.watching and guide.at == (20.0, 5.0, 2.0)


def test_the_guide_counts_down_steadily_and_forgets():
    guide = Guide()
    guide.hear(hint(secs=5.0), 100.0)
    guide.hear(hint(secs=4.9), 100.2)  # the server rounds a little
    assert guide.soon(100.9) == 5 and guide.soon(104.5) == 1 and guide.soon(200.0) == 0
    guide.hear(hint(secs=9.0), 101.0)
    assert guide.soon(101.0) == 9
    guide.hear(None, 102.0)
    assert guide.at is None and guide.soon(102.0) is None


@pytest.mark.parametrize("at", [None, [1.0], ["x", 0, 0], [math.nan, 0, 0]])
def test_a_hint_without_a_place_has_no_marker(at):
    guide = Guide()
    guide.hear(hint(at=at), 0.0)
    guide.update(0.1, (0.0, 0.0, 0.0))
    assert guide.hint is not None and guide.at is None


def test_the_hint_is_written_until_it_is_switched_off(hud):
    hud.guide.hear(hint(secs=3.0, plan="Probe", grenade=True), 10.0)
    hud.show_hint(10.0)
    assert hud.hint.words == ["Hold the centre", "3 s", "Probe"]
    hud.hints_on = False
    hud.show_hint(10.0)
    assert hud.hint.words == []


def test_things_are_drawn_again_only_when_they_change(hud):
    hud.show_ammo(12, 20, None)
    drawn = hud.ammo._drawn
    hud.show_ammo(12, 20, None)
    assert hud.ammo._drawn is drawn and hud.ammo.words == ["12"]
    hud.show_ammo(0, 20, 0.5)
    assert hud.ammo._drawn is not drawn and hud.ammo.words == []


def test_scores_gadget_and_news(hud):
    hud.show_scores({TEAM_RED: 2, TEAM_BLUE: 3}, "0:42", False, {TEAM_RED: 1, TEAM_BLUE: 5}, {TEAM_RED: 5, TEAM_BLUE: 5}, TEAM_RED)
    assert sorted(hud.scores.words) == ["0:42", "2", "3"]
    hud.show_gadget("smoke", 0, 12.3, 0.0)
    assert hud.gadget.words == ["13"]
    hud.show_gadget("smoke", 1, 0.0, 0.0)
    assert hud.gadget.words == []
    for i in range(9):
        hud.news.add([(f"Robot {i}", TEAM_RED), (":flag", None)], now=100.0 + i)
    assert len(hud.news.lines) == 6 and "Robot 8" in hud.words()
    hud.news.prune(111.5)
    assert [p.words for p, _ in hud.news.lines] == [["Robot 8"]]


def test_a_hit_taken_shows_red_edges_and_a_hit_landed_a_mark(hud):
    hud.show_health(3.0, 3, True, 1.0)
    hud.show_landed(4, 1.0)
    assert hud._edge.isHidden() and hud.hit.at.isHidden()
    hud.show_health(2.0, 3, True, 2.0)
    hud.show_landed(5, 2.0)
    assert not hud._edge.isHidden() and not hud.hit.at.isHidden()
    hud.show_health(2.0, 3, True, 3.0)
    hud.show_landed(5, 3.0)
    assert hud._edge.isHidden() and hud.hit.at.isHidden()


def test_colours_in_the_scene_come_out_as_meant():
    from render.canvas import EXPOSURE, FRIEND, in_the_scene
    for meant, drawn in zip(FRIEND[:3], in_the_scene(FRIEND)):
        c = drawn * EXPOSURE - 0.004
        assert c * (6.2 * c + 0.5) / (c * (6.2 * c + 1.7) + 0.06) == pytest.approx(min(meant, 0.93))


def test_every_picture_can_be_drawn():
    from render.icons import JOBS, PICTURES, icon, marker
    for name in PICTURES:
        assert icon(name).getXSize() >= 128
    assert all(name in PICTURES for name in JOBS.values())
    marker("something from a newer server")


def test_the_menu_only_asks_for_pictures_that_exist():
    from menu.app import KEYS
    from menu.look import PICTURES as of_buttons
    from render.icons import PICTURES
    wanted = [*of_buttons.values(), *(p for _, pictures, _ in KEYS for p in pictures.split(",") if p), *(k[1:] for k, _, _ in KEYS if k[0] == ":")]
    assert set(wanted) <= set(PICTURES)
