"""Levels, ratings, choosing robots, leagues and accounts."""
import random

import pytest

from game.ladder import accounts as acc, secret as sec
from game.ladder.choice import choose, near, wanted
from game.ladder.leagues import LEAGUES, STARS, floors, standing
from game.ladder.levels import chance, levels, rating_of
from game.ladder.rating import SUREST, Round, Skill, after, ease, fresh, strength


def test_levels_get_better():
    every = levels()
    assert [lv.number for lv in every] == list(range(1, 11))
    assert all(a.skill < b.skill and a.rating <= b.rating for a, b in zip(every, every[1:]))
    assert every[-1].rating - every[0].rating > 400
    assert chance(1700, 1500) == pytest.approx(0.76, abs=0.01) and chance(1500, 1500, 0.0) == 0.5


def test_every_skill_has_a_rating():
    for level in levels():
        assert rating_of(level.skill) == pytest.approx(level.rating)
    assert levels()[4].rating < rating_of((levels()[4].skill + levels()[5].skill) / 2) < levels()[5].rating
    assert rating_of(-1.0) == levels()[0].rating and rating_of(1.0) == levels()[-1].rating


def test_a_rating_is_a_guess_until_enough_is_known():
    assert fresh().shown() == {"rating": round(levels()[3].rating), "guess": True}
    assert Skill(1234.4, SUREST).shown() == {"rating": 1234, "guess": False}


def test_a_win_against_the_odds_counts_for_more():
    me = Skill(1200, 150)
    mates = (1200.0,) * 4

    def change(won, foes):
        return after(me, Round(won, mates, (float(foes),) * 5, True)).rating - 1200

    assert change(True, 1500) > change(True, 1200) > change(True, 900) > 0 > change(False, 1500) > change(False, 1200) > change(False, 900)
    out = after(me, Round(True, mates, (1200.0,) * 5, True, put_out=(1200.0, 1200.0)))
    assert out.rating > 1200 + change(True, 1200) and out.unsure < 150


def play(true, start, rounds, dice, young=False, lost=0):
    """Play against chosen robots, as someone who is really as good as ``true``."""
    from game.ladder.levels import measured

    skill, won_all, share = start, 0, measured()["duels"]
    for i in range(rounds):
        attacks = i // 4 % 2 == 0
        robots = choose([skill.rating], 5, attacks, wanted(young, lost))
        mates, foes = [m.rating for m in robots.mates], [f.rating for f in robots.foes]
        won = dice.random() < chance(strength([true, *mates]), strength(foes), ease(attacks))
        beaten, by = [], []
        for foe in dice.sample(foes, 2):  # until they are out
            if by:
                break
            (beaten if dice.random() < chance(share * true, share * foe) else by).append(foe)
        skill = after(skill, Round(won, tuple(mates), tuple(foes), attacks, tuple(beaten), tuple(by)))
        lost = 0 if won else lost + 1
        won_all += won
    return skill, won_all / rounds


@pytest.mark.parametrize("level", [1, 3, 6, 9])
def test_ratings_find_out_how_good_someone_is(level):
    true, dice = levels()[level - 1].rating, random.Random(level)
    ends = [play(true, fresh(level == 1), 60, dice)[0] for _ in range(20)]
    assert sum(e.rating for e in ends) / 20 == pytest.approx(true, abs=90)
    assert all(SUREST <= e.unsure < 130 for e in ends)


@pytest.mark.parametrize("level, young, least, most", [(1, True, 0.52, 0.72), (5, False, 0.42, 0.6), (9, False, 0.42, 0.6)])
def test_matches_are_even_or_a_little_easier_for_the_young(level, young, least, most):
    true, dice = levels()[level - 1].rating, random.Random(7)
    _, won = play(true, Skill(true, 80), 800, dice, young)
    assert least < won < most


def test_robots_are_chosen_to_make_it_even():
    for people in ([700.0], [1200.0], [1650.0], [650.0, 1500.0], [900.0, 1000.0, 1100.0]):
        for attacks in (True, False):
            for odds in (0.5, 0.6):
                r = choose(people, 5, attacks, odds)
                assert len(r.mates) == 5 - len(people) and len(r.foes) == 5
                assert abs(r.odds - odds) < 0.06, (people, attacks, odds, r.odds)
                assert max(f.number for f in r.foes) - min(f.number for f in r.foes) <= 1
    weak = choose([300.0], 5, True, 0.6)  # weaker than any robot: strong teammates help
    assert weak.odds > 0.5 and strength([m.rating for m in weak.mates]) > levels()[0].rating
    assert [lv.number for lv in near(0.0, 3)] == [1, 1, 1] and [lv.number for lv in near(9999.0, 2)] == [10, 10]
    with pytest.raises(ValueError):
        choose([], 5, True)


def test_losing_a_lot_makes_it_easier():
    assert wanted(False) == 0.5 and wanted(True) == 0.6 and wanted(False, 1) == 0.5
    assert wanted(False, 3) == pytest.approx(0.6) and wanted(True, 20) == 0.75


def test_leagues_go_by_the_rating():
    begins = floors()
    assert list(begins) == [1, 2, 3, 4, 5] and begins[5] == levels()[-1].rating
    seen = [standing(Skill(r, 0.0)) for r in range(0, 2400, 5)]
    steps = [(s.league, s.stars) for s in seen]
    assert steps == sorted(steps) and steps[0] == (0, 0) and steps[-1] == (len(LEAGUES) - 1, STARS)
    assert {s for s in steps} == {(i, n) for i in range(len(LEAGUES)) for n in range(STARS + 1)}
    assert all(0.0 <= s.progress <= 1.0 for s in seen)
    assert standing(Skill(1500, 400)).league < standing(Skill(1500, 0.0)).league  # a first guess does not count for much yet
    assert standing(Skill(1500, 95)) == standing(Skill(1500, 0.0))  # but nobody stays below where they belong for good


def test_people_drop_out_of_a_league_but_not_for_a_single_round():
    gold, star = floors()[2], (floors()[2] - floors()[1]) / (STARS + 1)
    at = lambda rating, was: standing(Skill(rating, 90), was)[:2]
    assert at(gold + 1, 1) == (2, 0) and at(gold - 0.4 * star, 2) == (2, 0)
    assert at(gold - 0.4 * star, 1) == (1, STARS), "who comes from below has to get there first"
    assert at(gold - 0.6 * star, 2) == (1, STARS) and at(200, 2)[0] == 0


def test_codes():
    code = sec.new_code()
    secret = sec.read_code(code)
    assert len(code) == 19 and len(secret) == sec.BYTES and sec.write_code(secret) == code
    assert sec.read_code(code.lower().replace("-", " ")) == secret
    assert sec.read_code("") is None and sec.read_code(code[:-1]) is None and sec.read_code(code[:-1] + "*") is None
    assert len({sec.new_code() for _ in range(100)}) == 100


def test_players_end_up_in_the_league_where_they_belong():
    off = []
    for level in range(1, 11):
        true, dice = levels()[level - 1].rating, random.Random(level)
        for _ in range(8):
            there = standing(play(true, fresh(), 70, dice)[0])
            where = standing(Skill(true, 0.0))
            off.append((there.league - where.league) * (STARS + 1) + there.stars - where.stars)
    assert abs(sum(off) / len(off)) < 0.8 and sum(abs(o) <= 2 for o in off) > 0.85 * len(off)


def test_a_robot_can_climb_in_real_matches():
    from training.climb import climb, summary

    found = climb((9, 1, 2))
    assert len(found) >= 2 and all(r["level"] == 9 for r in found) and found[-1]["unsure"] < 320
    assert summary([found])["climbs"] == 1


def test_accounts(tmp_path):
    path = str(tmp_path / "players.db")
    secret = sec.read_code(sec.new_code())
    who, known = sec.label(secret), sec.digest(secret)
    book = acc.Accounts(path)
    name = acc.draw_name(random.Random(1))
    me = book.open(who, known, name, young=True)
    assert me.name == name and me.young and me.new and me.skill == fresh(True)
    assert book.set_young(me, False).skill == fresh() and book.set_young(me, True) == me
    assert book.open(who, known, "Other Name").number == me.number  # the same one again
    with pytest.raises(ValueError):
        book.open(who, "0" * 64, name)  # knowing whose it is does not open it
    assert book.check(who, "q1", sec.answer(known, "q1")) == me
    assert book.check(who, "q2", sec.answer(known, "q1")) is None and book.check(who, "q1", None) is None and book.check(who, "q1", sec.answer("0" * 64, "q1")) is None
    assert book.check("0" * 32, "q1", sec.answer("0" * 64, "q1")) is None and book.check(None, "q1", "") is None
    for i in range(acc.KEEPS + 20):
        me = book.played(me, Skill(900 + i, 80), i % 3 == 0)
    book.close()
    book = acc.Accounts(path)
    again = book.find(who)
    assert again == me and again.rounds == acc.KEEPS + 20 and again.league >= 1
    assert len(book.history(me)) <= acc.KEEPS
    assert set(me.shown()) == {"name", "young", "rounds", "won", "league", "number", "stars", "of", "progress", "rating", "guess"}
    book.forget(me)
    assert book.find(who) is None and book.history(me) == []


def test_names_are_only_made_of_words_from_the_list(tmp_path):
    lists = acc.names()
    assert len(set(lists["first"])) * len(set(lists["last"])) > 2000
    assert all(acc.fitting(acc.draw_name()) for _ in range(50))
    assert not any(map(acc.fitting, ("Peter Pan", "", None, 5, "Sgt", "Sgt Spike Rex", "sgt spike")))
    book = acc.Accounts(str(tmp_path / "p.db"))
    assert acc.fitting(book.open("b" * 32, "a" * 64, "Something rude").name)
    with pytest.raises(ValueError):
        book.open("b" * 32, "not a digest", "Sgt Spike")


def test_level_ratings_can_be_found_from_results():
    from training.levels import jobs, summary

    dice, true, side = random.Random(3), [0, 140, 290, 430, 560, 690, 800, 890, 960, 1020], 60
    played = []
    for a, b, _ in jobs(300, 1):
        n = [dice.random() < chance(true[a - 1], true[b - 1], side) for _ in range(5)]
        d = [dice.random() < chance(0.5 * true[a - 1], 0.5 * true[b - 1]) for _ in range(15)]
        played.append({"a": a, "b": b, "rounds": [sum(n), 5 - sum(n)], "tags": [sum(d), 15 - sum(d)]})
    found = summary(played)
    assert found["ratings"] == sorted(found["ratings"]) and found["attackers"] == pytest.approx(side, abs=40)
    assert [r - found["ratings"][6] for r in found["ratings"]] == pytest.approx([t - true[6] for t in true], abs=90)
    assert found["duels"] == pytest.approx(0.5, abs=0.12)
