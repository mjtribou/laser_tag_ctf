"""The league: who plays whom, what is kept, and that it goes on where it stopped."""
import json
import random
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from game.commander.scripted import PERSONALITIES
from training.match import Match, Setup
from training import journal
from training.plan import KINDS, setup
from training.ratings import rate, table
from training.rollout import Game, Player, play

torch = pytest.importorskip("torch")
from training.league import League, Lessons, Plan, State, Teacher  # noqa: E402
from training.learn import Recipe  # noqa: E402
from training.rewards import ROUND_STYLES, STYLES  # noqa: E402
from training.tournament import schedule  # noqa: E402


class HereAndNow:
    """Plays short matches in this process."""

    def __init__(self, seconds=6.0, arena="trench"):
        self.seconds, self.arena, self.games = seconds, arena, []

    def look_again(self):
        pass

    def play(self, games, ready=lambda g: g):
        from dataclasses import replace

        for g in games:
            while (now := ready(g)) is None:
                time.sleep(0.01)
            g = replace(now, setup=replace(g.setup, arena=self.arena, seconds=self.seconds, per_team=2))
            self.games.append(g)
            yield play(g)


# ---------- Ratings ----------
def test_ratings_find_who_is_stronger_and_know_when_they_are_unsure():
    dice, strength = random.Random(1), {"a": 200, "b": 0, "c": -200}
    results = []
    for _ in range(900):
        x, y = dice.sample("abc", 2)
        chance = 1 / (1 + 10 ** ((strength[y] - strength[x]) / 400))
        results.append((x, y, float(dice.random() < chance)))
    r = rate(results)
    assert all(abs(r[n].rating - strength[n]) < 3 * r[n].unsure for n in "abc") and r["a"].unsure < 25
    assert rate(results[:30])["a"].unsure > 2 * r["a"].unsure
    assert rate(results, anchors=["c"])["c"].rating == 0
    assert rate([("a", "b", 1.0)] * 5)["a"].rating < 400  # a few wins do not make anyone unbeatable


def _lost_on_two(n):
    import os

    if n == 2:
        os._exit(1)  # as if the machine had run out of memory
    return n


def test_a_lost_worker_does_not_stop_the_rest():
    from training.crew import Crew

    with Crew(2, patience=15.0, kind=None) as crew:
        assert set(crew.play(range(6), _lost_on_two)) == {0, 1, 3, 4, 5}
        assert set(crew.play([7, 8], _lost_on_two)) == {7, 8}


def test_the_table_adds_up():
    t = table([("a", "b", 1.0), ("b", "a", 1.0), ("a", "b", 0.5), ("a", "c", 0.0)])
    assert t["a"]["b"] == (0.5, 3) and t["b"]["a"] == (0.5, 3) and t["c"]["a"] == (1.0, 1)


# ---------- Matches ----------
def test_training_matches_vary_and_leave_arenas_for_testing():
    dice, kind = random.Random(1), KINDS["classic"]
    setups = [setup(dice) for _ in range(300)]
    assert {s.arena for s in setups} == set(kind.usual) and not set(kind.arenas) & set(kind.held_back)
    assert {setup(dice, kind="rounds").arena for _ in range(60)} == set(KINDS["rounds"].usual) == {"homestretch", "orbit", "undertow", "backstreets"}
    assert {setup(dice, kind="rounds", arenas=("wormhole",)).arena for _ in range(5)} == {"wormhole"}, "others only if asked for"
    assert {s.per_team for s in setups} == {4, 5, 6} and len({s.seed for s in setups}) == 300
    levels = [(s.skill["red"]["level"], s.skill["blue"]["level"]) for s in setups]
    assert min(r for r, _ in levels) < 0.4 < 0.8 < max(r for r, _ in levels)
    assert sum(abs(r - b) for r, b in levels) / 300 < 0.15  # but matches are fair


def test_tournaments_swap_sides_and_skills():
    games = schedule([Player("Hammer"), Player("Blitz"), Player("Viper", "x.npz")], ["trench", "canyon"], 2, 60, seed=1)
    assert len(games) == 3 * 2 * 2 * 2
    one, two = games[:2]
    assert (one.red, one.blue) == (two.blue, two.red) and one.setup.seed == two.setup.seed
    assert one.setup.skill["red"] == two.setup.skill["blue"]
    assert len(schedule([Player("Hammer"), Player("Blitz"), Player("Viper", "x.npz")], ["trench"], 1, 60, 1, only_mixed=True)) == 4


def test_a_logged_match_can_be_played_again(tmp_path):
    from training.match import Setup
    from training.rollout import Game

    played = play(Game(Setup("trench", seed=9, seconds=20, skill={"red": {"level": 0.9, "spread": 0.1}, "blue": {"level": 0.3, "spread": 0.1}}),
                       Player("Ghost"), Player("Blitz")))
    journal.add(tmp_path / "m.jsonl", journal.match_entry(played, round=3))
    with open(tmp_path / "m.jsonl", "a") as f:
        f.write('{"half": ')  # as when looking at a run that is going on
    (entry,) = journal.read(tmp_path / "m.jsonl")
    assert play(journal.game_of(entry)).result == played.result and entry["round"] == 3
    assert (tmp_path / "m.jsonl").stat().st_size < 1200


# ---------- The league ----------
@pytest.fixture
def league(tmp_path):
    torch.manual_seed(1)
    league = League(tmp_path / "run", Plan(matches=4), Recipe(rounds=1, size=64), seed=1)
    league.begin(None)
    return league


def test_from_school_to_the_league_and_back_after_a_stop(league):
    crew = HereAndNow()
    league.round(crew)
    assert league.state.learners[0].updates == 0  # that comes while the next round is played
    league.learn()
    assert [x.name for x in league.state.learners] == ["Rookie"] and league.state.learners[0].updates == 1
    league.learn()
    assert league.state.learners[0].updates == 1  # once is enough
    league.graduate()
    assert [x.name for x in league.state.learners] == list(STYLES) and [p["name"] for p in league.state.past] == ["Rookie-1"]
    league.round(crew)
    league.learn()
    assert all(x.updates == 1 for x in league.state.learners)

    again = League(league.folder, league.plan, league.recipe, seed=1)
    assert again.state == league.state
    for name, net in league.nets.items():
        assert all((again.nets[name].weights()[k] == v).all() for k, v in net.weights().items())
        assert again.optimisers[name].state_dict()["state"][0]["step"] == league.optimisers[name].state_dict()["state"][0]["step"]
    again.round(crew)
    again.learn()
    assert again.state.round == 3
    entries = list(journal.read(league.folder / "matches.jsonl"))
    assert len(entries) == 12 and {e["round"] for e in entries} == {1, 2, 3}
    updates = list(journal.read(league.folder / "updates.jsonl"))
    assert len(updates) == 9 and {"reward", "style", "openness", "explained", "habits"} <= set(updates[0])
    again.report()
    assert "Hammer" in json.loads((league.folder / "ratings.json").read_text()) or entries


def test_a_league_goes_on_as_fast_as_it_is_told_to(league):
    league.round(HereAndNow())
    league.learn()
    slower = League(league.folder, league.plan, Recipe(rate=league.recipe.rate / 10), seed=1)
    (optimiser,) = slower.optimisers.values()
    assert [g["lr"] for g in optimiser.param_groups] == [league.recipe.rate / 10]
    assert optimiser.state_dict()["state"][0]["step"] > 0  # it still knows the rest


def test_nobody_plays_before_they_have_learned_from_the_last_round(league):
    league.graduate()
    league.round(HereAndNow(4.0))
    crew = HereAndNow(4.0)
    league.round(crew)
    latest = {x.name: x.file for x in league.state.learners}
    met = [p for g in crew.games for p in (g.red, g.blue) if p.name in latest]
    assert met and all(p.file == latest[p.name] and p.file.endswith("-0001.npz") for p in met)
    assert {u["round"] for u in journal.read(league.folder / "updates.jsonl")} == {1}


def test_an_error_while_learning_is_not_lost(league, monkeypatch):
    league.round(HereAndNow(4.0))
    monkeypatch.setattr(league, "_teach", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        league.round(HereAndNow(4.0))


def test_tough_opponents_come_up_more_often(league):
    league.graduate()
    viper = league.state.learners[0]
    for name in PERSONALITIES:
        for _ in range(50):
            league._note("Viper", name, 0.0 if name == "Spider" else 1.0)
    met = Counter(league._tough("Viper", list(PERSONALITIES)) for _ in range(500))
    assert met.most_common(1)[0][0] == "Spider" and met["Spider"] > 250 and len(met) == len(PERSONALITIES)
    kinds = Counter()
    for _ in range(600):
        you, live = league.opponent(viper)
        kinds["live" if live else "past" if you.file else "scripted"] += 1
        assert not live or you.name in STYLES
    assert 0.38 < kinds["live"] / 600 < 0.52 and 0.23 < kinds["past"] / 600 < 0.37
    league.plan = Plan(live=0.0, past=0.0)  # only scripted ones
    assert not any(league.opponent(viper)[0].file for _ in range(100))


def test_only_the_strongest_older_copies_are_met(league):
    league.graduate()
    league.plan = Plan(live=0.0, past=1.0, strongest=3)
    viper = league.state.learners[0]
    viper.frozen, mine = 1, "Viper-1"
    league.state.past += [{"name": mine, "file": "x.npz", "of": "Viper"}] + [{"name": f"Old-{n}", "file": "x.npz", "of": "Old"} for n in range(10)] + [{"name": "New", "file": "x.npz", "of": "Old"}]
    for n in range(10):
        for k in range(60):
            league._note(league.state.learners[k % 4].name, f"Old-{n}", float(k // 4 % 10 >= n))  # the higher the number, the stronger
    assert {"Old-7", "Old-8", "Old-9", "New"} <= set(league._rivals()) and not {f"Old-{n}" for n in range(7)} & set(league._rivals())
    met = Counter(league.opponent(viper)[0].name for _ in range(400))
    assert met[mine] > 60 and met["New"] and met["Old-9"] and not met["Old-0"], "and its own last copy, to see whether it has got better"


def test_a_few_lucky_matches_do_not_make_a_copy_the_best():
    from training import report

    dice, matches = random.Random(3), []

    def play(me, you, chance, count, **file):
        for _ in range(count):
            won = dice.random() < chance
            matches.append({"round": 1, "stage": "league", "arena": "a", "red": {"name": me, **file}, "blue": {"name": you, **({"file": "g"} if you.startswith("Viper-") else {})},
                            "captures": [int(won), int(not won)]})

    play("Viper", "Comet", 0.3, 2000, file="early")
    play("Viper", "Viper-1", 0.35, 1000, file="early")
    play("Viper", "Comet", 0.75, 900, file="late")
    play("Viper", "Viper-2", 0.0, 3, file="late")
    rated = report._rated(matches, 903, ["Comet"])
    assert set(rated) == {"Viper", "Viper-1", "Viper-2", "Comet"}
    assert 150 < rated["Viper"].rating < 230 and -110 < rated["Viper-1"].rating < 40, "judged by matches from before, against who Viper was then"
    assert rated["Viper-1"].unsure < 60 < rated["Viper-2"].unsure and rated["Viper-1"].matches == 1000


def test_a_copy_is_kept_when_it_beats_the_last_one(league):
    league.graduate()
    viper = league.state.learners[0]
    league._freeze(viper)
    viper.updates = 10
    traces = [play(g).traces for g in [next(iter(league.draw()))]]
    trace = next(iter(traces[0].values()))
    lessons = lambda: Lessons(1, {"Viper": [trace]}, [], {"Viper": 1.0})  # noqa: E731
    league._teach([viper], lessons())
    assert viper.frozen == 1  # no better than its last copy
    for _ in range(40):
        league._note("Viper", "Viper-1", 1.0)
    league._teach([viper], lessons())
    assert viper.frozen == 2 and State.read  # and now it is


def test_the_report_is_one_page_with_everything_in_it(league):
    from training import report

    league.round(HereAndNow(4.0))
    league.learn()
    league.graduate()
    league.round(HereAndNow(4.0))
    league.learn()
    page = report.write(league.folder, league.folder / "report.html").read_text()
    data = report.collect(league.folder)
    assert "/*DATA*/null" not in page and "://" not in page.replace("http://www.w3.org/2000/svg", "")
    assert data["matches"] == 8 and set(data["lines"]) == {"Rookie", *STYLES} and data["rounds"] == 2 and data["school"] is not None

    # With a file of numbers beside it, for pages that are open to keep up with
    out = report.write(league.folder, league.folder / "live.html", live={"every": 60.0, "ends": None})
    assert json.loads((league.folder / "live.json").read_text())["live"] == {"every": 60.0, "ends": None, "file": "live.json"}
    assert '"file":"live.json"' in out.read_text()
    marked = report.write(league.folder, league.folder / "marked.html", marks=[["0.5", "new rules"]]).read_text()
    assert '"marks":[[0.5,"new rules"]]' in marked and all("new_orders" in u for us in data["lines"].values() for u in us)


def test_the_report_shows_rounds_won_through_time():
    from training import report

    def match(n, me, you, won, lost):
        return {"round": n, "red": {"name": me, "file": "x.npz"}, "blue": {"name": you}, "captures": [won, lost]}

    hours = {n: n / 10 for n in range(1, 41)}
    matches = [match(n, "Viper", "Comet", *((0, 10) if n <= 20 else (10, 0))) for n in range(1, 41)] + [match(5, "Viper", "Warden", 3, 2)]
    won = report._won(matches, hours)
    line = won["Viper"]["Comet"]
    assert set(won["Viper"]) == {"Comet"}  # five rounds say nothing about the other
    assert line[0][1] == 0.0 and line[-1] == [4.0, 1.0, 100] and [v for _, v, _ in line] == sorted(v for _, v, _ in line)
    assert report._speed(matches, hours)[4][1] == pytest.approx(2 / 6, abs=0.05)


def test_a_league_for_rounds(tmp_path):
    """From school to the league, with networks, opponents and styles of its own."""
    from game.commander.point_scripted import POINT_PERSONALITIES
    from game.commander.policy import load

    torch.manual_seed(1)
    crew = HereAndNow(arena="crossroads")
    league = League(tmp_path / "run", Plan(matches=4), Recipe(rounds=1, size=64), seed=1, kind="rounds")
    league.begin(None)
    league.round(crew)
    league.learn()
    league.graduate()
    assert [x.name for x in league.state.learners] == list(ROUND_STYLES)
    again = League(league.folder, league.plan, league.recipe, seed=1)  # the kind of game is written down
    again.save()
    again.round(crew)
    assert all(load(x.file)[1]["version"] == 2 for x in again.state.learners)
    scripted = {p.name for g in crew.games for p in (g.red, g.blue) if not p.file}
    assert scripted <= set(POINT_PERSONALITIES)


def test_robots_learn_where_to_look_alongside(tmp_path):
    from game.reflexes import load
    from training.crew import _files

    league = League(tmp_path / "run", Plan(matches=6, reflexes=1.0), Recipe(rounds=1, size=64), seed=1, kind="rounds")
    league.begin(None)
    crew = HereAndNow(8.0, "crossroads")
    league.round(crew)
    league.round(crew)  # and learn from the first
    assert league.state.reflex_updates == 1 and league.state.reflex.endswith("reflex-0001.npz")
    log = [json.loads(line) for line in (league.folder / "reflex.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["choices"] > 100 and log[0]["looks"]["usual"] > 0.7
    used = [g.reflexes for g in crew.games]
    assert all(any(f) for f in used) and {all(f) for f in used} == {True, False}
    assert all(set(filter(None, g.reflexes)) <= set(_files(g)) for g in crew.games)  # helpers need them
    entry = next(e for e in journal.read(league.folder / "matches.jsonl") if "reflexes" in e)
    assert journal.game_of(entry).reflexes == tuple(entry["reflexes"])

    before, league.lessons = league.apprentice.net.weights(), None
    league.save()
    again = League(league.folder, league.plan, league.recipe, seed=1)
    assert all((again.apprentice.net.weights()[k] == v).all() for k, v in before.items()) and set(load(again.state.reflex)) == set(before)
    assert League(league.folder, Plan(matches=6), league.recipe, seed=1).draw()[0].reflexes == ("", "")


def test_a_run_from_before_robots_had_one_agent_goes_on(tmp_path):
    league = League(tmp_path / "run", Plan(matches=6), Recipe(rounds=1, size=64), seed=1, kind="rounds")
    league.begin(None)
    league.save()
    file = league.folder / "league.json"
    file.write_text(json.dumps({**json.loads(file.read_text()), "fighter": "a.npz", "fighter_updates": 9, "duel": "", "duel_updates": 0}))
    again = League(league.folder, Plan(matches=6, reflexes=1.0), league.recipe, seed=1)
    assert again.state.reflex.endswith("reflex-0000.npz") and again.state.round == league.state.round


def test_robots_that_are_sure_of_themselves_do_not_learn(tmp_path):
    from training.rollout import as_setup

    league = League(tmp_path / "run", Plan(matches=6, reflexes=1.0, sure=True), Recipe(rounds=1, size=64), seed=1, kind="rounds")
    league.begin(None)
    before = league.apprentice.net.weights()
    crew = HereAndNow(8.0, "crossroads")
    league.round(crew)
    league.round(crew)
    assert all(g.sure and as_setup(g).reflexes["warmth"] == 0.0 for g in crew.games)
    assert league.state.reflex_updates == 0 and all((league.apprentice.net.weights()[k] == v).all() for k, v in before.items())
    log = [json.loads(line) for line in (league.folder / "reflex.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["sure"] and log[0]["choices"] > 100 and len(log[0]["won"]) == 2
    entry = next(e for e in journal.read(league.folder / "matches.jsonl") if "reflexes" in e)
    assert journal.game_of(entry).sure
    assert not any(g.sure for g in League(league.folder, Plan(matches=6, reflexes=1.0), league.recipe, seed=1).draw())


def test_one_side_learns_to_attack_and_the_other_to_defend(tmp_path):
    """Each has networks of its own, and meets only the other."""
    from game.commander.policy import load
    from game.constants import TEAM_BLUE, TEAM_RED
    from training import report
    from training.rewards import ASSAULT_STYLES

    torch.manual_seed(1)
    crew = HereAndNow(12.0, "saltmarket")
    league = League(tmp_path / "run", Plan(matches=12, live=0.3, past=0.3), Recipe(rounds=1, size=64), seed=1, kind="assault")
    league.begin_sides(None, together=True)
    league.round(crew)
    side = {name: style.side for name, style in ASSAULT_STYLES.items()}
    for g in crew.games + league.draw():
        for team, player in ((TEAM_RED, g.red), (TEAM_BLUE, g.blue)):
            assert not player.file or side[player.name.partition("-")[0]] == team
            assert team not in g.keep or player.name in side
    assert {len(g.keep) for g in crew.games} == {1, 2}
    before = {n: net.weights() for n, net in league.nets.items()}
    league.learn()
    after = {n: net.weights() for n, net in league.nets.items()}
    attack, defend = (max((n for n in side if side[n] == team), key=lambda n: (before[n]["bot1.weight"] != after[n]["bot1.weight"]).mean()) for team in (TEAM_RED, TEAM_BLUE))
    assert all((before[n]["bot1.weight"] != after[n]["bot1.weight"]).any() for n in (attack, defend))
    for n in side:  # those on a side share what they know
        assert (after[n]["bot1.weight"] == after[attack if side[n] == TEAM_RED else defend]["bot1.weight"]).all()
    assert (after[attack]["bot1.weight"] != after[defend]["bot1.weight"]).any()

    again = League(league.folder, league.plan, league.recipe, seed=1)
    assert set(again.optimisers) == {"attackers", "defenders"} and all((again.nets[n].weights()["bot1.weight"] == after[n]["bot1.weight"]).all() for n in side)
    again.round(HereAndNow(12.0, "quayside"))
    again.learn()
    data = report.collect(league.folder)
    assert data["kind"] == "assault" and data["sides"]["Attackers"] == ["Raider", "Legion", "Phantom"] and set(data["balance"]["lines"]) == {"learned", "rush"}
    assert all(n.split()[-1] in ("attacks", "defends") for n in data["scripted"]) and "both flags" not in " ".join(data["scripted"].values()) and load(league.state.learners[0].file)[1]["name"] == "Raider"

    # Another run can go on with them, and those of a side still share.
    new = League(tmp_path / "new", Plan(matches=6), Recipe(), kind="assault")
    new.take_over(league.folder, together=True)
    assert [x.name for x in new.state.learners] == [x.name for x in league.state.learners] and new.state.shared
    assert all((new.nets[n].weights()[k] == v).all() for n, net in again.nets.items() for k, v in net.weights().items())



def test_a_page_can_leave_out_what_was_played_under_other_rules(tmp_path):
    from training import report

    def match(number, captures):
        return {"round": number, "arena": "quayside", "red": {"name": "Comet"}, "blue": {"name": "Hawk", "file": "h.npz"}, "captures": captures,
                "tags": [1, 1], "habits": [{}, {}], "decisions": [1, 1], "ranges": {}, "stage": "league"}

    for number in (1, 2, 3, 4):
        journal.add(tmp_path / "updates.jsonl", {"round": number, "hours": number / 10, "learner": "Hawk"})
        for _ in range(5):
            journal.add(tmp_path / "matches.jsonl", match(number, [4, 0] if number < 3 else [1, 3]))
    assert report.collect(tmp_path)["balance"]["arenas"]["rush"]["all"][0] == 0.625
    data = report.collect(tmp_path, since=3)
    assert data["balance"]["arenas"]["rush"]["all"][0] == 0.25 and data["recent"] == 10 and data["matches"] == 20
    assert [r["name"] for r in data["ratings"]][0] == "Hawk"


def test_students_copy_only_rounds_that_were_won():
    from training.imitate import won
    from training.rollout import Trace

    trace = Trace(rounds=[1, 1, 1, 2, 2, 3], rewards=[0.1, 0.5, 0.4, 0.3, -1.3, 0.2])
    assert won(trace).tolist() == [1, 1, 1, 0, 0, 0]


def test_tournaments_between_attackers_and_defenders_keep_everyone_on_their_side():
    who = [Player("Comet"), Player("Raider", "a.npz"), Player("Hawk-0003", "b.npz")]
    games = schedule(who, ["terraces"], 1, 60.0, 1, only_mixed=True, kind="assault")
    assert {(g.red.name, g.blue.name) for g in games} == {("Raider", "Comet"), ("Raider", "Hawk-0003"), ("Comet", "Hawk-0003")}


def _met(won, rounds=40, each=20, red="Raider", blue="Hawk"):
    """Return matches between two learners, where the attacker wins a round with the chance that ``won`` gives for each round of training."""
    dice = np.random.default_rng(3)
    return [{"round": r, "red": {"name": red, "file": f"{red}-{r:04}.npz"}, "blue": {"name": blue, "file": f"{blue}-{r:04}.npz"}, "captures": [a := int(dice.binomial(6, won(r))), 6 - a]}
            for r in range(1, rounds + 1) for _ in range(each)]


def test_the_report_shows_learners_against_each_other():
    from training import report

    hours = {r: r / 10 for r in range(1, 41)}
    still, moving = _met(lambda r: 0.5), _met(lambda r: 0.35 + r / 130, blue="Spider")
    others = [{**e, "blue": other} for e in still[:50] for other in ({"name": "Hawk-3", "file": "x.npz"}, {"name": "Viper defends"})]
    out = report._meetings(still + moving + others, hours)
    even, rising = (out["pairs"]["Raider"][n] for n in ("Hawk", "Spider"))
    assert set(out["pairs"]) == {"Raider"} and set(out["pairs"]["Raider"]) == {"Hawk", "Spider"}, "no older copies, and nobody with a script"
    assert not even["moved"] and rising["moved"] and out["moved"] and out["stretches"]
    assert even["line"][0][0] == pytest.approx(0.4) and even["line"][-1][2] == 10 * 20, "from when there are enough matches, over the last ten rounds"
    assert all(abs(share - 0.5) < 0.1 and 0.01 < margin < 0.08 for _, share, _, margin in even["line"])
    assert rising["line"][-1][1] - rising["line"][0][1] > 0.15
    assert not report._meetings(still, hours)["moved"] and report._meetings(still[:20], hours)["pairs"] == {}


def test_luck_alone_rarely_counts_as_moving():
    from training import report

    dice = np.random.default_rng(5)
    for free in (3, 7, 60):
        said = np.mean([report._beyond_luck(x, free) for x in dice.chisquare(free, 4000)])
        assert 0.004 < said < 0.018, (free, said)
    assert not report._beyond_luck(0.0, 0) and report._beyond_luck(40.0, 7)


def test_the_report_tells_who_has_learned():
    """Attackers who get better while defenders stay as they are, in a league that has everyone play the hard ones more often."""
    from training import report

    dice, hours, matches = np.random.default_rng(4), {r: r / 10 for r in range(1, 41)}, []
    sides, easy = [["Raider", "Legion"], ["Bastion", "Hawk"]], "Hawk"

    def play(r, red, blue, chance, count):
        for _ in range(count):
            won = int(dice.binomial(6, chance))
            matches.append({"round": r, "red": dict(zip(("name", "file"), red)), "blue": dict(zip(("name", "file"), blue)), "captures": [won, 6 - won]})

    for r in range(1, 41):
        for a in sides[0]:
            for b in sides[1]:
                now, then, plus = 0.4 + r / 200, 0.4, 0.2 if b == easy else 0.0
                newest = [(a, f"w/{a}-{r:04}.npz"), (b, f"w/{b}-{r:04}.npz")]
                play(r, *newest, now + plus, 12)
                play(r, newest[0], (f"{b}-old", f"olds/before_{b}-0109.npz"), now + plus, 1 if b == easy else 8)
                play(r, (f"{a}-old", f"olds/before_{a}-0109.npz"), newest[1], then + plus, 4)
                play(r, newest[0], (f"{b}-3-old", f"olds/before_{b}-0054.npz"), 0.0, 4)
                if r > 20:
                    play(r, newest[0], (f"{b}-1", f"w/{b}-0018.npz"), now + plus, 2)
    out = report._then_and_now(matches, hours, sides)
    assert out["versions"] == [["old", 0.0], ["1", 1.8], ["now", None]] and out["first"] == 0.0, "nothing from runs before this one but what it began with"
    attackers, defenders = (s["rows"]["all"] for s in out["sides"])
    assert abs(attackers["old"][0] - attackers["now"][0]) < 0.04 and attackers["old"][0] == pytest.approx(0.65, abs=0.03), "the easy one counts as much as the other"
    assert defenders["old"][0] - defenders["now"][0] == pytest.approx(0.15, abs=0.04) and defenders["old"][1] < 0.04
    assert out["sides"][1]["rows"]["Hawk"]["now"][0] < 0.3 < out["sides"][1]["rows"]["Bastion"]["now"][0]
    then, now = (out["sides"][1][k] for k in ("then", "now"))
    assert then[0][0] == 2.0 and then[-1][0] == 4.0 and now[-1][1] < now[0][1] - 0.05 and abs(then[-1][1] - then[0][1]) < 0.06
    assert report._then_and_now([m for m in matches if "-" not in m["red"]["name"] + m["blue"]["name"]], hours, sides) == {}, "no older copies"


def test_only_one_side_learns(tmp_path):
    """Attackers who look for what beats defenders that stay as they are."""
    from game.constants import TEAM_RED

    torch.manual_seed(1)
    first = League(tmp_path / "run", Plan(matches=6), Recipe(rounds=1, size=64), seed=1, kind="assault")
    first.begin_sides(None, True)
    league = League(tmp_path / "still", Plan(matches=6, live=1.0, past=0.0, only=TEAM_RED), Recipe(rounds=1, size=64, taste=0.0), seed=1, kind="assault")
    league.take_over(first.folder, together=True)
    was = {x.name: x.file for x in league.state.learners}
    games = league.draw()
    assert all(g.keep == (TEAM_RED,) and g.red.name in ("Raider", "Legion", "Phantom") and g.blue.file == was[g.blue.name] for g in games)
    league.round(HereAndNow(4.0, "terraces"))
    league.learn()
    now = {x.name: (x.file, x.updates) for x in league.state.learners}
    assert all(now[n][1] == 1 and now[n][0] != was[n] for n in ("Raider", "Legion", "Phantom"))
    assert all(now[n] == (was[n], 0) for n in ("Bastion", "Spider", "Hawk"))
    entries = [{"red": {"name": "Raider"}, "blue": {"name": "Hawk"}, "captures": [3, 1]}, {"red": {"name": "Raider"}, "blue": {"name": "Comet"}, "captures": [0, 4]}]
    assert league._against_still(entries).startswith("attackers learn, 75.0% of 4 rounds")


def test_the_sides_take_turns_to_learn(tmp_path):
    from game.constants import TEAM_BLUE, TEAM_RED

    torch.manual_seed(1)
    league = League(tmp_path, Plan(matches=6, live=1.0, past=0.0, turns=2), Recipe(rounds=1, size=64, taste=0.0), seed=1, kind="assault")
    league.begin_sides(None, True)
    attackers = {x.name for x in league.state.learners if league.side(x.name) == TEAM_RED}
    for number, side in ((1, TEAM_BLUE), (2, TEAM_BLUE), (3, TEAM_RED), (4, TEAM_RED), (5, TEAM_BLUE)):
        was = {x.name: x.updates for x in league.state.learners}
        assert all(g.keep == (side,) for g in league.draw())
        league.round(HereAndNow(4.0, "terraces"))
        league.learn()
        assert {x.name for x in league.state.learners if x.updates > was[x.name]} == ({*was} - attackers if side == TEAM_BLUE else attackers), number


def test_sharper_commanders_choose_as_with_less_warmth(tmp_path):
    from game.commander.plans import LAYOUT
    from game.commander.policy import command, learned, load
    from training.upgrade import sharper

    def played(weights, warmth):
        said, chief = [], command("Raider", weights, LAYOUT.version, 3, warmth=warmth, mirror=False)
        note = chief.note
        chief.note = lambda view, actions, likely, value: (said.append((actions, likely, value)), note(view, actions, likely, value))
        Match(Setup("terraces", chief, "Hawk", seed=2, seconds=20.0, pauses=False)).run()
        return said

    weights, _ = load(learned(side="attack")["Raider"])
    some, same = played(weights, 0.7), played(sharper(weights, 0.7), 1.0)
    assert len(some) == len(same) > 5
    for (a, p, v), (b, q, w) in zip(some, same):
        assert np.array_equal(a, b) and np.allclose(p, q, atol=1e-3) and v == pytest.approx(w, abs=1e-4)


def test_training_takes_fewer_steps_and_says_so():
    made = setup(random.Random(1), kind="assault")
    assert made.hz == 30 and Setup().hz == 60
    played = play(Game(replace(made, seconds=5.0), Player("Convoy"), Player("Warden")))
    entry = json.loads(json.dumps(journal.match_entry(played)))
    assert entry["hz"] == 30 and journal.game_of(entry).setup.hz == 30
    del entry["hz"]
    assert journal.game_of(entry).setup.hz == 60  # from before


@pytest.mark.parametrize("overlap", [False, True])
def test_matches_wait_for_those_who_still_learn_unless_rounds_overlap(tmp_path, overlap):
    league = League(tmp_path, Plan(matches=4, live=1.0, past=0.0, overlap=overlap), Recipe(rounds=1, size=64, taste=0.0), seed=1, kind="assault")
    league.begin_sides(None, together=True)
    teacher = Teacher(league)
    game, mine = league.draw()[0], {x.name: x for x in league.state.learners}
    teacher._done = {}  # as if they had only just begun
    found = teacher.ready(game)
    assert (found is not None) is overlap
    if overlap:
        assert found.red.file == mine[game.red.name].file and Path(found.red.file).exists()
    teacher._done = dict(mine)
    assert teacher.ready(game) is not None


def test_the_report_says_whose_turn_it_was_to_learn():
    from training.report import _turns

    sides = [["Raider", "Legion"], ["Hawk"]]
    updates = [{"round": n, "hours": n / 10, "learner": who} for n, names in enumerate((["Hawk"], ["Hawk"], ["Raider", "Legion"], ["Raider", "Legion"], ["Hawk"]), 1) for who in names]
    assert _turns(updates, sides) == [[0.0, 1], [0.2, 0], [0.4, 1]]
    assert _turns(updates[:2], sides) == [] and _turns([], sides) == []
    assert _turns([*updates, {"round": 5, "hours": 0.5, "learner": "Raider"}], sides) == []  # both at once
