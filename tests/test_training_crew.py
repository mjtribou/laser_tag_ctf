"""Matches are shared with other computers, which may come and go."""
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from game.commander.point_features import POINTS
from game.commander.policy import layers, save
from training import crew as crew_module
from training.crew import Crew, help_out
from training.match import Setup
from training.rollout import Game, Player, play

ROOT = Path(__file__).resolve().parents[1]


def _helper(door, workers=2):
    return subprocess.Popen([sys.executable, "-m", "training.crew", str(door), "--workers", str(workers), "--name", "neighbour"], cwd=ROOT)


@pytest.fixture
def door(tmp_path):
    return tmp_path / "door"


def test_helpers_come_and_go(door):
    """Nothing is lost when one is switched off in the middle of a match, and another comes later."""
    with Crew(0, kind=None, door=door) as crew:
        assert os.stat(door).st_mode & 0o077 == 0  # whoever gets in can run code here
        first, second = _helper(door), None
        try:
            done = []
            for result in crew.play([0.0] * 3 + [1.5] * 6, time.sleep):
                done.append(result)
                if len(done) == 4:
                    first.send_signal(signal.SIGKILL)
                    second = _helper(door)
            assert len(done) == 9
            assert sorted(crew.play([1, 4, 9], math.sqrt)) == [1, 2, 3]
        finally:
            first.kill()
            first.wait()
    assert second.wait(20) == 0  # it stops when the crew does


def test_matches_that_have_to_wait_let_others_go_first():
    """And they start as soon as they are told to look again."""
    done, open_ = [], threading.Event()
    with Crew(1, kind=None) as crew:
        def ready(n):
            return None if n < 0 and not open_.is_set() else abs(n)

        for n in crew.play([-9, 1, 4], math.sqrt, ready):
            done.append(n)
            if len(done) == 2:
                threading.Timer(0.2, lambda: (open_.set(), crew.look_again())).start()
    assert done == [1.0, 2.0, 3.0]


def test_a_helper_leaves_when_its_time_is_up(door, monkeypatch, capsys):
    monkeypatch.setattr(crew_module, "BEAT", 0.2)
    with Crew(1, kind=None, door=door) as crew:
        helper = threading.Thread(target=help_out, args=(str(door), 2, 0.02, "neighbour"))
        helper.start()
        assert len(list(crew.play([0.2] * 40, time.sleep))) == 40
        helper.join(10)
        assert not helper.is_alive()
    said = capsys.readouterr().out
    assert "neighbour is here to help" in said and "neighbour is done helping" in said


def test_a_silent_helper_is_not_waited_for(door, monkeypatch):
    """Such as one whose network cable was pulled out."""
    monkeypatch.setattr(crew_module, "BEAT", 0.2)  # of the second helper, which runs in this process
    with Crew(0, kind=None, door=door) as crew:
        silent, fresh = _helper(door), None
        try:
            done = []
            for result in crew.play([0.0] * 2 + [1.0] * 3, time.sleep):
                done.append(result)
                if len(done) == 2:
                    silent.send_signal(signal.SIGSTOP)
                    monkeypatch.setattr(crew_module, "GONE", 3.0)
                    fresh = threading.Timer(1.0, lambda: help_out(str(door), 2))
                    fresh.start()
            assert len(done) == 5
        finally:
            silent.kill()
            silent.wait()
    fresh.join(20)


def test_other_code_is_turned_away(door, monkeypatch, capsys):
    with Crew(1, kind=None, door=door):
        monkeypatch.setattr(crew_module, "fingerprint", lambda: "something else")
        with pytest.raises(SystemExit, match="not the same"):
            help_out(str(door), 1)


def test_a_match_is_the_same_wherever_it_is_played(door, tmp_path):
    dice = np.random.default_rng(3)
    file = tmp_path / "net.npz"
    weights = {}
    for name, (into, out) in layers(POINTS).items():
        weights[f"{name}.weight"], weights[f"{name}.bias"] = dice.normal(0, 0.1, (out, into)).astype(np.float32), np.zeros(out, np.float32)
    save(file, weights, {"name": "net"}, POINTS)
    game = Game(Setup("crossroads", None, None, seed=5, seconds=20.0, per_team=2), Player("net", str(file)), Player("Comet"), keep=(0,))
    here = play(game)
    with Crew(0, kind=None, door=door) as crew:
        helper = threading.Thread(target=help_out, args=(str(door), 1))
        helper.start()
        (there,) = crew.play([game])
    helper.join(20)
    assert there.game == game  # with the file by its name here
    assert there.result.score(0) == here.result.score(0) and there.decisions == here.decisions
    assert np.array_equal(there.traces[0].rewards, here.traces[0].rewards) and here.traces[0].values == there.traces[0].values
