"""Moving at once on your own computer, and agreeing with the server afterwards.

The client splits its movement into numbered moves of 1/60 s. It carries each
one out straight away and sends it to the server, which carries out the same
moves in the same order and reports where the player ended up. Both use
player_movement.py and arena_features.py, so they normally agree exactly. When
they do not, say because another player got in the way, the client takes the
server's word, redoes the moves the server has yet to see, and blends the
difference away.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Deque, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from game.arena_features import ArenaFeatures
from game.player_movement import PlayerMover

MOVE_HZ = 60.0
MOVE_DT = 1.0 / MOVE_HZ
JUMP, WALK, CROUCH = 1, 2, 4


class Move(NamedTuple):
    number: int
    strafe: float
    forward: float
    yaw: float  # degrees
    keys: int  # JUMP, WALK and CROUCH added together


STANDING_STILL = Move(-1, 0.0, 0.0, 0.0, 0)


@dataclass
class MoverState:
    """Everything that decides where a player's next move takes them."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    on_ground: bool = True
    warped: bool = False


def carry_out(move: Move, mover: PlayerMover, features: ArenaFeatures, at: Any, motion: Any) -> list:
    """Do one move. The server and the clients must both come through here."""
    mover.step(
        at, motion, move.strafe, move.forward, math.radians(move.yaw), MOVE_DT,
        jump=bool(move.keys & JUMP), walk=bool(move.keys & WALK), crouch=bool(move.keys & CROUCH),
    )
    return features.apply(at, motion)


# ---------- Server ----------
class MoveQueue:
    """The moves a client has sent and the server has not carried out yet.

    A player only moves when a move arrives, so a late one changes nothing but
    its timing, and several that arrive together are caught up at once. The
    number of moves is limited to the time that has really passed.
    """

    MOST_AT_ONCE = 30.0  # moves saved up for catching up: half a second
    ALLOWANCE = 1.02  # clocks differ slightly, so allow a little more than real time
    MOST_WAITING = 6  # moves that may wait for time to pass; older ones are skipped
    SILENCE = 0.5  # seconds without moves before a player stops where they are, or falls
    MOST_IN_MESSAGE = 120

    def __init__(self, now: float) -> None:
        self.done = -1  # number of the last move carried out or skipped
        self.skipped = 0  # for lack of time, or because they came too late
        self._waiting: Deque[Move] = deque()
        self._newest = -1
        self._saved = self.MOST_WAITING
        self._checked = self._heard = now

    def add(self, moves: Any, now: float) -> None:
        """Add moves from an untrusted client message."""
        if not isinstance(moves, list):
            return
        for raw in moves[: self.MOST_IN_MESSAGE]:
            try:
                number, strafe, forward, yaw, keys = raw
                move = Move(int(number), float(strafe), float(forward), float(yaw), int(keys))
            except (TypeError, ValueError, OverflowError):
                continue
            if move.number <= self._newest or not all(map(math.isfinite, move[1:4])):
                continue
            self._newest = move.number
            self._waiting.append(
                move._replace(strafe=max(-1.0, min(1.0, move.strafe)), forward=max(-1.0, min(1.0, move.forward)))
            )
            self._heard = now

    def take(self, now: float) -> List[Move]:
        """Return the moves to carry out this tick."""
        passed = max(0.0, now - self._checked)
        self._checked = now
        self._saved = min(self.MOST_AT_ONCE, self._saved + passed * MOVE_HZ * self.ALLOWANCE)
        if not self._waiting:
            if now - self._heard > self.SILENCE and self._saved >= 1.0:
                self._saved -= 1.0
                return [STANDING_STILL]
            return []
        ready = [self._waiting.popleft() for _ in range(min(len(self._waiting), int(self._saved)))]
        self._saved -= len(ready)
        while len(self._waiting) > self.MOST_WAITING:
            self.done = self._waiting.popleft().number
            self.skipped += 1
        if ready:
            self.done = max(self.done, ready[-1].number)
        return ready

    def skip_all(self, now: float) -> None:
        """Forget the waiting moves, as for a player who is out."""
        self.done = self._newest
        self._waiting.clear()
        self._checked = self._heard = now  # they have yet to hear that they are back


def own_state(queue: MoveQueue, at: Any, motion: Any) -> Dict[str, Any]:
    """Return what a client needs to check its prediction against."""
    return {
        "done": queue.done,
        "at": [at.x, at.y, at.z, motion.vx, motion.vy, motion.vz],
        "on_ground": motion.on_ground,
        "warped": motion.warped,
    }


# ---------- Client ----------
class Predictor:
    SAME = 1e-4  # metres, or metres a second
    SNAP = 2.0  # metres; anything further off is shown at once
    BLEND = 12.0  # how fast a difference fades, per second
    MOST_WAITING = 120  # moves; give up on a server that has not answered for this long

    def __init__(self, mover: PlayerMover, features: ArenaFeatures) -> None:
        self._mover, self._features = mover, features
        self._next = 0
        self.corrections = 0
        self.pulled: List[List[float]] = []  # corrections worth telling the server: metres, and moves without an answer
        self.stop()

    def stop(self) -> None:
        """Stop predicting until the server next says where the player is."""
        self._now: Optional[MoverState] = None
        self._before = self._answered = MoverState()  # answered: after the last move the server has done
        self._waiting: Deque[Tuple[Move, MoverState]] = deque()  # moves, and where each one led
        self._time = 0.0
        self._off = (0.0, 0.0, 0.0)  # difference still being blended away
        self._left: Optional[Tuple[float, float, float]] = None  # where the player was when the server took too long to answer

    @property
    def active(self) -> bool:
        return self._now is not None

    def advance(self, dt: float, strafe: float, forward: float, yaw: float, keys: int) -> List[Move]:
        """Move on by ``dt`` seconds. Returns the moves to send to the server."""
        if self._now is None:
            return []
        fade = math.exp(-self.BLEND * dt)
        self._off = tuple(v * fade for v in self._off)
        self._time += min(dt, 0.25)
        moves = []
        while self._time >= MOVE_DT:
            self._time -= MOVE_DT
            # Round here, so that both sides work with exactly the same numbers.
            move = Move(self._next, strafe, forward, round(yaw, 3), keys)
            self._next += 1
            self._do(move)
            moves.append(move)
        if len(self._waiting) > self.MOST_WAITING:
            left = self._spot(self._now)
            self.stop()
            self._left = left
        return moves

    def _do(self, move: Move) -> None:
        self._before = self._now
        self._now = replace(self._now)
        carry_out(move, self._mover, self._features, self._now, self._now)
        self._waiting.append((move, self._now))

    def check(self, server: Mapping[str, Any]) -> None:
        """Compare with the server's own_state(), and correct the prediction if it differs."""
        truth = MoverState(*server["at"], bool(server["on_ground"]), bool(server["warped"]))
        if self._now is None:
            self._now = self._before = self._answered = truth
            if self._left is not None:
                self._note_pull(math.dist(self._left, self._spot(truth)), self.MOST_WAITING)
                self._left = None
            return
        guess = self._answered
        while self._waiting and self._waiting[0][0].number <= server["done"]:
            guess = self._waiting.popleft()[1]
        self._answered = truth
        if self._agree(guess, truth):
            return

        self.corrections += 1
        shown = self._now
        redo = [move for move, _ in self._waiting]
        self._waiting.clear()
        self._now = self._before = truth
        for move in redo:
            self._do(move)
        self._note_pull(math.dist(self._spot(shown), self._spot(self._now)), len(redo))
        off = [o + a - b for o, a, b in zip(self._off, self._spot(shown), self._spot(self._now))]
        self._off = tuple(off) if math.hypot(*off) < self.SNAP else (0.0, 0.0, 0.0)

    def _note_pull(self, metres: float, moves: int) -> None:
        if metres >= 0.2 and len(self.pulled) < 20:
            self.pulled.append([round(metres, 2), moves])

    @staticmethod
    def _spot(state: MoverState) -> Tuple[float, float, float]:
        return (state.x, state.y, state.z)

    def _agree(self, a: MoverState, b: MoverState) -> bool:
        return (
            a.on_ground == b.on_ground
            and a.warped == b.warped
            and all(abs(p - q) < self.SAME for p, q in zip(self._numbers(a), self._numbers(b)))
        )

    @staticmethod
    def _numbers(s: MoverState) -> Sequence[float]:
        return (s.x, s.y, s.z, s.vx, s.vy, s.vz)

    def velocity(self) -> Tuple[float, float, float]:
        """Return your velocity, which passes through portals and corrections without a jump."""
        return (self._now.vx, self._now.vy, self._now.vz) if self._now is not None else (0.0, 0.0, 0.0)

    def on_ground(self) -> bool:
        return self._now.on_ground

    def position(self) -> Tuple[float, float, float]:
        """Return where to show the player: between the last two moves, so it looks smooth."""
        a, b = self._spot(self._before), self._spot(self._now)
        share = self._time / MOVE_DT if math.dist(a, b) < 1.0 else 1.0  # do not glide through a portal
        return tuple(p + (q - p) * share + o for p, q, o in zip(a, b, self._off))
