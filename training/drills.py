"""Short exercises for commanders: rounds that begin in the middle of things.

In a whole round one win or loss has to answer for hundreds of orders, too many
to find out what makes a good place to stand. Here it is decided within seconds.
Winning and losing are what they always are, and so is a draw when time runs out.

- "point": one team is about to bring a flag to a point, and the other is around
  it already. The teams take turns.
- "real": as it was in another match, a few seconds before the first robot went
  out. That is what decides most rounds. ``Watcher`` notes down such moments.
  Where one team attacks it is when the flag has just been lost, or when time is
  running out: then attackers have to do something about it, and seldom learned
  to, as few rounds get that far. ``LateWatcher`` notes those down.
- "take": attackers with the flag are about to go for a point, and defenders
  have settled in around it, or are not all there. Seldom as many on both sides.
- "retake": attackers have settled in around a point with the flag close by,
  and defenders come from elsewhere. Capturing takes only a few seconds, so this
  begins before that.
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from game.bot_ai import remember, sightings
from game.constants import TEAM_BLUE, TEAM_RED
from game.ecs import Health, PlayerInfo, Weapon

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .match import Match

DRILLS = ("point", "real", "take", "retake")
MIXED = {"real": 2, "take": 1, "retake": 1}  # how often each comes up when all of them do, where one team attacks
SECONDS = 30.0  # a round
TO_WIN = 99  # as many rounds as fit into the time
AROUND = 25.0  # metres to walk to the point, for those who defend it
APART = 14.0  # metres between them and the flag, at the least
STAND = 0.95  # from the floor to a robot's middle
EVERY = 0.5  # seconds between looks at a match
BEFORE = (2.0, 6.0)  # seconds before the first robot goes out
EACH = 12  # moments to begin the rounds of one match from
LATE = (15.0, 40.0)  # seconds before the end of a round
TIMES = {"take": (25.0, 60.0), "retake": (20.0, 35.0)}  # seconds that are left
SETTLED = 16.0  # metres to walk to the point, for those who have settled in around it
COMING = (18.0, 42.0)  # the same for those who are not there yet
CLOSE_BY = (6.0, 16.0)  # and for a flag that is about to be captured
UNSEEN = 12.0  # metres to anyone of the other team, for those who are still coming
ON_ITS_WAY = 28.0  # metres from a point, as the crow flies, at which an attack on it begins
COMES_BACK = (1.5, 4.0)  # seconds before a capture begins, to go on from
LYING = 0.5  # seconds that a flag has been on the floor

Moment = Dict[str, Any]  # numbers and lists only, to be sent and written down


def attackers(match: "Match") -> int:
    """Return which team has the flag at the start of this round."""
    return (TEAM_RED, TEAM_BLUE)[(match.server.game_mode.round + match.setup.seed) % 2]


def seconds(match: "Match") -> float:
    """Return how long this round may take."""
    if match.setup.drill in TIMES:
        return random.Random(f"{match.setup.seed}/{match.server.game_mode.round}/time").uniform(*TIMES[match.setup.drill])
    return _moment(match)["left"] if match.setup.drill == "real" else SECONDS


def arrange(match: "Match") -> None:
    """Put everyone in their places while a round is getting ready."""
    if match.setup.drill == "real":
        match.server.game_mode.blasters_fixed = True
        begin(match, _moment(match))
    elif match.setup.drill in TIMES:
        _settled_in(match)
    else:
        _around_a_point(match)


# ---------- As it was in another match ----------
def note(match: "Match") -> Moment:
    """Write down where everything is: enough to go on from there."""
    server, now = match.server, match.clock
    players = sorted(server.gs.players.values(), key=lambda p: (p.team, p.pid))
    number = {p.pid: i for i, p in enumerate(players)}
    robots = []
    for p in players:
        entity = server.pid_to_entity[p.pid]
        weapon = server.ecs.get_component(entity, Weapon)
        robots.append([p.team, round(p.x, 2), round(p.y, 2), round(p.z, 2), round(p.yaw_rad, 2), server.ecs.get_component(entity, Health).hp if p.alive else 0,
                       weapon.shots_remaining, weapon.grenades, round(max(0.0, weapon.next_grenade_at - now), 1), weapon.blaster, weapon.gadget])
    return {
        "arena": match.setup.arena, "home": match.server.mapdata.flags_at_home, **({"sides": True} if match.server.mapdata.assault else {}), "robots": robots, "left": round(server.game_mode.ends_at - now, 1),
        # Each flag: where it is, and who has it, or -1 for nobody and -2 if it is on its stand
        "flags": [[round(f.x, 2), round(f.y, 2), round(f.z, 2), number[f.carried_by] if f.carried_by is not None else -2 if f.at_base else -1] for f in server.gs.flags.values()],
        "seen": [[[number[pid], *(round(v, 2) for v in spot), round(now - when, 1)] for pid, (spot, when) in sightings(team).items() if pid in number] for team in (TEAM_RED, TEAM_BLUE)],
    }


def turned(m: Moment) -> Moment:
    """Return the same moment with the teams the other way round. Arenas are alike on both sides."""
    half = sum(r[0] == TEAM_RED for r in m["robots"])
    order = [*range(half, len(m["robots"])), *range(half)]
    new = {old: i for i, old in enumerate(order)}
    robots = [m["robots"][i] for i in order]
    flags = m["flags"][::-1] if m.get("home") else m["flags"]  # red's is always first where each team has its own
    return {
        **m, "robots": [[1 - r[0], -r[1], r[2], r[3], -r[4], *r[5:]] for r in robots],
        "flags": [[-x, y, z, new.get(who, who)] for x, y, z, who in flags],
        "seen": [[[new[i], -x, y, z, age] for i, x, y, z, age in team] for team in m["seen"][::-1]],
    }


def size_of(m: Moment) -> Tuple[str, int]:
    """Return which matches can begin with this moment: the arena, and how many a team has."""
    return m["arena"], sum(r[0] == TEAM_RED for r in m["robots"])


def _moment(match: "Match") -> Moment:
    moments = match.setup.moments
    return moments[(match.server.game_mode.round - 1) % len(moments)]


def begin(match: "Match", m: Moment) -> None:
    """Go on from a moment. Which robot takes whose place is up to chance, as they are not equally good."""
    server, now = match.server, match.clock
    dice = random.Random(f"{match.setup.seed}/{server.game_mode.round}")
    pids: List[int] = []
    for team in (TEAM_RED, TEAM_BLUE):
        mine = sorted(pid for pid, p in server.gs.players.items() if p.team == team)
        dice.shuffle(mine)
        pids += mine
    if len(pids) != len(m["robots"]):
        raise ValueError(f"This moment is for {len(m['robots'])} robots, and there are {len(pids)}")
    for pid, (_, x, y, z, yaw, hits, shots, grenades, wait, blaster, *gadget) in zip(pids, m["robots"]):
        if hits <= 0:
            server.sit_out(pid)
            continue
        server.move_player(pid, x, y, z)
        server.gs.players[pid].yaw_rad = yaw
        server.inputs[pid] = {"yaw": math.degrees(yaw)}
        entity = server.pid_to_entity[pid]
        server.ecs.get_component(entity, Health).hp = hits
        weapon = server.ecs.get_component(entity, Weapon)
        info = server.ecs.get_component(entity, PlayerInfo)
        info.wants, info.wants_gadget = blaster, gadget[0] if gadget else info.wants_gadget
        server.game_mode._hand_out(pid, blaster)  # without asking how many have it: it was theirs, and the others do not have their own yet
        weapon.shots_remaining, weapon.grenades, weapon.next_grenade_at = max(1, shots), grenades, now + wait if wait or not grenades else 0.0  # 0 would mean that it never gets another
    for (key, flag), (x, y, z, who) in zip(server.gs.flags.items(), m["flags"]):
        if who >= 0:
            flag.carried_by, flag.at_base, server.gs.players[pids[who]].carrying_flag = pids[who], False, key
            flag.x, flag.y, flag.z = x, y, z
        elif who == -1:
            server._drop_flag(key, x, y, z + 0.5)
    for team, seen in zip((TEAM_RED, TEAM_BLUE), m["seen"]):
        remember(team, {pids[i]: ((x, y, z), now - age) for i, x, y, z, age in seen})


class Watcher:
    """Looks on while a whole match is played, and keeps a moment of each round to begin others from."""

    def __init__(self, match: "Match") -> None:
        self.moments: List[Moment] = []
        self._match, self._dice = match, random.Random(match.setup.seed)
        self._lately: Deque[Tuple[float, Moment]] = deque(maxlen=int(BEFORE[1] / EVERY) + 2)
        self._round, self._next, self._done = 0, 0.0, False

    def look(self) -> None:
        """Call it after every tick."""
        match, mode = self._match, self._match.server.game_mode
        if mode.phase != "live" or self._done and mode.round == self._round:
            return
        if mode.round != self._round:
            self._round, self._done, self._next = mode.round, False, 0.0
            self._lately.clear()
        if not all(p.alive for p in match.server.gs.players.values()):
            self._done = True
            fits = [m for when, m in self._lately if BEFORE[0] <= match.clock - when <= BEFORE[1]]
            if fits:
                self.moments.append(self._dice.choice(fits))
        elif match.clock >= self._next:
            self._next = match.clock + EVERY
            self._lately.append((match.clock, note(match)))


class LateWatcher:
    """Looks on while a whole match of attackers and defenders is played, and keeps moments to begin others from.

    In each round that is the first time that whoever had the flag has just
    gone out, when the flag first gets near a point, shortly before it is first
    captured there, and some time shortly before the end, if both teams are still there.
    """

    def __init__(self, match: "Match") -> None:
        self.moments: List[Moment] = []
        self._match, self._dice = match, random.Random(match.setup.seed)
        self._round, self._late, self._lost, self._holder, self._fell = 0, 0.0, False, None, 0.0
        self._near, self._held, self._next = False, False, 0.0
        self._lately: Deque[Tuple[float, Moment]] = deque(maxlen=int(COMES_BACK[1] / EVERY) + 2)

    def look(self) -> None:
        """Call it after every tick."""
        match, server = self._match, self._match.server
        mode, now = server.game_mode, match.clock
        if mode.phase != "live":
            return
        if mode.round != self._round:
            self._round, self._late, self._lost, self._holder, self._fell = mode.round, self._dice.uniform(*LATE), False, None, 0.0
            self._near, self._held = False, False
            self._lately.clear()
        flag = next(iter(server.gs.flags.values()))
        if flag.carried_by is not None:
            self._fell = 0.0
        elif self._holder is not None:
            self._fell = now
        self._holder = flag.carried_by
        self._attack(flag)
        lost = not self._lost and self._fell > 0.0 and now - self._fell >= LYING
        late = self._late > 0.0 and mode.ends_at - now <= self._late
        if not lost and not late:
            return
        self._lost, self._late = self._lost or lost, 0.0 if late else self._late
        if len({p.team for p in server.gs.players.values() if p.alive}) == 2 and mode.ends_at - now > LATE[0] / 2:
            self.moments.append({**note(match), "kind": "lost" if lost else "late"})

    def _attack(self, flag: Any) -> None:
        """Keep how it was when the flag got near a point, and shortly before it was captured."""
        match, server, now = self._match, self._match.server, self._match.clock
        if self._held or flag.carried_by is None or len({p.team for p in server.gs.players.values() if p.alive}) < 2:
            return
        if min(math.dist((flag.x, flag.y), p[:2]) for p in server.mapdata.capture_points) > ON_ITS_WAY:
            return
        if not self._near:
            self._near = True
            self.moments.append({**note(match), "kind": "take"})
        if server.game_mode.holder is not None:
            self._held = True
            fits = [m for when, m in self._lately if COMES_BACK[0] <= now - when <= COMES_BACK[1]]
            if fits:
                self.moments.append({**self._dice.choice(fits), "kind": "retake"})
        elif now >= self._next:
            self._next = now + EVERY
            self._lately.append((now, note(match)))


class Collection:
    """The latest moments of a league, by arena and size of team, and by kind."""

    def __init__(self, most: int = 300) -> None:
        self._most = most
        self._by_size: Dict[Tuple[str, int], Dict[str, Deque[Moment]]] = {}

    def add(self, moments: Sequence[Moment]) -> None:
        for m in moments:
            self._by_size.setdefault(size_of(m), {}).setdefault(m.get("kind", ""), deque(maxlen=self._most)).append(m)

    def draw(self, dice: random.Random, arena: str, per_team: int) -> Optional[Tuple[Moment, ...]]:
        """Return moments for a match, or None if there are too few yet: as many of each kind. Half of them are turned round, unless only one team attacks."""
        known = [list(some) for _, some in sorted(self._by_size.get((arena, per_team), {}).items()) if len(some) >= EACH]
        if sum(map(len, known)) < 2 * EACH:
            return None
        for some in known:
            dice.shuffle(some)
        picked = [some[i] for i in range(EACH) for some in known][:EACH]
        dice.shuffle(picked)
        return tuple(turned(m) if not m.get("sides") and dice.random() < 0.5 else m for m in picked)

    def all(self) -> List[Moment]:
        return [m for kinds in self._by_size.values() for some in kinds.values() for m in some]


# ---------- Around a point ----------
def _around_a_point(match: "Match") -> None:
    server = match.server
    dice = random.Random(f"{match.setup.seed}/{server.game_mode.round}")  # its own, to leave those of the match alone
    ground, spots, end = server.commander_desk.ground, server.commander_desk.ground.spots, dice.randrange(2)
    ours, players = attackers(match), server.gs.players
    home = ground.flags_at_home  # then it is their own, and they bring it to this end
    flag, point = spots.nearest(ground.flags[0 if home else end]), spots.nearest(ground.points[end])
    apart = np.linalg.norm(spots.places - spots.places[flag], axis=1)
    near = [int(i) for i in np.flatnonzero((spots.walk[point] <= AROUND) & (apart >= APART) & (spots.walk[point] < spots.walk[flag]))]
    # The attackers are on their own side of the flag. Spots are as each team sees them, and red's side is where x is negative.
    behind = [int(i) for i in np.argsort(spots.walk[flag], kind="stable") if spots.places[i][0] <= 0.5]
    size = dice.randint(2, match.setup.per_team)
    for team in (TEAM_RED, TEAM_BLUE):
        mine: List[int] = sorted(pid for pid, p in players.items() if p.team == team)
        dice.shuffle(mine)
        count = min(len(mine), size if team == ours else max(2, size + dice.choice((-1, 0, 0, 1))))
        places = behind[:count] if team == ours else dice.sample(near, min(count, len(near)))
        for pid, spot in zip(mine, places):
            x, y, z = spots.stand(team, spot)
            server.move_player(pid, x, y, z + STAND)
        for pid in mine[len(places):]:
            server.sit_out(pid)
        if team == ours:
            key, taken = list(server.gs.flags.items())[(TEAM_RED, TEAM_BLUE).index(ours) if home else end]
            carrier = players[mine[0]]
            taken.carried_by, taken.at_base, carrier.carrying_flag = carrier.pid, False, key
            taken.x, taken.y, taken.z = carrier.x, carrier.y, carrier.z


# ---------- Taking a point, and taking it back ----------
def _settled_in(match: "Match") -> None:
    """One team is around a point, and the other on its way there."""
    server, dice = match.server, random.Random(f"{match.setup.seed}/{match.server.game_mode.round}")
    ground, players, taking = server.commander_desk.ground, server.gs.players, match.setup.drill == "take"
    spots, end, most = ground.spots, dice.randrange(2), match.setup.per_team
    walk, point = spots.walk, spots.nearest(ground.points[end])
    bases = [spots.nearest(b) for b in ground.bases]
    there, coming = (TEAM_BLUE, TEAM_RED) if taking else (TEAM_RED, TEAM_BLUE)
    many = dice.randint(2, most)
    counts = {coming: many, there: min(most, max(1, many + dice.choice((-2, -1, -1, 0, 0, 0, 1, 1))))}

    around = [int(i) for i in np.flatnonzero(walk[point] <= SETTLED)]
    elsewhere = [int(i) for i in np.flatnonzero((walk[spots.nearest(ground.points[1 - end])] <= SETTLED) | (walk[bases[TEAM_BLUE]] <= SETTLED)) if walk[point, i] > SETTLED]
    places: Dict[int, List[int]] = {there: [], coming: []}
    for _ in range(counts[there]):  # some of the defenders expect them at the other point
        free = [i for i in (elsewhere if taking and elsewhere and dice.random() < 0.25 else around) if i not in places[there]]
        places[there].append(dice.choice(free))

    def hidden(i: int) -> bool:
        return all(spots.see[j, i] <= 0 and np.linalg.norm(spots.places[i] - spots.places[j]) >= UNSEEN for j in places[there])

    far = [int(i) for i in np.flatnonzero((walk[point] >= COMING[0]) & (walk[point] <= COMING[1]))]
    own = [i for i in far if walk[bases[coming], i] <= walk[bases[there], i] + 10.0] or far  # they are seldom behind the others
    own = [i for i in own if hidden(i)] or own
    groups = [dice.choice(own) for _ in range(2 if counts[coming] >= 3 and dice.random() < 0.4 else 1)]
    for n in range(counts[coming]):
        free = [i for i in range(len(spots.places)) if i not in places[coming] and i not in places[there]]
        places[coming].append(min(free, key=lambda i: (not hidden(i), walk[groups[n % len(groups)], i])))

    pids: Dict[int, List[int]] = {}
    for team in (TEAM_RED, TEAM_BLUE):
        mine = sorted(pid for pid, p in players.items() if p.team == team)
        dice.shuffle(mine)
        pids[team] = mine[:len(places[team])]
        for pid, spot in zip(mine, places[team]):
            x, y, z = spots.stand(team, spot)
            server.move_player(pid, x, y, z + STAND)
            look = ground.points[end] if team == coming else spots.stand(team, dice.choice([int(i) for i in np.flatnonzero(spots.outlook[spot])] or [point]))
            yaw = math.atan2(-(look[0] - x), look[1] - y)
            players[pid].yaw_rad, server.inputs[pid] = yaw, {"yaw": math.degrees(yaw)}
        for pid in mine[len(pids[team]):]:
            server.sit_out(pid)

    # The flag is with the attackers: mostly in someone's hands, or else on the floor beside them.
    (key, flag), = list(server.gs.flags.items())[:1]
    if taking:
        where, carried = places[TEAM_RED][0], dice.random() < 0.8
    else:
        close = [int(i) for i in np.flatnonzero((walk[point] >= CLOSE_BY[0]) & (walk[point] <= CLOSE_BY[1])) if i not in places[TEAM_RED] and i not in places[TEAM_BLUE]]
        where, carried = dice.choice(close or [point]), dice.random() < 0.6
    x, y, z = spots.stand(TEAM_RED, where)
    if carried:
        carrier = players[pids[TEAM_RED][0]]
        server.move_player(carrier.pid, x, y, z + STAND)
        flag.carried_by, flag.at_base, carrier.carrying_flag = carrier.pid, False, key
        flag.x, flag.y, flag.z = carrier.x, carrier.y, carrier.z
    else:
        server._drop_flag(key, x, y, z + 0.5)
    # Those who come to take a point back have been told about some of the others. Attackers know less.
    now = match.clock
    for team, others, share in ((there, coming, 0.15), (coming, there, 0.3 if taking else 0.6)):
        remember(team, {pid: ((players[pid].x, players[pid].y, players[pid].z), now - dice.uniform(0.5, 4.0)) for pid in pids[others] if dice.random() < share})
