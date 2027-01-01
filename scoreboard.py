"""The scores of everyone, while Tab is held."""
from direct.showbase.ShowBase import ShowBase

from game.blasters import known
from game.constants import TEAM_BLUE, TEAM_RED
from game.ladder.rating import strength
from render.canvas import BLUE, DIM, FRIEND, GOLD, PALE, RED, WHITE, Canvas, Part, width_of

COLUMNS = (("crosshair", "tags", 0.60), ("cross", "outs", 0.73), ("flag", "captures", 0.86), ("shield", "defences", 0.99), ("signal", "ping", 1.13))
RATING = 1.27
LINE, GAP = 0.085, 0.04


def rating_text(player):
    """Return how strong a player is, with a question mark while that is a guess."""
    rating = player.get("rating")
    return "-" if rating is None else f"{rating}{'?' if player.get('guess') else ''}"


def fitting(name: str, size: float, room: float) -> str:
    """Cut a name off where the room for it ends."""
    while len(name) > 1 and width_of(name, size) > room:
        name = name[:-1]
    return name


class Scoreboard:
    def __init__(self, app: ShowBase) -> None:
        self.app = app
        self.visible = False
        self.part = Part(app.aspect2d)
        self.part.at.setBin("unsorted", 5)

    @property
    def words(self):
        return self.part.words

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False
        self.part.clear()

    def update(self, state):
        """Show the newest scores, once Tab is held."""
        if not self.visible:
            return
        if not state:
            self.part.clear()
            return
        rated, me = self.app.show_ratings, self.app.client.pid
        rounds = state.get("rounds") or {}
        teams = []
        for team in (TEAM_RED, TEAM_BLUE):
            players = sorted((p for p in state.get("players", []) if p.get("team") == team), key=lambda p: -p.get("tags", 0))
            points = self._of_team(rounds.get("wins"), team, None)
            if points is None:
                points = (self._of_team(state.get("teams"), team, {}) or {}).get("captures", 0)
            ratings = [p["rating"] for p in players if p.get("rating") is not None] if rated else []
            mine = team == self.app.local_team and bool(rounds)  # what the others have, you find out by looking
            teams.append((
                team, points, (state.get("commanders") or {}).get(str(team)), round(strength(ratings)) if ratings else None,
                tuple((p.get("pid") == me, bool(p.get("human")), p.get("name", "?"), bool(p.get("alive", True)), known(p.get("blaster")) if mine else None,
                       tuple(p.get(key, 0) for _, key, _ in COLUMNS), rating_text(p) if rated else None) for p in players),
            ))
        wide = (RATING if rated else COLUMNS[-1][2]) + 0.1
        self.part.at.setScale(min(1.0, self.app.getAspectRatio() / (wide + GAP + 0.05)))
        self.part.show((tuple(teams), rated), lambda c: self._draw(c, teams, wide, rated))

    @staticmethod
    def _of_team(values, team, usual):
        """JSON makes strings of numbers used as keys."""
        values = values or {}
        return values.get(team, values.get(str(team), usual))

    def _draw(self, c: Canvas, teams, wide: float, rated: bool) -> None:
        rows = max([1, *(len(players) for *_, players in teams)])
        high = 0.3 + LINE * rows
        top = 0.5
        for (team, points, leader, rating, players), left in zip(teams, (-wide - GAP / 2, GAP / 2)):
            color = RED if team == TEAM_RED else BLUE
            middle = left + wide / 2
            c.plate(middle, top - high / 2, wide, high, (0.03, 0.03, 0.10, 0.88), 0.04)
            c.plate(middle, top - 0.012, wide - 0.08, 0.012, color, 0.005)
            c.text("RED" if team == TEAM_RED else "BLUE", left + 0.05, top - 0.09, 0.075, color, "left")
            c.text(str(points), left + 0.33, top - 0.09, 0.1, color)
            for name, _, x in COLUMNS:
                c.icon(name, left + x, top - 0.2, 0.046, DIM)
            if rated:
                c.text("MMR", left + RATING, top - 0.2, 0.036, DIM)
            # Who leads them, and how strong they are together.
            about = [*([(":people", DIM), (leader, WHITE)] if leader else []), *([(":star", GOLD), (str(rating), WHITE)] if rating is not None else [])]
            if about:
                c.row(about, left + wide - 0.03, top - 0.09, 0.05, "right", plate=(0, 0, 0, 0))
            for i, (me, human, name, alive, blaster, numbers, strong) in enumerate(players):
                y = top - 0.28 - LINE * i
                if me:
                    c.plate(middle, y, wide - 0.04, LINE - 0.01, (1, 1, 1, 0.16), 0.02)
                shown = FRIEND if human and team == self.app.local_team and not me else color
                c.icon("person" if human else "robot", left + 0.065, y, 0.05, shown if alive else (1, 1, 1, 0.2))
                c.text(fitting(name, 0.05, 0.27 if blaster else 0.4), left + 0.11, y, 0.05, (shown if shown == FRIEND else WHITE) if alive else DIM, "left")
                if blaster:
                    c.icon(blaster, left + 0.47, y, 0.062, PALE if alive else DIM)
                for (_, _, x), number in zip(COLUMNS, numbers):
                    c.text(str(number), left + x, y, 0.046, WHITE if alive else DIM)
                if strong is not None:
                    c.text(strong, left + RATING, y, 0.046, PALE if alive else DIM)
