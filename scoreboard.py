from panda3d.core import LColor
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import TextNode
from game.blasters import ABOUT, known
from game.constants import TEAM_RED, TEAM_BLUE
from game.ladder.rating import strength


def rating_text(player):
    """Return how strong a player is, with a question mark while that is a guess."""
    rating = player.get("rating")
    return "-" if rating is None else f"{rating}{'?' if player.get('guess') else ''}"


class Scoreboard:
    def __init__(self, app):
        self.app = app
        colors = app.cfg.get("colors", {})
        self.team_colors = {
            TEAM_RED: LColor(*colors.get("team_red", (1, 0, 0, 1))),
            TEAM_BLUE: LColor(*colors.get("team_blue", (0, 0, 1, 1))),
        }
        self.visible = False
        self.nodes = []

    def show(self):
        self.visible = True

    def hide(self):
        if not self.visible:
            return
        self.visible = False
        for n in self.nodes:
            n.removeNode()
        self.nodes.clear()

    def update(self, state):
        if not self.visible:
            return
        for n in self.nodes:
            n.removeNode()
        self.nodes.clear()
        if not state:
            return
        players = state.get("players", [])
        teams = state.get("teams", {})
        rounds_state = state.get("rounds") or {}
        rounds_enabled = bool(rounds_state.get("enabled"))
        round_wins = rounds_state.get("wins", {})
        by_team = {TEAM_RED: [], TEAM_BLUE: []}
        for p in players:
            by_team.setdefault(p.get("team"), []).append(p)
        by_team[TEAM_RED].sort(key=lambda x: x.get("tags", 0), reverse=True)
        by_team[TEAM_BLUE].sort(key=lambda x: x.get("tags", 0), reverse=True)
        y = 0.9
        line = 0.06
        base_x = -1.2
        header = OnscreenText(
            "Name", pos=(base_x, y), align=TextNode.ALeft, fg=(1, 1, 1, 1), scale=0.045
        )
        stat_label = "Rnd" if rounds_enabled else "Cap"
        header_stats = OnscreenText(
            f"Ping  Tags  Outs  {stat_label}  Def",
            pos=(base_x + 0.6, y),
            align=TextNode.ALeft,
            fg=(1, 1, 1, 1),
            scale=0.045,
        )
        self.nodes.extend([header, header_stats])
        rated = self.app.show_ratings
        if rated:
            self.nodes.append(OnscreenText("MMR", pos=(base_x + 1.3, y), align=TextNode.ARight, fg=(1, 1, 1, 1), scale=0.045))
        y -= line
        for team in (TEAM_RED, TEAM_BLUE):
            tname = "RED" if team == TEAM_RED else "BLUE"
            # some JSON decoders may coerce int keys to strings; handle both
            tkey = team if team in teams else str(team)
            round_key = team if team in round_wins else str(team)
            points = teams.get(tkey, {}).get("captures", 0)
            if rounds_enabled:
                points = round_wins.get(round_key, points)
            team_line = OnscreenText(
                f"{tname} - {points}",
                pos=(base_x, y),
                align=TextNode.ALeft,
                fg=self.team_colors[team],
                scale=0.05,
            )
            self.nodes.append(team_line)
            leader = (state.get("commanders") or {}).get(str(team))
            known_ratings = [p["rating"] for p in by_team.get(team, []) if p.get("rating") is not None] if rated else []
            about = [f"Commander {leader}"] if leader else []
            if known_ratings:
                about.append(f"Team MMR {strength(known_ratings):.0f}")
            if about:
                self.nodes.append(OnscreenText(
                    "   ".join(about), pos=(base_x + 0.6, y), align=TextNode.ALeft, fg=self.team_colors[team], scale=0.045,
                ))
            y -= line
            for p in by_team.get(team, []):
                name_color = self.team_colors[team]
                mine = team == self.app.local_team and rounds_state  # what the others have, you find out by looking
                bg = (1, 1, 1, 0.2) if p.get("pid") == self.app.client.pid else (0, 0, 0, 0)
                name_node = OnscreenText(
                    p.get("name", "?") + (f"  ({ABOUT[known(p.get('blaster'))][0]})" if mine else ""),
                    pos=(base_x, y),
                    align=TextNode.ALeft,
                    fg=name_color,
                    bg=bg,
                    scale=0.045,
                )
                stat_txt = (
                    f"{p.get('ping',0):>4} {p.get('tags',0):>4} {p.get('outs',0):>4} "
                    f"{p.get('captures',0):>4} {p.get('defences',0):>4}"
                )
                stat_node = OnscreenText(
                    stat_txt,
                    pos=(base_x + 0.6, y),
                    align=TextNode.ALeft,
                    fg=(1, 1, 1, 1),
                    scale=0.045,
                )
                self.nodes.extend([name_node, stat_node])
                if rated:
                    self.nodes.append(OnscreenText(rating_text(p), pos=(base_x + 1.3, y), align=TextNode.ARight, fg=(1, 1, 1, 1), scale=0.045))
                y -= line
            y -= line * 0.5
