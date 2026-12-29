"""A server whose matches are over a few seconds after someone has joined; not a test itself. Takes the same options."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server

tick = server.LaserTagServer.tick


def hasty_tick(self, now, dt):
    tick(self, now, dt)
    self.joined_for = getattr(self, "joined_for", 0.0) + dt * bool(self.clients)
    if self.joined_for > 6.0:  # a busy computer may take that long to draw the first picture
        self.match_over = True


server.LaserTagServer.tick = hasty_tick
server.main()
