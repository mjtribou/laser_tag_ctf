"""The lobby of a ladder whose matches are over in no time. Usage: quick_lobby.py PORT PLAYERS. Started by test_client_menu.py; not a test itself."""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from game.ladder.accounts import Accounts
from game.ladder.lobby import Lobby

QUICK = {"show": {"on": False}, "captures_to_win": 1, "match_restart_seconds": 0.5, "rounds": {"after_seconds": 0.5}, "assault": {"ready_seconds": 1.0, "round_seconds": 6.0}}


async def main() -> None:
    port = int(sys.argv[1])
    lobby = Lobby(Accounts(sys.argv[2]), range(port + 1, port + 3), seed=1, server=QUICK, log=Path(sys.argv[2] + ".log"))
    door = await asyncio.start_server(lobby.handle, "127.0.0.1", port)
    print("open", flush=True)
    async with door:
        await door.serve_forever()


asyncio.run(main())
