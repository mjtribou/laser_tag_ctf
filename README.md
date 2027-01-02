# Laser Tag CTF

Authoritative, server-driven capture-the-flag arena built on Panda3D + Bullet. Supports LAN play, bot fill, and a lightweight ECS architecture for deterministic gameplay.

## Highlights
- **Authoritative server loop** at 60 Hz with JSON-over-TCP clients and UDP LAN discovery.
- **Entity-component systems** (`game/ecs`) drive player input, movement, combat, collisions, and flag state; legacy views expose the same API to existing client/bot code.
- **Three blasters** to choose from before every round, each at its best somewhere else.
- **Hitscan combat** with Bullet ray occlusion, recoil/spread tuning, killfeed, ragdoll corpses, and beam replication.
- **Authored map pipeline** (JSON + CSG) feeding chunk meshes and merged colliders; single neutral-flag CTF out of the box.
- **Bot fill and HUD**: A* navigation bots keep lobbies full, live scoreboard (Tab) shows team captures, ping, tags, outs, captures, defences.
- **Config driven**: tweak gameplay, physics, visuals, controls, audio, and server limits through `configs/defaults.json` (server) and `configs/client_settings.json` (client).

## Getting Started
### Requirements
- Python 3.10+
- Panda3D, Bullet, and dependencies listed in `requirements.txt`

### Install
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
If Panda3D wheels fail, install system prerequisites for your OS (see Panda3D documentation).

### Run the server
```bash
python server.py --config configs/defaults.json
```
- Defaults: TCP `50007`, LAN discovery UDP `50000`. Servers appear by themselves in the lists of the desktop client and the Android app, under the name of the computer or the one given with `--name`
- Server auto-fills teams to 5v5 using bots (see `server.bot_fill`, `bot_per_team_target`).

### Run a client
```bash
python client.py
```
opens the menu: play or watch on a server, play on the [ladder](#ladder), add servers, [dress your robot](#how-your-robot-looks), and settings for the mouse, the view, sound and the screen. `Esc` opens it during a match.
To join a specific host at once:
```bash
python client.py --host 192.168.1.50 --port 50007 --name "Player"
```
To play on an Android phone, build the app in [`android/`](android/README.md).

`--spectator` watches with a camera that flies freely, and `--ladder [HOST[:PORT]]` goes straight to the ladder.

If the game runs slowly, turn off shadows in the settings. What you set is kept in `configs/client_state.json`, together with the last server and the code of your account on the ladder, and goes on top of `configs/client_settings.json`, which has more to set.

### Ladder
Matches against robots that are about as good as you are, alone or with up to three friends on your side. Your league goes by your rating, up as well as down. Newcomers begin lower, and climb while the ladder finds out how good they are. `python -m training.climb` sends robots of known levels up the ladder to check that they end up where they belong; do that after `python -m training.levels`.
```bash
python -m game.ladder.lobby --players players.db
```
opens one on port 50008, with a port after it for each match. Players come in from the menu or the Android app, without a password or an e-mail address: the account belongs to a code that stays on their device. They can type it in on another one to go on as the same player.

## Controls (default)
- `1`, `2`, `3` choose a blaster for the next round
- `1` to `3` choose a blaster and `4` to `6` a gadget (blast, smoke or sensor) for the next round; right mouse button throws it, further the longer you hold it
- `N` switch the mini map between the whole arena and a round one with you in the middle, `-` and `=` zoom that one out and in
- `WASD` move, `Space` jump, `Shift` or `Ctrl` walk, which is nearly silent, `E` interact
- `Mouse` to aim, `LMB` fire, hold for continuous shots
- `Enter` skips the show before or after a match, once everyone has
- `Tab` shows the scores, `R` adds to them how strong each player and robot is (MMR) or leaves that out, `M` turns the sound off and on, `H` shows or hides the hints of your team's commander
- **Mark enemies teammates see** in the settings, off at first, marks enemies through walls while a teammate sees them, and for three seconds where they were last

- `Esc` opens the menu: settings, or leave the match

## Configuration Overview
Key sections in `configs/defaults.json`:
- `server`: ports, tick/snapshot rates, bot behaviour, victory conditions
- `gameplay`: movement speeds, acceleration, spread/recoil, grenade tuning, respawn timers. Everyone, bots included, carries `grenade_supply` grenades and gets a new one `grenade_wait_seconds` after throwing
- `map`: select the arena layout JSON under `configs/maps/` (see [Arenas](#arenas))
- `theme`: the arena look, `night`, `sunset`, `aurora` or `dawn`. Themes (lights, fog, sky, trim colours) live in `configs/themes.json`; add an entry there to make your own
- `cube_atlas`: which tiles each block type shows on its `top` and `sides`, plus the red/blue team tint. Use one tile number, a list to mix tiles, or a list of lists to give each 4x4 block area one of several mixes. Repeat a number to make it more common
- `gameplay.character_collider`: the shape grenades and fallen players bump into, `aabb` or `capsule`. It does not affect how players move
- `colors`, `hud`, `cosmetics`: team tinting, killfeed TTL, nameplates
- `ragdoll`, `laser_visual`: tweak knockback, beam rendering

### Bot names
Each bot gets a name at random from `configs/bot_names.json`, never one that somebody else has. Edit the list as you like. `server.bot.names` points to it; without a list, bots have numbers.

### Arenas
Start the server with `python server.py --map skyline` to choose one. Players' games load the same arena by themselves. With several names, like `--map crossroads bearpit wormhole`, each match is on the next one, and in the next kind of light: `--theme night dawn` picks which take turns. Players' games follow along. Add `--commanders learned` to have only trained commanders lead the bots, or `--commanders Viper Comet` to pick red's and blue's. With `--learned-robots`, each bot also chooses where to look and how to fight as it has learned to. `--robot-level 10` has the best robots of the [ladder](#ladder), and `--robot-level 1` the easiest.

| Arena | |
|---|---|
| `reactor` | A ring of nothing surrounds the core. Cross a bridge, hop the stepping stones, or drop through the roof |
| `skyline` | Rooftops far above the street, with gaps to jump and planks to run |
| `ziggurat` | The flag lies inside a pyramid. Storm the tunnels, or climb the steps and drop in |
| `pinball` | Weave between the bumpers, or take a pad to the upper deck. Side lanes shoot you across the table |
| `trench` | The flag sits at the bottom of a canyon. Dropping in is easy, getting out is not |
| `warp_works` | Sealed halls joined by portals |
| `frontier` | The long one: 200 m between the bases, so being tagged costs you a 15-second run. Take the road, the canal or the ridge to a fort in the middle |
| `switchback` | A dog leg. Down one street, round the corner and back the other way, or cut through the back alley |
| `canyon` | The flag stands on a rock in a canyon. The bridge to it is short and very public |
| `dockyard` | Rows of containers, with more ways through than anyone can watch |

Ten arenas have two flags and two capture points, and are played in rounds. Either team can take either flag, and wins the round by holding it at point A or B for five seconds, or by tagging everyone on the other team. Only one flag can be carried at a time: the other is locked meanwhile. When its carrier is tagged out, a flag goes back to its stand at once, so either team has to start from there. `server.flag_return_seconds` lets it lie for a while instead. Nobody comes back before the next round, and the first team to win five has won. `server.rounds` in `configs/defaults.json` has the numbers.

| Arena | Point A | Point B |
|---|---|---|
| `crossroads` | A hall with a gallery | A yard full of containers |
| `carousel` | Around a pillar in a round hall with six doors | The hall with a gallery |
| `bearpit` | At the bottom of a pit, one jump down from a balcony | The round hall |
| `stockyard` | The yard | The pit |
| `wormhole` | A ring of columns, with a stage on either side | The hall with a gallery |
| `longreach` | A great open hall, with stands to shoot from | A cellar full of small rooms |
| `homestretch` | Small rooms with doors that never line up | A great open hall, with stands to shoot from |
| `orbit` | In a honeycomb of rooms | On the stage of a theatre, below rows of seats |
| `undertow` | In caves at the end of a canyon | On a rock in the middle of a field |
| `backstreets` | Among the stalls of a market | In a park, with roofs to watch it from |

The last four are larger than the others, and have a flag right outside each base instead of one near each point. Nobody can stop a team from taking its own, but only one can be carried at a time, and it is about 100 metres to either point. The north is for scatters, the south for longshots, and between them nobody is far from cover, nor from an enemy. Portals in `orbit` lead from the way to one point to the way to the other. Launch pads help out of the canyon and onto the rock in `undertow`, and onto the roofs in `backstreets`. These four are what the league trains on; `--arenas` chooses others.

In the others, two ways lead to each point: a straight avenue along the outside, where one sees far, and a crooked alley beside it, where nobody does.

Beside each flag in `wormhole` is a portal to the hall at the other end. It saves a third of the way, but it is no secret where you come out.

Green rings are launch pads, and columns of light are portals: step in, and you come out of the one in the same colour. Falling off the arena counts as being tagged, and a flag that falls goes back to its stand.

After a capture, the flag is away for as long as it takes to run from a base to the middle, so that the team that scored can be there when it returns. `server.flag_rest_seconds` in `configs/defaults.json` sets a fixed time instead.

Three towns are for one team to attack and the other to defend, which is an experiment. Red has the only flag, right outside its base, and wins a round by holding it at point A or B for six seconds, or by tagging everyone in the blue team. Blue wins if that has not happened when time runs out, or if no attacker is left. Defenders cannot touch the flag. It stays where it is dropped, and any attacker can pick it up again. Everyone sets off at the same time. Defenders have the shorter way to both points, and A is always a little closer to them than B. Teams keep their parts for the whole match, and the first to win four rounds has won. `server.assault` has the numbers.

| Arena | Point A | Point B | In between |
| --- | --- | --- | --- |
| `saltmarket` | A market square, between the stalls | The salt yard | A square with a fountain |
| `terraces` | The highest terrace, up the steps or by launch pad | The garden, at the foot of the hill | A balcony that sees a little of both |
| `quayside` | A boathouse with a hole in its roof | An open quay | A drained canal with three bridges, and a portal between the outer streets |

The halves of a town are not alike. A town has a look of its own (`looks` in `configs/defaults.json`, painted by `tools/make_town_textures.py`), and the walls around its points have a band of tiles: ochre near A, teal near B. Every commander has a way to attack and a way to defend (`game/commander/assault.py`); none of them has learned it yet.

The arenas are built by `tools/make_arenas.py`. Each is a short function there; edit it, or add your own, and run `python tools/make_arenas.py`.

### Blasters
In rounds, everyone chooses a blaster while the round gets ready, with the keys `1` to `3`. What you choose during a round you get in the next one. Bots get theirs from their commander.

| Blaster | What it does | Where it is good |
|---|---|---|
| Pulse | 5 shots a second | Anywhere, if nothing special |
| Scatter | 8 pulses at once that count half a hit each and spread out, 1.4 times a second | Up close, and it hardly minds running |
| Longshot | One precise shot that counts as two hits, 2.2 a second | Far away, but only standing still |

All of them stray more the faster you move, and most in the air. The marks around the crosshair show how much. You can tell who has what by the look of the arm and by the sound.

`gameplay.blasters` in `configs/defaults.json` lists what is different about each; everything else is as in the rest of `gameplay`. `python tools/make_blasters.py` makes their shapes and paint. Bots know what theirs is good for: with a scatter they go by the alleys and wait round corners, with a longshot they take the open ways, stop before they shoot and take their time.

### Block textures
The tiles are drawn by `tools/make_block_textures.py`. Edit it and run `python tools/make_block_textures.py` to rebuild `models/textures/`. Tiles are numbered from the bottom-left of the 4x4 sheet, left to right.

### Robot paint
`tools/make_robot_textures.py` paints the robots. Edit it and run `python tools/make_robot_textures.py` to rebuild `models/robot_textured.glb` and the `robot_*.jpg` images. The shapes come from `models/robot.glb`, so run it again if you change that model. Armour and lights take the `team_red` and `team_blue` colours from `configs/defaults.json`.

### How your robot looks
**Your robot** in the menu, and in the Android app, is where you choose your hat, its pattern, and colours for the stripes, for the wheels and joints, and for your blaster, which also has patterns of its own. Besides plain colours there are mixes, such as a rainbow, a sunset or a bumblebee's. Everyone sees your choice from your next match on. The armour and all lights but those on the joints keep the team's colour, so that nobody shoots at a friend by mistake. None of the plain colours is close to a team's.

The choices are in `game/hats.py`, and the app has the same ones in `Hats.kt`; a test compares them. The server passes on only what it knows. Which areas they paint is in `robot_own.png` and `blasters_own.png`, which the two tools for robots and blasters make.

### Hats
Every player gets a hat in their team's colours: `ballcap`, `top_hat`, `headband`, `helmet` or `crown`, in a `classic`, `stripes`, `camo` or `circuit` skin. Until you choose one, it is picked from your name. On your own computer only, you can also give one to any player by name: `cosmetics.headgear.assignments` in `configs/defaults.json`, such as `{"Ann": {"type": "crown", "skin": "camo"}}`. It takes a `type` and a `skin`, and `any` leaves the choice to the game. `profile.headgear` in `configs/client_settings.json` still counts if you have chosen nothing in the menu.

Shapes and skins are made by `tools/make_hat_textures.py`; run it again after editing (it takes about 20 seconds).

The flag comes from `tools/make_flag.py`, and `render/flag.py` makes it wave. The grenade's shape and paint come from `tools/make_grenade.py`. `render/grenades.py` gives it its light.

### Sounds
You hear where things happen, best with headphones: to your left or right, in front or behind (duller), near or far, and behind a wall (much duller and quieter). Motors give away how fast someone moves. Running carries about 30 m, and walking next to nothing.

There is music in the menu, between rounds and in the last ten seconds of one, but none while there is something to listen for.

- `audio` in `configs/client_settings.json` has the volumes of `effects` and `music` from 0 to 1, and `muted`. Set `headphones` to `true` or `false` if the game guesses wrong (`auto`)
- `configs/noises.json` sets what makes a noise: how loud it is, how many metres it carries, and how much of it gets through a wall. It is part of the rules rather than of a client (`game/noise.py`). The Android app has a copy inside, so build it again after a change
- `tools/make_sounds.py` makes every sound and all the music. Edit it and run `python tools/make_sounds.py` to rebuild `sounds/`. It needs `ffmpeg`

### The show
Before the first round the teams are introduced, like on a sports broadcast: the town from above, the attackers and the defenders in a line with their commander's words, and your own robot, into whose eyes the camera flies. After the match the winners pose, with the player of the match in front. Who has seen the whole introduction within six hours gets a shorter one. `Enter` skips it, once everybody has pressed it. Nobody's blaster is given away.

The server directs all of it (`game/show.py`): it lines the robots up, has them wave, spin and hop, and sends the camera's path, the words and the names of the tunes. Clients only film it (`render/show.py`, and `Show.kt` in the app), so that new lines or camera moves need no new client. What commanders say is in `configs/show.json`, and how earlier matches went, which they like to bring up, in the file `records` under `server.show` in `configs/defaults.json`. `"on": false` there turns the show off. Nobody waits for it if nobody is watching.

### Commanders
Each team of bots has a commander, who can give every bot a new order about every 2 seconds, at moments nobody can predict, and whenever a flag changes hands or, in rounds, a robot is eliminated or its team finds an enemy it had lost track of for 5 seconds. Bots find their own way, look, aim and shoot. A commander only knows what its team has seen.

| Commander | |
|---|---|
| `Blitz` | Everyone, everywhere, now |
| `Hammer` | Gathers the whole team, then hits one lane with all of it |
| `Pincer` | Two squads, two lanes, one moment |
| `Spider` | Lets you take the flag, and has already picked where you will drop it |
| `Shepherd` | Slow and safe. The carrier never walks alone |
| `Ghost` | Makes a noise on one side and slips in on the other |
| `Maverick` | Does something different every time |

Choose them with `server.bot.commanders` in `configs/defaults.json`: a name, `random` for a new one each match, or `none` to let every bot choose for itself. They are written in `game/commander/scripted.py`, and what they can ask for is in `game/commander/orders.py`.

### Bot skills
Every bot has its own wits (how soon it reacts), aim and eyes (how wide it sees). `server.bot.skill` in `configs/defaults.json` sets the average `level` and the `spread`, from 0 to 1. With `"even": true` robots still differ as much, but are shared out so that both teams have about the same average rating, also when people join or leave (`game/even_teams.py`). Give the teams different ones with `"skill": {"red": {...}, "blue": {...}}`. Commanders know how good their own bots are, but not the enemy's.

Bots hear, too (`game/hearing.py`, by the same rules as the sounds that players hear in `game/noise.py`): motors, shots, landings and so on, muffled by walls and drowned by their own motor. They only learn roughly where it came from, and turn that way if they see nobody. A running robot is heard up to 29 m away, a walking one hardly at all. `"hearing": false` under `server.bot` makes them deaf.

What robots do by themselves, within their orders, can be learned as well (`game/reflexes.py`). One agent for all of them picks from short lists a few times a second, and the first in each list is always what the plain rules say. With nobody in view it picks what to look at (the way ahead, where enemies were seen or heard, corners that someone may come round, and so on) and whether to walk. With an enemy in view and a moment longer, it picks a move (stop, to either side, at the enemy, away, or to a place close by where nobody would see it), whom to shoot at, and whether to hold fire. It does not make robots notice, turn or aim any better, and after four seconds of its own moves a robot goes on with its orders.

It learns in the same matches as the commanders, with `--reflexes 0.5` for `training.league` in half of them, and `reflex.jsonl` in the folder of the run says how teams that have it do against teams that do not. `"reflexes": {"red": "learned", "blue": "learned"}` under `bot` in the settings puts one from `configs/reflexes` to use; with `"parts": ["look", "pace"]` it decides on nothing but those. The network already has outputs for grenades, crouching and jumping, reloading, and how long to stay with a choice. They are not in use, and an agent keeps what it has learned when they are.

### Training commanders
Commanders can also be learned. Training needs PyTorch; the game itself does not. Everything goes to `training/runs/`.

```bash
python -m training.imitate --out training/runs/start.npz      # first, play like the scripted ones
python -m training.league --run first --hours 6 --start training/runs/start.npz
python -m training.report first                               # a page with ratings, progress and playing styles
python -m training.report first --every 60 --out replays/training.html  # the same, kept up to date
python -m training.watch first --who Viper --won              # turn a match into a replay
python -m training.tournament scripted training/runs/first --arenas held-back
python -m training.skill_use training/runs/first            # do they allow for good and poor bots?
```

Where one team attacks and the other defends, two networks learn: one for each side. Three commanders share each of them and differ in style, and they only ever meet the other side. They begin with lessons from the scripted commanders, of whom they copy the rounds that were won. The towns are the only arenas they train on.

```bash
python -m training.imitate --kind "assault school" --out training/runs/start --matches 1500 --seconds 180
python -m training.league --run towns --kind assault --shared --start training/runs/start --hours 8
```

To put them to use, copy the networks to `configs/commanders/attack` and `configs/commanders/defend`.

- A run can be stopped at any time. The same command goes on with it.
- Other computers can help. Start the league with `--helpers`, and on each of the others, with the same code: `python -m training.crew HOST:/path/to/training/runs/first/helpers.sock --workers 13`. They connect over ssh, and may come and go at any time.
- Matches vary in arena, team size and bot skills. Some arenas are held back, to see how well a commander plays where it never trained (`training/plan.py`).
- `--shared` has all commanders share the weights of one network and learn from everyone's matches. Each differs in its biases only. `python -m training.unite` makes such commanders out of those of another run.
- `--drills 0.25` makes a quarter of the matches drills (`training/drills.py`): short rounds that begin as other matches of the league were a few seconds before the first robot went out, which is what decides most rounds. With `--drill point` they begin as one team brings a flag to a point. `--arenas crossroads` keeps to one arena.
- Commanders are trained to win, and a little for playing in their own style (`training/rewards.py`).
- Styles, and giving the right jobs to the right bots, are too faint next to winning and losing to be learned from the score. They are pushed directly, up to a set level (`training/taste.py`).
- A trained network placed in `configs/commanders/NAME.npz` can be chosen by name, or by `learned` or `random`.

### Watching bots
`python tools/bot_replay.py` plays a bot match without the game client and adds a top-down replay to `replays/`. Open `replays/index.html` in a browser, on a computer or a phone, and pick a replay from the list. Play, pause and scrub, and pick a bot to see its job, path, field of view, who it can see and the options it weighed up.

In rounds, the panel beside the map also shows what each commander ordered at every decision, what had just happened, and how much of its orders that changed. For a learned commander that is not a guess: it is asked what it would have ordered if the thing had not happened (`training/insight.py`). `python -m training.triggers training/runs/NAME --out replays/triggers_3.js` measures the same over hundreds of matches, for the table of what they react to; the number is the version of the commanders' layout.

Useful options:
- `--all`: record every arena and scenario
- `--scenario escort_home`: play a set-up situation from `configs/scenarios/` instead of a full match. Copy one of those files to make your own
- `--red Hammer --blue Spider`: choose the commanders
- `--map`, `--seconds`, `--seed`: choose the match. The same seed always gives the same match, so you can compare before and after a change
- `--name before`: keep a replay beside others made with the same options, instead of replacing them
- `--refresh`: bring the page up to date without recording anything

To link to a moment: `index.html#replay=skyline_seed1&t=20&player=BotR1`.

### Map authoring
Besides `blocks`, a map can have `pads`, such as `{"pos": [4, 0, 0], "speed": 10}` (10 lifts a player about 5 m), and `portals`, such as `{"a": [-20, 0, 0], "b": [20, 0, 4]}`. Positions are at floor height.

Map JSON files now support constructive solid geometry style operations alongside simple axis-aligned blocks. Each entry inside `blocks` can be either a classic block with `pos`, `size`, and `box_type`, or an operation node with an `op` and nested `children`/`shapes`. Supported operations are `union`, `intersect`, and `subtract` (aliases: `add`, `merge`, `difference`, `minus`, `and`). Operations inherit the parent `box_type` by default, but any node can override it.

Example snippet:
```json
{
  "op": "subtract",
  "box_type": 2,
  "children": [
    { "pos": [0, 0, 1], "size": [20, 12, 2] },
    { "pos": [0, 0, 1], "size": [6, 6, 2] }
  ]
}
```
The above carves a square hole out of a larger platform while keeping the result voxel-aligned to `cube_size`.

Tactical navigation metadata can be embedded under an optional `nav` block:

```json
"nav": {
  "nodes": [
    { "id": "mid_cover", "pos": [0, 12, 0], "type": "cover", "tags": ["mid", "defend"], "facing": [0, -1, 0], "radius": 1.8 }
  ],
  "links": [
    { "from": "mid_cover", "to": "enemy_ramp", "weight": 1.2 }
  ]
}
```
Nodes describe reusable tactical anchor points (cover, perch, flank, regroup) with optional tags, facing vectors, and influence radius; links specify directed or bidirectional connections that future bot logic can traverse.

### Bot debug overlay
Set `BOT_DEBUG=1` when launching the client (e.g. `BOT_DEBUG=1 python client.py`) to enable a live bot decision overlay. Press `F9` in-game to toggle the panel; it shows each bot’s current high-level behaviour, score, and target for quick debugging.

Clients mirror many of these options in `configs/client_settings.json` (video, audio, HUD, cosmetics, discovery preferences).


## On a Windows computer
`python tools/make_windows_client.py LaserTag-Windows.zip` packs the desktop game in the same way: unblock, extract, double-click `Play Laser Tag`. It lists the servers nearby, and `--server "Game night=192.168.1.20:50007"` adds others to that list. One zip serves both ordinary computers and Windows 11 on ARM.

`python tools/make_windows_server.py LaserTagServer-Windows.zip` packs the server with its own Python, also when you run it on Linux. On Windows, unblock the zip, extract it and double-click `Start Server`: the window says what address to fill in on the phones. It also runs on Windows 11 on ARM, as an x64 program, since Panda3D has no version for that.

## On the internet
Put a code that is hard to guess in a file, and start the server with it:
```bash
python -c "import secrets; print(secrets.token_hex(6))" > join-code.txt
python server.py --code-file join-code.txt --no-discovery --map crossroads bearpit wormhole
```
- Only TCP port `50007` has to be open. `--no-discovery` keeps the server from answering on the local network, which is of no use there.
- Players give the code with `python client.py --host ADDRESS --code CODE`, or in the menu of the Android app from version 1.6. The app can also be built with the address and the code filled in, see [android/README.md](android/README.md).
- `max_players` and `max_spectators` in `configs/defaults.json` say how many may come in. Each team keeps five players, and robots make room for people.
- Connections that say nothing are closed after 5 seconds, one address cannot connect all the time, and a client that sends too much is read more slowly.
- If the game breaks down, the server ends with an error, so let something like systemd with `Restart=on-failure` start it again.
- The code keeps strangers out, but it is not a password for anything important: it goes over the network as plain text.

## Architecture Notes
- `game/player_movement.py` moves players: running, jumping, falling and colliding with blocks. It needs neither Panda3D nor Bullet, so clients run the same code. `game/prediction.py` uses it to move you at once and then agree with the server. Bullet handles grenades and ragdolls.
- `server.py` bootstraps Panda3D/Bullet, constructs the ECS world, spawns flags & players as entities, and runs pre/post physics systems each frame.
- `game/ecs/` contains component definitions, the minimal ECS world, movement/combat/collision systems, snapshot serialization, and view facades for legacy code.
- `common/net.py` handles LAN discovery (UDP broadcast) and TCP JSON streams.
- `world/map_adapter.py` converts authored maps into voxel grids for chunking and physics.
- `game/bot_ai.py` supplies Simple and A* brains; the server updates them at 10 Hz and feeds decisions into `PlayerInput` components.
- `client.py` renders the arena, handles input, interpolation, HUD (including `scoreboard.py`), and applies server snapshots.

## Project Layout
```
laser_tag_ctf/
  client.py              # Panda3D client, input/HUD, networking
  server.py              # Authoritative server, ECS systems, bots, flags
  scoreboard.py          # Tab scoreboard overlay used by client
  render/hud.py          # everything else on the screen; its pictures are drawn in render/icons.py
  common/net.py          # TCP JSON protocol + LAN discovery support
  configs/               # Server & client configuration presets/state
  game/
    ecs/                 # ECS components, systems, replication helpers
    bot_ai.py            # Simple & A* bot brains
    map_gen.py           # Map data schema + JSON helpers
    constants.py         # Shared gameplay constants/enums
    transform.py         # Math helpers (angles, movement deltas)
    surface_nav.py       # Finds routes over ledges, gaps, launch pads and portals
    player_movement.py   # How players move and collide with blocks
    bot_movement.py      # Moves a bot along its route
    arena_features.py    # Launch pads and portals
    prediction.py        # Moves you at once, then agrees with the server
    rewind.py            # Checks shots against what the shooter saw
    shooting.py          # Spread, and what a shot hits
    blasters.py          # The three blasters, and the rules for each
    noise.py             # What makes a noise, and how much of it gets to you
    noise_finder.py      # Works out what there is to hear from the server's updates
  render/                # Chunk meshes, block textures, arena themes, sounds
  sounds/                # Effects and music, made by tools/make_sounds.py
  tests/                 # Unit and integration tests
  tools/                 # Development scripts/utilities
  requirements.txt
  README.md
```

## Feature Status & Roadmap
- ✅ Hit-scan lasers that walls stop, recoil decay, ragdoll knockback, grenade AoE tags
- ✅ ECS-driven movement/combat/collision; snapshots sourced directly from components
- ✅ Pulse tracers, with your own drawn the moment you fire (`render/tracers.py`)
- ✅ First-person arm blaster with recoil and muzzle flash (`render/view_model.py`)
- ✅ Live scoreboard, killfeed, message feed in client HUD
- ✅ Your own movement is predicted on the client and reconciled with the server (`game/prediction.py`)
- 🚧 There are no accounts, and what players send is not encrypted. See [On the internet](#on-the-internet) before you let strangers reach a server
- ✅ Sounds you can place, and music (`render/sounds.py`)
- 🚧 Robots do not hear yet
- 🚧 Additional game modes (multi-flag, king-of-the-hill) can be layered by adding systems/components

## Testing
Run the whole suite before merging a change into `feature/ai_plus`:
```bash
python -m pytest -n 6
```
For a quicker check while working, skip the slower integration tests:
```bash
python -m pytest -n 6 -m "not slow"
```
The client test runs in a virtual display and is skipped if `xvfb-run` is missing (`sudo apt install xvfb`). Tests marked `xfail` cover known bugs and name their GitHub issue; remove the marker when the bug is fixed.

## Troubleshooting
- **No server found via LAN**: ensure UDP broadcast is allowed on port 50000 or join via `--host`.
- **Physics jitter**: verify `tick_hz` and `snapshot_hz` align with client frame timing; reducing beam/fuse speeds can help on low-end hardware.
- **Panda3D import errors**: reinstall Panda3D with `pip install panda3d` after activating the virtualenv, or install platform-specific prerequisites.

Happy tagging!
