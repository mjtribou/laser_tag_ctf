# Laser Tag for Android

A client for phones that plays on the same `server.py` as the desktop client. It is written in Kotlin with OpenGL ES 3.0 and uses no other libraries. It needs Android 8.0 or newer.

## Build
You need JDK 17 and the Android SDK (platform 35 and build tools 35.0.0). Set `ANDROID_HOME`, then:

```bash
cd android
./gradlew :app:assembleRelease
```
The app is then in `app/build/outputs/apk/release/app-release.apk`.

- To have your server filled in from the start, put `laserTag.server=ADDRESS:PORT` in `android/local.properties`. Git ignores that file. When the server moves, add `laserTag.formerServer=OLD_ADDRESS:PORT`, and everyone who has never entered another address moves along.
- If your server asks for a join code, put it in the same file as `laserTag.code=CODE` (letters, digits and hyphens). Anyone who has the app can then join without typing anything, so only give it to those you want there.
- The app is signed with the debug key of the computer that builds it. Keep building on the same computer, or Android will refuse the update until you remove the old app.
- **The arenas and sounds are part of the app.** Build and install it again after changing anything in `configs/maps`, `configs/noises.json`, `models` or `sounds`.

## Install
Copy the APK to the phone and open it there. Android asks once whether that app (your browser or file manager) may install apps. With a cable and USB debugging, `adb install -r app-release.apk` does the same.

## Find a server
The menu lists the servers on your local network by themselves, with the arena and how many people are in it. It also lists your usual server and the last ones you joined, wherever they are. Tap one and then **Play**. If there is only one, it is chosen for you. A server on another network, or one started with `--no-discovery`, has to be filled in by hand the first time. A guest network often keeps devices from seeing each other.

## Play
| | Touch | Gamepad |
|---|---|---|
| Move | Put a thumb down anywhere on the left | Left stick |
| Look | Drag anywhere on the right, also from a button | Right stick |
| Fire | Tap anywhere, or hold one of the two fire buttons | Right trigger or R1 |
| Jump | Arrows up | A |
| Walk, which is nearly silent | Walk, once to walk and again to run | B |
| Grenade or gadget | Hold to throw further | Left trigger or L1 |
| Choose a blaster | The cards between rounds, or the button above Fire while you are out | X, for the next one |
| Choose a gadget | The cards below those | Press the left stick, for the next one |
| Scoreboard | Top right | Y or Select |
| Menu | Top left, or go back | Start |

Before every round you choose a gadget to throw: Blast takes two of the three bars from whoever is near, Smoke hides what is behind it from people and robots, and a Sensor shows enemies near it on the map. Shoot enemy sensors to break them. You choose a blaster, too: Pulse, Scatter for close up, or Longshot for far away. What you choose while you are out you get in the next round, and the app remembers it. Only two in a team can have the same blaster; if yours is taken, its card says what you get instead. The marks of the crosshair move apart as far as your shots may stray, which is more the faster you go.

A tap fires one shot at what was in the crosshair when your finger came down, also while other fingers move and aim. It has to be shorter than 0.2 seconds and hardly move, or it is a slide. **Tap to fire** and **Show fire buttons** in the settings turn either way of firing off, though the buttons stay if you turn tapping off. While you are out of a round, a tap goes on to the next teammate.

In a round, the commander of your team may show what it would have you do: a line at the top, and a marker where to go with the metres to it, or an arrow if you have to turn. The pictures are a flag to take, a shield for a teammate to escort, a crosshair to hunt, an eye for a place to hold and an arrow for where to bring the flag. Beside the text, a grenade means to throw one ahead first, two arrows down to stay put and wait, and a clock when to be there. Once you are there, an eye marks what to watch. You may ignore all of it, or turn off **Commander hints** in the settings.

With **Mark enemies that teammates see**, which is off at first, a diamond in the colour of the other team marks each enemy whom a teammate sees and you do not, through walls. When nobody sees them any more, it stays where they were last and fades within three seconds.

If you leave the app for more than a few seconds it leaves the match, and joins again when you return. If the game stutters, set Graphics to Fast.

**Unsteady connection** below the clock means that updates stay away or answers take long, so you may be pulled back to where the server has you. The number is the delay.

**Share log** in the menu passes on the app's notes about its connection and its pictures, for example to find out why you were pulled back. They do not say where the server is.

## Your robot
**Your robot** in the menu has hats, patterns and colours to choose, with the robot beside them. Tap the robot to see it in the other team. Everyone sees your choice from the next match on.

## The show
Before a match the teams are introduced, and afterwards the winners pose with their best player in front. The server directs all of it, and the app only films. **Skip** at the bottom right, or A on a gamepad, goes on as soon as everyone who is there has pressed it. It is shorter if you have seen the long one in the last six hours.

## Sound
You hear where things happen, and headphones make that a lot clearer: with them each ear hears a sound as it would round a head. What is behind you is duller, and what is behind a wall much duller and quieter. The app finds out whether you wear any. If it guesses wrong, set **Made for** in the settings. Running gives you away from about 30 m, and walking hardly at all.

**Effects** and **Music** have their own volumes, and **Sound** turns everything off. There is no music while there is something to listen for, and none at all if you were already playing your own.

## Watch
While you are out of a round you watch your teammates, from behind or through their own eyes: the **View** button at the bottom changes that.

**Watch** in the menu shows a match without taking a place in it. The **View** button changes how you look at it:

| View | Touch | Gamepad |
|---|---|---|
| Follow a robot | Arrows for the previous and next one, drag to look around it | L1 and R1, right stick |
| First person: what a robot sees | Arrows for the previous and next one | L1 and R1 |
| From above | Pinch to zoom, drag to move | |
| Fly, through walls too | As when playing, with arrows for up and down | Sticks, A and B |

X on a gamepad also changes the view. While **Find the action** is on, the camera goes to whoever is capturing, has a flag or is shooting. It turns off when you pick a robot yourself. On the view from above, a yellow ring and a flag mark whoever has a flag, a faint flag cannot be picked up now, and a cross is where someone was tagged out.

## Test
```bash
./gradlew :core:test -PlaserTag.python=/path/to/venv/bin/python
```
This runs the game's own Python code (`tools/what_python_does.py`) and checks that the app moves, shoots and reads arenas in the same way, so Python needs the packages in `requirements.txt`. The prediction only works if both agree, so run this after changing how players move.

To play a match without a phone or a screen, with a simple bot at the controls:
```bash
./gradlew :core:headless --args="HOST PORT SECONDS"
```
Add `watch` after the seconds to watch instead, or `tap` to fire by tapping. With `hear=FILE.wav` at the end, it writes down what there was to hear.

## Layout
- `core`: everything that does not need Android. The connection, prediction, interpolation, HUD texts, meshes, and mixing the sound.
- `app`: the graphics, the touch controls, the menus and the way to the phone's speakers.
