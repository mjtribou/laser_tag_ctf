package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.net.ServerSocket
import kotlin.concurrent.thread
import kotlin.math.abs

class ShowTest {
    private val game = File(System.getProperty("game"))
    private fun arena(name: String) = Arena.parse(game.resolve("configs/maps/$name.json").readText(), name)

    private fun script(kind: String = "intro", began: Double = 10.0, of: Double = 4.0, long: Boolean = true) = """{"kind": "$kind", "began": $began, "of": $of, "long": $long, "cast": [1, 2],
        "shots": [{"t": [0, 2], "eye": [[0, -10, 2], [4, -10, 2]], "look": [[0, 0, 2], [4, 0, 2]]}, {"t": [2, 4], "eye": [[0, 0, 5], [0, 0, 5]], "look": [[5, 0, 0], [5, 0, 0]]}],
        "cards": [{"t": [0.5, 2], "over": "In", "title": "Saltmarket", "line": "Fish"}, {"t": [2.2, 4], "team": 1, "icon": "star", "over": "Led by", "title": "Warden", "line": "Posts"}],
        "cues": [[0, "show_intro"], [2, "show_warden"]], "skip": [1, 2]}""".replace("\n", " ")
    private fun show(kind: String = "intro", began: Double = 10.0, long: Boolean = true) = Show.parse(Json.parseObject(script(kind, began, long = long)))!!

    @Test fun filmsWhatTheServerSays() {
        val s = show()
        val first = s.camera(0.0)!!
        assertEquals(Vec(0.0, -10.0, 2.0), first.eye); assertEquals(0.0, first.yaw, 1e-9); assertEquals(0.0, first.pitch, 1e-9)
        assertEquals("slowly at first", 4.0 * 0.15625, s.camera(0.5)!!.eye.x, 1e-9)
        assertEquals(2.0, s.camera(1.0)!!.eye.x, 1e-9)
        val cut = s.camera(2.0)!!
        assertEquals(Vec(0.0, 0.0, 5.0), cut.eye); assertEquals(270.0, cut.yaw, 1e-9); assertEquals(-45.0, cut.pitch, 1e-9)
        assertEquals("it stays at the end", cut, s.camera(9.0))
        assertEquals(listOf(null, "Saltmarket", null, "Warden"), listOf(0.4, 0.5, 2.1, 2.2).map { s.card(it)?.title })
        assertEquals(1, s.card(3.0)!!.team); assertEquals("star", s.card(3.0)!!.icon); assertNull(s.card(1.0)!!.team)
        assertEquals(listOf(1, 2), listOf(s.skips, s.audience))
    }

    @Test fun takesNonsenseForNothing() {
        assertNull(Show.parse(Json.parseObject("""{"kind": "ballet"}""")))
        assertNull(Snapshot.parse(Json.parseObject("""{"time": 1}""")).show)
        val s = Show.parse(Json.parseObject("""{"kind": "intro", "shots": [{"t": [0], "eye": 3}, 7], "cards": [[]], "cues": [["x", 1], 4], "cast": ["a"], "skip": 2}"""))!!
        assertFalse("nothing to film", s.filmed)
        assertNull(s.camera(1.0)); assertNull(s.card(1.0))
    }

    @Test fun playsEachTuneOnceAndNoneMuchTooLate() {
        val film = Filming({}, {})
        assertEquals(emptyList<String>(), film.update(null, 9.0))
        assertEquals(listOf("show_intro"), film.update(show(), 10.1))
        assertEquals(emptyList<String>(), film.update(show(), 10.2))
        assertEquals(listOf("show_warden"), film.update(show(), 12.0))
        assertEquals(emptyList<String>(), film.update(show(), 12.1))
        assertEquals("the next one is another", listOf("show_intro"), film.update(show("outro", 30.0), 30.3))
        assertEquals("someone who comes in the middle", emptyList<String>(), Filming({}, {}).update(show(), 11.0))
    }

    @Test fun canBeSkippedButNotByAccident() {
        val sent = ArrayList<Map<String, Any?>>(); val film = Filming({ sent.add(it) }, {})
        film.skip()
        film.update(show(), 10.5)
        assertFalse(film.hud()!!.maySkip); film.skip()
        assertEquals(0, sent.size)
        film.update(show(), 11.2)
        assertTrue(film.hud()!!.maySkip); film.skip(); film.skip()
        assertEquals(listOf(mapOf("type" to "skip")), sent)
        assertTrue(film.hud()!!.skipped)
        assertFalse(film.hud()!!.leaving)
        film.update(show(), 11.8)
        assertTrue("the card is about to go", film.hud()!!.leaving)
    }

    @Test fun remembersTheLongOneOnlyIfItWasSeenToTheEnd() {
        fun seen(long: Boolean, until: Double, skip: Boolean = false, from: Double = 10.0, step: Double = 0.1): Int {
            var n = 0; val film = Filming({}, { n++ })
            var at = from
            while (at < until) { film.update(show(long = long), at); at += step }
            film.update(show(long = long), until)
            if (skip) film.skip()
            film.update(show("you", until), until)
            film.update(null, until + 3)
            return n
        }
        assertEquals(1, seen(true, 13.9))
        assertEquals(0, seen(true, 12.0)); assertEquals(0, seen(false, 13.9)); assertEquals(0, seen(true, 13.9, skip = true))
        assertEquals("came at the end of it", 0, seen(true, 13.9, from = 13.0))
        assertEquals("the phone was busy", 0, seen(true, 13.9, step = 3.0))
    }

    @Test fun fliesRoundYourRobotIntoItsEyes() {
        val a = arena("saltmarket")
        val eyes = Camera(a.base(RED) + Vec(0.0, 0.0, 1.5), 270.0, 8.0)
        val (front, far) = Show.flight(0.0, eyes, a.blocks)
        assertEquals("from in front", eyes.eye.x + far, front.eye.x, 1e-6)
        assertEquals(90.0, front.yaw, 1e-9); assertEquals(Show.FLIGHT, far, 1e-6)
        val (there, left) = Show.flight(1.0, eyes, a.blocks)
        assertEquals(eyes, there); assertEquals(0.0, left, 0.0)
        var before = Show.flight(0.0, eyes, a.blocks)
        for (i in 1..120) {
            val now = Show.flight(i / 120.0, eyes, a.blocks)
            assertTrue("it goes smoothly", (now.first.eye - before.first.eye).length() < 0.2 && now.second <= before.second + 1e-9)
            before = now
        }
        // With a wall in front of it there is less room.
        val blocks = Blocks(mapOf(Blocks.Cell(2, 0, 1) to 1), 1.0)
        assertEquals(1.25, Show.flight(0.0, Camera(Vec(0.5, 0.5, 1.5), 270.0, 0.0), blocks).second, 1e-6)
    }

    /** What game/show.py really sends. See tools/what_python_does.py. */
    @Test fun understandsTheServersOwnShow() {
        val file = File(System.getProperty("expected")).resolve("show.json")
        assumeTrue("not recorded", file.exists())
        val all = Json.parseObject(file.readText()); val blocks = arena("saltmarket").blocks
        for ((name, cards, people) in listOf(Triple("intro", 3, 10), Triple("outro", 2, 5))) {
            val s = Show.parse(all[name].asMap())!!
            assertEquals(name, s.kind.name.lowercase()); assertTrue(s.filmed && s.long)
            assertEquals(cards, s.cards.size); assertEquals(people, s.cast.size); assertTrue(s.cues.isNotEmpty() && s.cues.all { it.sound.startsWith("show_") })
            assertEquals(s.of, s.shots.last().until, 0.02)
            for (i in 0..200) {
                val c = s.camera(s.of * i / 200)!!
                assertEquals("not in a wall", null, Shooting.distanceToWall(blocks, c.eye, Vec(0.0, 0.0, 1.0), 0.01))
                assertTrue(c.pitch in -89.0..20.0)
            }
            assertTrue(s.cards.all { it.title.isNotEmpty() && it.line.isNotEmpty() && s.card(it.from + 0.01) == it })
        }
        assertEquals("star", Show.parse(all["outro"].asMap())!!.cards[0].icon)
    }

    @Test fun thoseWhoWatchSeeItToo() {
        ServerSocket(0).use { server ->
            thread(isDaemon = true) {
                while (true) server.accept().use { s ->
                    val lines = s.getInputStream().bufferedReader(); val out = s.getOutputStream()
                    if (Json.parseObject(lines.readLine())["type"] == "info") { out.write("{\"type\": \"info\", \"map\": \"saltmarket\"}\n".toByteArray()); return@use }
                    out.write("{\"type\": \"welcome\", \"pid\": null, \"spectator\": true}\n".toByteArray())
                    for (i in 0 until 200) {
                        val t = 12.5 + i / 30.0
                        val show = if (t < 14.0) script("intro", 10.0) else if (t < 16.4) script("you", 14.0) else null
                        out.write("""{"type": "state", "time": $t, "players": [{"pid": 1, "name": "a", "team": 0, "z": 1, "alive": true}]${if (show == null) "" else ", \"show\": $show"}}""".plus("\n").toByteArray())
                        Thread.sleep(33)
                    }
                }
            }
            val client = GameClient("127.0.0.1", server.localPort, Visit("me", watch = true)) { arena(it.arena) }
            client.start()
            val watch = WatchControls(); var on: Spectator? = null
            fun play(until: (Spectator) -> Boolean): Spectator {
                val end = seconds() + 12
                while (seconds() < end) {
                    Thread.sleep(5)
                    val s = on ?: client.session?.let { Spectator(it, Controls(), watch) }.also { on = it } ?: continue
                    s.update(seconds(), 0.005)
                    if (s.view != null && until(s)) return s
                }
                throw AssertionError("nothing to see: ${client.status}")
            }
            for (way in Way.entries.dropLast(1)) {
                val s = play { it.filming.on }
                assertEquals(s.filming.camera, s.picture); assertEquals(s.filming.camera, s.listener)
                assertNull(s.inside); assertFalse(s.fromAbove); assertEquals("Warden", s.hud(seconds()).show!!.card!!.title)
                watch.nextWay(); play { true }
            }
            val s = play { it.filming.show?.kind == Show.Kind.YOU }
            assertEquals("there is nobody to fly into", s.camera, s.picture); assertNull(s.hud(seconds()).show)
            client.leave()
        }
    }

    /** Joins a pretend server as a player, and goes through a show from the first picture to the round. */
    @Test fun takesTheCameraAndYourHandsAndGivesThemBack() {
        ServerSocket(0).use { server ->
            val got = java.util.concurrent.CopyOnWriteArrayList<Map<String, Any?>>()
            thread(isDaemon = true) {
                while (true) server.accept().use { s ->
                    val lines = s.getInputStream().bufferedReader()
                    val hello = Json.parseObject(lines.readLine()); val out = s.getOutputStream()
                    if (hello["type"] == "info") { out.write("{\"type\": \"info\", \"map\": \"saltmarket\"}\n".toByteArray()); return@use }
                    got.add(hello)
                    thread(isDaemon = true) { try { while (true) got.add(Json.parseObject(lines.readLine() ?: break)) } catch (_: Exception) {} }
                    out.write("{\"type\": \"welcome\", \"pid\": 1, \"team\": 0}\n".toByteArray())
                    for (i in 0 until 400) {
                        val t = 10.0 + i / 30.0
                        val show = if (t < 14.0) script("intro", 10.0) else if (t < 16.4) script("you", 14.0, 2.4) else null
                        val people = listOf(1, 2, 11).joinToString { """{"pid": $it, "name": "p$it", "team": ${it / 10}, "x": ${-46 + it}, "y": 0, "z": 0.95, "yaw": 200, "alive": true, "human": ${it < 3}}""" }
                        out.write("""{"type": "state", "time": $t, "players": [$people], "flags": [], "you": null, "rounds": {"round": 1, "phase": "ready", "seconds": 5}${if (show == null) "" else ", \"show\": $show"}}""".plus("\n").toByteArray())
                        Thread.sleep(33)
                    }
                }
            }
            var seen = false
            val client = GameClient("127.0.0.1", server.localPort, Visit("me", showSeen = { seen }, onShowSeen = { seen = true })) { arena(it.arena) }
            client.start()
            val controls = Controls(); var g: Game? = null; val heard = ArrayList<String>()
            fun play(until: (Game) -> Boolean): Game {
                val end = seconds() + 12; var last = seconds()
                while (seconds() < end) {
                    Thread.sleep(5)
                    val game = g ?: client.session?.let { Game(it, controls) }.also { g = it } ?: continue
                    val now = seconds(); game.update(now, now - last); last = now
                    game.noises.filter { it.at == null }.mapTo(heard) { it.kind }
                    if (game.view != null && until(game)) return game
                }
                throw AssertionError("nothing to see: ${client.status}")
            }
            play { it.filming.on && it.filming.time > 0.3 }
            val me = g!!
            assertEquals(false, got[0]["show_seen"])
            assertTrue(me.fromOutside); assertNull(me.inside)
            assertEquals(me.filming.camera, me.picture)
            val (yaw, pitch) = me.yaw to me.pitch
            controls.turn(70.0, 20.0); controls.forward = 1.0; controls.pressFire(); controls.pressJump()
            play { it.filming.time > 1.3 }
            assertEquals(yaw, me.yaw, 1e-9); assertEquals(pitch, me.pitch, 1e-9)
            assertEquals("Saltmarket", me.hud(seconds()).show!!.card!!.title)
            me.filming.skip()  // the other one goes on watching
            controls.release()
            play { it.filming.show?.kind == Show.Kind.YOU && it.filming.time > 0.1 }
            assertEquals("nothing on the screen yet", ShowHud(flying = true), me.hud(seconds()).show)
            val base = { team: Int -> me.arena.base(team) }
            val enemy = Math.toDegrees(kotlin.math.atan2(base(RED).x - base(BLUE).x, base(BLUE).y - base(RED).y)).mod(360.0)
            assertEquals("facing the enemy again", enemy, me.yaw, 1e-6)
            assertTrue(me.fromOutside)
            assertTrue("looking back at it", abs(lerpDegrees(me.yaw, me.picture!!.yaw, 1.0) - me.yaw) > 150)
            controls.turn(10.0, 0.0)
            play { !it.fromOutside }
            assertEquals("not yours to turn yet", enemy, me.yaw, 1e-6)
            assertEquals(1, me.inside)
            play { it.filming.show == null }
            assertNull(me.hud(seconds()).show)
            controls.turn(10.0, 0.0)
            play { it.yaw != enemy }
            assertEquals("your hands are your own again", 10.0, lerpDegrees(enemy, me.yaw, 1.0) - enemy, 1e-6)
            assertEquals(me.camera, me.picture)
            assertEquals(listOf("show_intro", "show_warden", "show_intro", "show_warden").take(heard.size), heard)
            assertTrue(got.any { it["type"] == "skip" })
            assertTrue(got.filter { it["type"] == "input" }.none { (it["data"] as Map<*, *>).let { d -> d["fire"] == true || d["mx"] != 0.0 || d["mz"] != 0.0 } })
            assertFalse("skipped", seen)
            client.leave()
        }
    }
}
