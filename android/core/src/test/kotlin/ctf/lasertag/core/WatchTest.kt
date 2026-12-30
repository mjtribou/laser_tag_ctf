package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.net.ServerSocket
import kotlin.concurrent.thread
import kotlin.math.abs

class WatchTest {
    private val game = File(System.getProperty("game"))
    private fun arena(name: String) = Arena.parse(game.resolve("configs/maps/$name.json").readText(), name)

    private val all = listOf(1, 2, 3, 11, 12, 13)  // the first three are red
    private fun json(time: Double = 1.0, out: Set<Int> = emptySet(), who: List<Int> = all, carrier: Int? = null, at: Map<Int, Double> = emptyMap(), more: String = "") =
        """{"type": "state", "time": $time, "players": [${who.joinToString { """{"pid": $it, "name": "p$it", "team": ${it / 10}, "x": ${at[it] ?: (30.0 + it)}, "z": 1, "yaw": 90, "alive": ${it !in out}}""" }}],
            "flags": [{"team": 2, "carried_by": $carrier}] $more}""".replace("\n", " ")
    private fun shown(out: Set<Int> = emptySet(), who: List<Int> = all, carrier: Int? = null, at: Map<Int, Double> = emptyMap(), more: String = "") =
        Snapshot.parse(Json.parseObject(json(1.0, out, who, carrier, at, more)))
    private val rounds = """, "rounds": {"round": 1, "phase": "live", "seconds": 60}"""
    private val none = emptyList<Vec>()

    @Test fun findsTheActionWithoutJumpingAbout() {
        val d = Director()
        d.update(0.0, shown(), none)
        assertEquals(1, d.pid)
        d.shot(1.0, 12); d.update(1.0, shown(), none)
        assertEquals("too soon", 1, d.pid)
        d.shot(5.5, 12); d.update(5.5, shown(), none)
        assertEquals("shooting", 12, d.pid)
        d.update(8.0, shown(carrier = 2), none)
        assertEquals("too soon again", 12, d.pid)
        d.update(10.6, shown(carrier = 2), none)
        assertEquals("the carrier", 2, d.pid)
        for (t in 11..40) { d.shot(t.toDouble(), 13); d.update(t.toDouble(), shown(carrier = 2), none) }
        assertEquals("still the carrier", 2, d.pid)
        d.update(41.0, shown(), none)
        assertEquals("nobody is shooting any more", 13, d.also { it.shot(41.0, 13); it.update(41.0, shown(), none) }.pid)
        d.update(60.0, shown(), none)
        assertEquals("nothing better", 13, d.pid)
    }

    @Test fun followsWhoeverIsCapturing() {
        val points = listOf(Vec(0.0, 0.0, 0.0), Vec(50.0, 0.0, 0.0))
        val capture = """, "rounds": {"round": 1, "phase": "live", "seconds": 60, "capture": {"team": 1, "seconds": 3, "of": 5, "point": 1}}"""
        val d = Director()
        d.update(0.0, shown(at = mapOf(12 to 51.0, 2 to 50.0, 13 to 1.0), more = capture), points)
        assertEquals("only their own team, and at the right point", 12, d.pid)
        // Only the one with the flag captures, not whoever stands beside them.
        val e = Director()
        e.update(0.0, shown(carrier = 13, at = mapOf(12 to 51.0, 13 to 49.0), more = capture), points)
        assertEquals(13, e.pid)
    }

    @Test fun goesOnWhenTheyAreOut() {
        val d = Director()
        d.update(0.0, shown(more = rounds), none)
        d.update(1.0, shown(setOf(1), more = rounds), none)
        assertEquals("see what happened", 1, d.pid)
        d.update(1.0 + Director.LINGER, shown(setOf(1), more = rounds), none)
        assertEquals("a teammate", 2, d.pid)
        d.update(4.0, shown(all.toSet(), more = rounds), none); d.update(9.0, shown(all.toSet(), more = rounds), none)
        assertEquals("nobody left", 2, d.pid)
        d.update(10.0, shown(more = rounds), none)
        assertEquals("a new round", 2, d.pid)
        d.update(11.0, shown(who = listOf(3, 11)), none)
        assertEquals("they left", 3, d.pid)
        d.update(12.0, shown(who = emptyList()), none)
        assertEquals("an empty server does no harm", 3, d.pid)
    }

    @Test fun staysWithTheRobotYouPick() {
        val d = Director()
        d.update(0.0, shown(), none)
        val seen = List(6) { d.pick(0.1, shown(), 1); d.pid }
        assertEquals(listOf(2, 3, 11, 12, 13, 1), seen)
        d.pick(0.2, shown(), -1); assertEquals(13, d.pid)
        d.pick(0.3, shown(setOf(12, 11)), -1); assertEquals("skips those who are out", 3, d.pid)
        assertFalse(d.auto)
        d.update(20.0, shown(carrier = 12), none); assertEquals(3, d.pid)
        d.update(21.0, shown(setOf(3)), none); d.update(60.0, shown(setOf(3)), none)
        assertEquals("comes back in classic mode", 3, d.pid)
        d.update(61.0, shown(more = rounds), none)
        d.update(62.0, shown(setOf(3), more = rounds), none); d.update(65.0, shown(setOf(3), more = rounds), none)
        assertEquals("but not in a round", 11, d.pid)
        assertFalse(d.auto)
        assertNull(Director().also { it.pick(0.0, shown(who = emptyList()), 1) }.pid)
        assertEquals(1, Director().also { it.pick(0.0, shown(), 1) }.pid)
        assertEquals(13, Director().also { it.pick(0.0, shown(), -1) }.pid)
    }

    private fun robot(at: Vec, yaw: Double, pid: Int = 1) = shown().player(pid)!!.let { ShownPlayer(it, at, yaw, 0.0, Vec.ZERO) }

    @Test fun looksFromHigherUpWithAWallBehind() {
        val b = Blocks((-5..5).flatMap { x -> (0..3).map { z -> Blocks.Cell(x, -1, z) to 0 } }.toMap(), 2.0)  // up to y = 0
        val back = robot(Vec(0.0, 0.9, 0.0), 0.0)
        val v = FollowView(); val c = v.camera(0.0, 0.01, back, 0.0, 0.0, b)
        assertTrue("$c", c.pitch < -50 && (c.eye - back.at).length() > 2.0 && c.eye.y > 0.05)
        var after = c
        for (i in 1..200) after = v.camera(i * 0.01, 0.01, robot(Vec(0.0, 9.0, 0.0), 0.0), 0.0, 0.0, b)
        assertEquals("and back down in the open", -10.0, after.pitch, 1.0)
    }

    @Test fun followsFromBehindAndDriftsBack() {
        val a = arena("reactor"); val high = Vec(0.0, 0.0, 60.0)
        val v = FollowView()
        var c = v.camera(0.0, 0.01, robot(high, 90.0), 0.0, 0.0, a.blocks)
        assertEquals("yaw 90 faces -x, so the camera is at +x", 3.9, c.eye.x, 0.15)
        assertEquals(90.0, c.yaw, 1e-9)
        var t = 0.0
        fun wait(seconds: Double, yaw: Double) { val end = t + seconds; while (t < end) { t += 0.01; c = v.camera(t, 0.01, robot(high, yaw), 0.0, 0.0, a.blocks) } }
        v.camera(t, 0.01, robot(high, 90.0), 70.0, 0.0, a.blocks)
        wait(2.0, 90.0); assertEquals("stays where you turned it", 160.0, c.yaw, 1e-6)
        wait(5.0, 90.0); assertEquals("and goes back", 90.0, c.yaw, 0.5)
        wait(4.0, 350.0); assertEquals("the short way round", 350.0, c.yaw, 0.5)
        c = v.camera(t, 0.01, robot(high, 200.0, 2), 0.0, 0.0, a.blocks)
        assertEquals("at once for another robot", 200.0, c.yaw, 1e-9)
        c = v.camera(t, 0.01, robot(high, 200.0, 2), 0.0, -500.0, a.blocks)
        assertTrue(c.pitch >= -89)
    }

    @Test fun staysThisSideOfWallsEverywhere() {
        for (name in listOf("warp_works", "crossroads")) {
            val a = arena(name); val b = a.blocks
            for (base in listOf(a.redBase, a.blueBase) + a.flagStands + a.capturePoints + a.portals.map { it.a }) for (yaw in 0 until 360 step 15) {
                val at = base + Vec(0.0, 0.0, 1.0)
                val e = FollowView().camera(0.0, 0.01, robot(at, yaw.toDouble()), 0.0, 0.0, b).eye
                val top = Watching.shoulder(at)
                fun solid(p: Vec) = b.solid(Math.floor(p.x / b.cube).toInt(), Math.floor(p.y / b.cube).toInt(), Math.floor(p.z / b.cube).toInt())
                if (!solid(top)) for (i in 0..20) assertFalse("$name $base $yaw", solid(top.mix(e, i / 20.0)))
            }
        }
    }

    @Test fun seesEveryArenaFromAbove() {
        for (file in game.resolve("configs/maps").listFiles()!!.filter { it.extension == "json" }) for (aspect in listOf(16.0 / 9, 2.2)) {
            val a = arena(file.nameWithoutExtension); val v = AboveView(a)
            fun project(p: Vec): Vec {
                val c = v.camera(aspect)
                val m = Mat4.times(Mat4.perspective(AboveView.FOV, aspect, 1.0, 2000.0), Mat4.view(c.eye, c.yaw, c.pitch))
                val w = m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15]
                return Mat4.apply(m, p) * (1.0 / w)
            }
            for (x in listOf(-0.5, 0.5)) for (y in listOf(-0.5, 0.5)) project(Vec(x * a.sizeX, y * a.sizeY, 0.0)).let {
                assertTrue("${a.name} $it", abs(it.x) <= 0.96 && it.y in -0.95..0.69)
            }
            assertTrue("red is on the left or in front", project(a.redBase).x < project(a.blueBase).x - 0.3 || project(a.redBase).y < project(a.blueBase).y - 0.3)

            // What is under the fingers stays there while zooming.
            val place = a.redBase.copy(z = 0.0)
            val before = project(place); val right = before.x * aspect / 2; val up = before.y / 2
            repeat(10) { v.move(0.0, 0.0, 1.1, right, up) }
            assertEquals(2.59, v.zoom, 0.01)
            project(place).let { assertEquals(before.x, it.x, 0.02); assertEquals(before.y, it.y, 0.02) }
            // And it cannot get lost.
            repeat(100) { v.move(1.0, 1.0, 1.0, 0.0, 0.0) }
            val eye = v.camera(aspect).eye
            assertTrue(abs(eye.x) <= a.sizeX)
            v.move(0.0, 0.0, 1e-9, 0.0, 0.0)
            assertEquals(1.0, v.zoom, 0.0)
            project(place).let { assertEquals(before.x, it.x, 1e-4); assertEquals(before.y, it.y, 1e-4) }
        }
    }

    @Test fun fliesThroughWallsButNotAway() {
        val v = FreeView(arena("reactor"))
        v.begin(Camera(Vec.ZERO, 0.0, 0.0))
        assertEquals(14.0, v.camera(1.0, 0.0, 1.0, 0.0, 0.0, 0.0).eye.y, 1e-9)
        assertEquals("yaw 90 faces -x", -14.0, v.camera(1.0, 0.0, 1.0, 0.0, 90.0, 0.0).eye.x, 1e-9)
        assertEquals(14.0, v.camera(1.0, 0.0, 0.0, 1.0, 0.0, 0.0).eye.z, 1e-9)
        assertTrue(v.camera(1000.0, 1.0, 1.0, 1.0, 0.0, 200.0).eye.length() < 300)
    }

    /** The welcome and updates for someone who only watches, which leave out much of what a player gets. */
    @Test fun watchesAServerAndComesBackToTheSameRobot() {
        ServerSocket(0).use { server ->
            val hellos = java.util.concurrent.CopyOnWriteArrayList<Map<String, Any?>>()
            thread(isDaemon = true) {
                while (true) server.accept().use { s ->
                    val hello = Json.parseObject(s.getInputStream().bufferedReader().readLine())
                    val out = s.getOutputStream()
                    if (hello["type"] == "info") { out.write("{\"type\": \"info\", \"map\": \"reactor\"}\n".toByteArray()); return@use }
                    hellos.add(hello)
                    out.write("{\"type\": \"welcome\", \"pid\": null, \"team\": null, \"spectator\": true}\n".toByteArray())
                    // Robots have other numbers after a restart, but the same names.
                    val who = if (hellos.size == 1) all else all.reversed()
                    for (i in 0 until 30) { out.write((json(5.0 + i / 30.0, who = who, carrier = 12) + "\n").toByteArray()); Thread.sleep(33) }
                }
            }
            val client = GameClient("127.0.0.1", server.localPort, Visit("me", watch = true, usualRules = mapOf("player_height" to 1.7))) { arena(it.arena) }
            client.start()
            val controls = Controls(); val watch = WatchControls()
            var on: Spectator? = null; var session: Session? = null
            fun play(until: (Spectator) -> Boolean): Spectator {
                val end = seconds() + 15
                while (seconds() < end) {
                    Thread.sleep(5)
                    client.session?.let { if (it !== session && !it.closed) { session = it; on = Spectator(it, controls, watch) } }
                    val s = on ?: continue
                    s.update(seconds(), 0.005)
                    if (s.view != null && until(s)) return s
                }
                throw AssertionError("nothing to see: ${client.status}")
            }
            val first = play { true }
            assertEquals(true, hellos[0]["spectator"])
            assertEquals(1.7, first.rules.height, 0.0)
            assertEquals(Match.NOBODY, first.pid)
            assertEquals(12, first.followed)
            val hud = first.hud(seconds())
            assertFalse(hud.alive)
            assertEquals(WatchHud(Way.FOLLOW, true, "p12", BLUE, "Has the flag", true), hud.watching)
            watch.pick(1)
            play { it.followed == 13 }
            assertFalse(watch.auto)
            val again = play { it !== first && it.view != null && hellos.size == 2 }
            assertEquals("p13", again.hud(seconds()).watching!!.name)
            assertNull(again.inside)
            watch.nextWay()
            val seeing = play { it.hud(seconds()).watching!!.way == Way.EYES && it.inside != null }
            val eyes = seeing.players.first { it.state.pid == seeing.inside }
            assertEquals("p13", eyes.state.name)
            assertEquals(Camera(eyes.at + Vec(0.0, 0.0, 0.3 * 1.7), eyes.yaw, eyes.pitch), seeing.camera)
            controls.turn(40.0, 10.0)
            play { it.inside != null && it.camera!!.yaw == eyes.yaw }  // turning does not turn their head
            for (way in listOf(Way.ABOVE, Way.FREE, Way.FOLLOW)) { watch.nextWay(); play { it.hud(seconds()).watching!!.way == way && it.camera != null } }
            client.leave()
        }
    }
}
