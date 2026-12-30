package ctf.lasertag.core

import org.junit.After
import org.junit.Assert.*
import org.junit.Test
import java.net.ServerSocket
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.concurrent.thread
import kotlin.math.abs
import kotlin.math.hypot

class TapTest {
    // ---------- Telling taps from slides ----------
    private val controls = Controls().apply { face(90.0, 10.0) }
    private val fingers = Fingers(controls, slop = 8.0, reach = 58.0).apply { turning = 0.5 }
    private var t = 100.0
    private fun taps() = controls.takeTaps()
    private fun yaw() = controls.aim(0.0).yaw
    private fun pitch() = controls.aim(0.0).pitch
    /** Slides evenly by this much, in this many steps of 8 ms. */
    private fun slide(id: Int, x: Double, y: Double, byX: Double, byY: Double, steps: Int) {
        for (i in 1..steps) { t += 0.008; fingers.move(id, x + byX * i / steps, y + byY * i / steps, t) }
    }

    @Test fun aTap() {
        for (left in listOf(false, true)) {
            fingers.down(1, 500.0, 200.0, t, left); t += 0.08
            assertEquals("not before the finger is up", 0, taps().size)
            fingers.up(1, 500.0, 200.0, t)
            val tap = taps().single()
            assertEquals(90.0, tap.yaw, 1e-9); assertEquals(10.0, tap.pitch, 1e-9); assertEquals(t - 0.08, tap.time, 1e-9)
        }
    }

    @Test fun aTapWithAShakyFinger() {
        for (left in listOf(false, true)) {
            fingers.down(1, 500.0, 200.0, t, left)
            for ((x, y) in listOf(3 to 2, -4 to 5, 6 to -3, 2 to -6)) { t += 0.03; fingers.move(1, 500.0 + x, 200.0 + y, t) }
            assertEquals(0.0, abs(controls.strafe) + abs(controls.forward), 0.0); assertNull(fingers.stick)
            fingers.up(1, 502.0, 194.0, t)
            assertEquals(90.0, taps().single().yaw, 1e-9)
            assertEquals("the view stays where it is", 90.0, yaw(), 1e-9); assertEquals(10.0, pitch(), 1e-9)
        }
    }

    @Test fun aSlowPress() {
        fingers.down(1, 500.0, 200.0, t, false)
        fingers.up(1, 500.0, 200.0, t + 0.3)
        assertEquals(0, taps().size)
        // Then it aims from the first bit of movement, however small.
        fingers.down(1, 500.0, 200.0, t, false); t += 0.3
        fingers.move(1, 501.0, 200.0, t); assertEquals(89.5, yaw(), 1e-9)
        fingers.up(1, 501.0, 200.0, t); assertEquals(0, taps().size)
    }

    @Test fun aQuickFlickOnlyAims() {
        fingers.down(1, 500.0, 200.0, t, false)
        slide(1, 500.0, 200.0, 60.0, 0.0, 6); fingers.up(1, 560.0, 200.0, t)
        assertEquals("all of it counts", 60.0, yaw(), 1e-9)
        // Out and back to where it began is no tap either.
        fingers.down(1, 500.0, 200.0, t, false)
        slide(1, 500.0, 200.0, 0.0, 30.0, 5); slide(1, 500.0, 230.0, 0.0, -30.0, 5); fingers.up(1, 500.0, 200.0, t)
        assertEquals(0, taps().size); assertEquals(10.0, pitch(), 1e-9)
    }

    @Test fun aSlideStartsWithoutAJump() {
        fingers.down(1, 500.0, 200.0, t, false)
        var before = yaw(); var most = 0.0; var began: Double? = null; val down = t
        for (i in 1..60) {
            t += 0.008; fingers.move(1, 500.0 + i, 200.0, t)  // 125 dp a second, which is slow
            val step = before - yaw(); most = maxOf(most, step); before = yaw()
            if (step > 0 && began == null) began = t - down
        }
        assertTrue("$most degrees in one step, when evenly would be 0.5", most <= 1.0 + 1e-9)
        assertTrue("after $began s", began!! < 0.08)
        assertEquals("and it catches up with the finger", 60.0, yaw(), 1e-9)
        fingers.up(1, 560.0, 200.0, t); assertEquals(0, taps().size)
    }

    @Test fun tapsDuringASlide() {
        fingers.down(1, 100.0, 300.0, t, true); slide(1, 100.0, 300.0, 0.0, -40.0, 10)
        fingers.down(2, 500.0, 200.0, t, false); slide(2, 500.0, 200.0, 20.0, 0.0, 10)
        assertEquals(80.0, yaw(), 1e-9); assertTrue(controls.forward > 0.9)
        for (left in listOf(false, true)) {
            val aimed = yaw()
            fingers.down(3, 300.0, 100.0, t, left)
            slide(2, 520.0, 200.0, 10.0, 0.0, 10); fingers.move(3, 302.0, 101.0, t)
            fingers.up(3, 302.0, 101.0, t)
            assertEquals("where you looked when it came down", aimed, taps().single().yaw, 1e-9)
            assertEquals("and the slide goes on", aimed - 5.0, yaw(), 1e-9); assertTrue(controls.forward > 0.9)
            fingers.move(2, 520.0, 200.0, t); fingers.move(2, 520.0, 200.0, t)
        }
    }

    @Test fun twoFingersAtOnce() {
        fingers.down(1, 500.0, 200.0, t, false); fingers.down(2, 200.0, 200.0, t + 0.01, true)
        fingers.up(2, 200.0, 200.0, t + 0.09); fingers.up(1, 500.0, 200.0, t + 0.1)
        assertEquals(2, taps().size)
    }

    @Test fun aThumbPutDownDuringATapOnTheLeftStillMoves() {
        fingers.down(1, 100.0, 300.0, t, true); fingers.down(2, 200.0, 300.0, t, true)
        slide(2, 200.0, 300.0, 0.0, -50.0, 10); fingers.up(1, 100.0, 300.0, t)
        assertEquals(1, taps().size); assertTrue(controls.forward > 0.9)
        fingers.up(2, 200.0, 250.0, t); assertEquals(0.0, controls.forward, 0.0); assertNull(fingers.stick)
    }

    @Test fun aTouchThatAndroidCancels() {
        fingers.down(1, 500.0, 200.0, t, false); fingers.cancel(1); fingers.up(1, 500.0, 200.0, t + 0.05)
        fingers.down(1, 500.0, 200.0, t, false); fingers.clear(); fingers.up(1, 500.0, 200.0, t + 0.05)
        fingers.down(3, 100.0, 200.0, t, true); slide(3, 100.0, 200.0, 50.0, 0.0, 10); fingers.clear()
        assertEquals(0, taps().size); assertEquals(0.0, controls.strafe, 0.0)
    }

    @Test fun withoutTapsItAllWorksAsBefore() {
        fingers.taps = false
        fingers.down(1, 500.0, 200.0, t, false); fingers.move(1, 502.0, 200.0, t); assertEquals(89.0, yaw(), 1e-9)
        fingers.down(2, 100.0, 200.0, t, true); assertNotNull(fingers.stick)
        fingers.up(1, 502.0, 200.0, t); fingers.up(2, 100.0, 200.0, t); assertEquals(0, taps().size)
    }

    // ---------- What the game does with them ----------
    private val server = ServerSocket(0)
    private val heard = CopyOnWriteArrayList<Map<String, Any?>>()
    @Volatile private var ammo = 20
    @Volatile private var alive = true
    @Volatile private var answered = -1
    @Volatile private var more = ""
    @Volatile private var blasters = ""
    @Volatile private var has = "pulse"
    private fun shots() = heard.map { it["data"].asMap() }.filter { it["fire"] == true }

    private fun serve() = thread(isDaemon = true) {
        try { while (true) server.accept().use { s ->
            val lines = s.getInputStream().bufferedReader(); val out = s.getOutputStream()
            if (Json.parseObject(lines.readLine())["type"] == "info") { out.write("{\"type\": \"info\", \"map\": \"flat\"}\n".toByteArray()); return@use }
            out.write("{\"type\": \"welcome\", \"pid\": 1, \"team\": 0, \"gameplay\": {\"player_height\": 1.8, \"rapid_fire_rate_hz\": 10$blasters}}\n".toByteArray())
            thread(isDaemon = true) { try { while (true) heard.add(Json.parseObject(lines.readLine() ?: break)) } catch (_: Exception) {} }
            fun player(pid: Int, team: Int, x: Int, y: Int, up: Boolean) = """{"pid": $pid, "name": "p$pid", "team": $team, "x": $x, "y": $y, "z": 0.9, "alive": $up, "blaster": "${if (pid == 1) has else "pulse"}", "shots": $ammo, "reload": ${if (ammo == 0) 0.3 else 0.0}}"""
            var time = 1000.0
            while (true) {
                time += 1 / 30.0
                // Moves are never answered, which the app puts up with for two seconds.
                val you = if (alive) """{"done": -1, "at": [10, 0, 0.9, 0, 0, 0], "on_ground": true, "warped": false, "shot": $answered, "ammo": $ammo}""" else "null"
                out.write("""{"type": "state", "time": $time, "players": [${player(1, 0, 10, 0, alive)}, ${player(2, 0, -5, 0, true)}, ${player(3, 1, 10, 9, true)}, ${player(4, 0, -9, 0, true)}], "you": $you $more}""".plus("\n").toByteArray())
                Thread.sleep(33)
            }
        } } catch (_: Exception) {}
    }

    private val hands = Controls()
    private lateinit var client: GameClient
    private lateinit var game: Game
    private var last = 0.0
    private fun frame() { Thread.sleep(8); val now = seconds(); game.update(now, now - last); last = now }
    private fun run(seconds: Double, each: () -> Unit = {}) { val end = seconds() + seconds; while (seconds() < end) { frame(); each() } }

    private fun join() {
        serve()
        val flat = """{"bounds": [40, 40], "red_base": [0, -15, 0], "blue_base": [0, 15, 0], "blocks": [{"pos": [0, 0, -0.5], "size": [40, 40, 1]}]}"""
        client = GameClient("127.0.0.1", server.localPort, Visit("me")) { Arena.parse(flat, it.arena) }
        client.start()
        val end = seconds() + 15
        while (client.session == null && seconds() < end) Thread.sleep(5)
        game = Game(client.session!!, hands); last = seconds()
        run(0.3)
    }

    @After fun close() { if (::client.isInitialized) client.leave(); server.close() }

    @Test fun oneTapIsOneShotWhereYouAimed() {
        join()
        assertEquals("looks at the other base", 0.0, abs(Math.toDegrees(kotlin.math.sin(Math.toRadians(game.yaw)))), 1e-6)
        val began = game.timeline.time
        val aim = hands.aim(seconds())
        run(0.1) { hands.turn(5.0, 1.0) }
        assertEquals(0, shots().size)
        hands.tap(aim); run(0.4)
        val shot = shots().single()
        assertEquals("not where you look by now", 0.0, abs((shot["yaw"] as Double + 180).mod(360.0) - 180), 1e-6)
        assertEquals("nor when", began, shot["fire_t"] as Double, 0.03)
        assertTrue(game.yaw > 30)
        val after = heard.last()["data"].asMap()
        assertEquals("others see you look on", game.yaw, after["yaw"] as Double, 0.01)
    }

    @Test fun tapsFasterThanTheWeaponWait() {
        join()
        fun aims(vararg yaws: Int) = yaws.forEach { hands.tap(Aim(it.toDouble(), 0.0, seconds())) }
        fun shotYaws() = shots().map { Math.round(it["yaw"] as Double).toInt() }
        aims(10, 20); run(0.4)
        assertEquals("both, though they came in one frame", listOf(10, 20), shotYaws())
        aims(30, 40, 50); run(0.6)
        assertEquals("but no more than one waits", listOf(10, 20, 30, 50), shotYaws())
        val numbers = shots().map { it["shot"] as Double }
        assertEquals(numbers.sorted().distinct(), numbers)
    }

    @Test fun aScatterFiresManyAtOnceAndMoreSlowly() {
        blasters = """, "base_spread_deg": 1, "blasters": {"pulse": {}, "scatter": {"pellets": 5, "rapid_fire_rate_hz": 2, "shots_per_mag": 4}}""".replace("\n", "")
        has = "scatter"; ammo = 4; hands.blaster = Blaster.SCATTER
        join()
        assertEquals(Blaster.SCATTER, game.blaster)
        val drawn = ArrayList<Shot>(); val noises = ArrayList<Noise>()
        hands.pressFire()
        run(0.8) { drawn.addAll(game.shots); noises.addAll(game.noises) }
        assertEquals("held down, two in this time", 2, shots().size)
        assertEquals(List(2) { listOf(0, 1, 2, 3, 4) }.flatten(), drawn.map { it.pellet })
        assertEquals(10, drawn.map { it.to }.distinct().size)
        assertEquals(2, noises.count { it.kind == "shot_scatter" })
        assertEquals("scatter", heard.last()["data"].asMap()["blaster"])
        val hud = game.hud(seconds())
        assertEquals(listOf(Blaster.SCATTER, Blaster.SCATTER, 4, false), listOf(hud.blaster, hud.wanted, hud.magazine, hud.choosing))
    }

    @Test fun seesThroughTheEyesOfATeammateWhenOut() {
        more = """, "rounds": {"enabled": true, "round": 1, "phase": "live", "seconds": 9, "alive": {"0": 2, "1": 1}, "to_win": 5, "wins": {"0": 0, "1": 0}, "result": null}"""
        hands.eyes = true
        join()
        assertEquals("your own", 1, game.inside)
        assertNull(game.hud(seconds()).throughEyes)
        alive = false
        run(1.8)
        assertEquals(2, game.inside)
        assertEquals(Camera(Vec(-5.0, 0.0, 0.9 + 0.3 * 1.8), 0.0, 0.0), game.camera)
        assertEquals(true, game.hud(seconds()).throughEyes)
        hands.eyes = false
        run(0.1)
        assertNull(game.inside)
        assertTrue("from behind", (game.camera!!.eye - Vec(-5.0, 0.0, 0.9)).length() > 1.5)
        assertEquals(false, game.hud(seconds()).throughEyes)
    }

    @Test fun nothingToChooseWhileYouPlay() {
        blasters = """, "blasters": {"pulse": {}, "scatter": {}}"""
        fun phase(name: String, up: Boolean): List<Boolean> {
            more = """, "rounds": {"enabled": true, "round": 1, "phase": "$name", "seconds": 9, "alive": {"0": 2, "1": 1}, "to_win": 5, "wins": {"0": 0, "1": 0}, "result": null}"""
            alive = up
            run(0.5)
            return game.hud(seconds()).let { listOf(it.choosing, it.mayChoose) }
        }
        join()
        assertEquals(listOf(true, true), phase("ready", true))
        assertEquals("playing", listOf(false, false), phase("live", true))
        assertEquals("out", listOf(false, true), phase("live", false))
        assertEquals(listOf(true, true), phase("over", false))
    }

    @Test fun nothingComesLaterOfATapWithoutAmmunition() {
        join()
        ammo = 0; run(0.3)
        hands.tap(hands.aim(seconds())); run(0.3)
        ammo = 20; run(0.5)
        assertEquals(0, shots().size)
        // Nor of the one that waits when the last shot is gone, or of one from before the menu.
        ammo = 1; run(0.2); repeat(2) { hands.tap(hands.aim(seconds())) }; run(0.4)
        assertEquals(1, shots().size)
        hands.tap(hands.aim(seconds())); hands.release(); hands.tap(Aim(0.0, 0.0, seconds() - 3.0)); run(0.2)
        assertEquals(1, shots().size)
    }

    @Test fun hitsWhatYouTappedWhileRunning() {
        join()
        hands.strafe = 1.0; run(0.3)
        val from = game.me!!; val there = Vec(10.0, 9.0, 0.9)
        hands.turn(Math.toDegrees(-kotlin.math.atan2(there.x - from.x, there.y - from.y)) - game.yaw, 0.0)
        val aim = hands.aim(seconds() + 0.004)
        frame(); run(0.15)
        hands.tap(aim)
        var shot: Shot? = null; var at: Vec? = null
        run(0.1) { game.shots.firstOrNull { it.owner == 1 }?.let { shot = it; at = game.me } }
        assertTrue("ran on ${(at!! - from).length()} m", (at!! - from).length() > 0.5)
        val sent = Math.toRadians(shots().single()["yaw"] as Double)
        val off = hypot(at!!.x - Math.sin(sent) * (there.y - at!!.y) / Math.cos(sent) - there.x, 0.0)
        assertTrue("passes $off m from the middle", off < 0.25)
        assertNotNull(shot)
    }

    @Test fun goesOnToTheNextTeammateWhenOut() {
        join()
        more = """, "rounds": {"enabled": true, "round": 2, "phase": "live", "seconds": 60, "alive": {"0": 2, "1": 1}, "to_win": 5, "wins": {"0": 0, "1": 0}, "result": null}"""
        alive = false; run(1.8)
        assertEquals(2, game.followed)
        hands.tap(hands.aim(seconds())); frame(); assertEquals(4, game.followed)
        hands.tap(hands.aim(seconds())); frame(); assertEquals("also in the very next frame", 2, game.followed)
        run(0.3); assertEquals("once each", 2, game.followed)
        assertEquals(0, shots().size)
    }
}
