package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Test
import java.net.ServerSocket
import kotlin.concurrent.thread
import kotlin.math.PI
import kotlin.math.abs

class GrenadeTest {
    private val game = java.io.File(System.getProperty("game"))
    private val arena by lazy { Arena.parse(game.resolve("configs/maps/crossroads.json").readText(), "crossroads") }
    private fun view(before: Vec?, after: Vec?, share: Double): Timeline.Pair {
        fun update(at: Vec?) = Snapshot.parse(Json.parseObject("""{"time": 1.0, "players": [], "grenades": [${at?.let { """{"id": 7, "team": 1, "x": ${it.x}, "y": ${it.y}, "z": ${it.z}}""" } ?: ""}]}"""))
        return Timeline.Pair(update(before), update(after), share)
    }

    @Test fun beatsFasterUntilItGoesOff() {
        val light = (0..3000).map { Grenades.beat(it / 1000.0, 3.0) }
        assertEquals(1.0, light[0], 0.0); assertTrue(light.min() >= Grenades.FAINT && light.max() <= 1.0)
        val peaks = (1 until 3000).filter { light[it - 1] < light[it] && light[it] >= light[it + 1] }
        val gaps = peaks.zipWithNext { a, b -> b - a }
        assertTrue("$gaps", peaks.size > 10 && gaps.first() > 2.5 * gaps.last())
        // The same as in render/grenades.py.
        assertEquals(0.25 + 0.75 * Math.pow(0.5 + 0.5 * Math.cos(2 * PI * (1.5 * 0.7 + 7.5 * 0.49 / 6)), 2.0), Grenades.beat(0.7, 3.0), 1e-12)
        assertEquals(Grenades.beat(3.0, 3.0), Grenades.beat(9.0, 3.0), 0.0)
    }

    @Test fun rollsTheWayItGoesAndLeavesATrail() {
        val g = Grenades(); val start = Vec(0.0, 0.0, 9.0)
        for (i in 0..19) g.update(i / 60.0, 1 / 60.0, view(start, start + Vec(0.02 * i, 0.0, 0.0), 1.0), arena.blocks) { 3.0 }
        val one = g.all.single()
        assertEquals(0.38, one.at.x, 1e-9)
        // Rolling along x, the top moves forward: 0.38 m is 1.9 radians for a ball of 0.2 m.
        val top = Mat4.apply(one.turn, Vec(0.0, 0.0, 1.0))
        assertEquals(Math.sin(1.9), top.x, 1e-3); assertEquals(Math.cos(1.9), top.z, 1e-3); assertEquals(0.0, top.y, 1e-6)
        val mesh = GlowMesh()
        g.trails(mesh, 19 / 60.0, Vec(0.0, -9.0, 9.0)) { floatArrayOf(1f, 1f, 1f) }
        assertTrue(mesh.corners > 0)
        for (i in 20..60) g.update(i / 60.0, 1 / 60.0, view(one.at, one.at, 1.0), arena.blocks) { 3.0 }
        mesh.clear(); g.trails(mesh, 1.0, Vec(0.0, -9.0, 9.0)) { floatArrayOf(1f, 1f, 1f) }
        assertEquals("it lies still", 0, mesh.corners)
        g.update(1.1, 1 / 60.0, view(one.at, null, 1.0), arena.blocks) { 3.0 }
        assertTrue(g.all.isEmpty())
    }

    @Test fun goesThroughPortalsAtOnceAndLightsTheFloor() {
        val g = Grenades(); val a = Vec(0.0, 0.0, 9.0); val b = Vec(30.0, 0.0, 9.0)
        g.update(0.0, 0.01, view(a, a + Vec(1.0, 0.0, 0.0), 0.25), arena.blocks) { 3.0 }
        assertEquals(0.25, g.all.single().at.x, 1e-9)
        g.update(0.01, 0.01, view(a, b, 0.25), arena.blocks) { 3.0 }
        assertEquals(30.0, g.all.single().at.x, 0.0)
        val floor = 9.0 - Shooting.distanceToWall(arena.blocks, b, Vec(0.0, 0.0, -1.0), 30.0)!!
        g.update(0.02, 0.01, view(b, Vec(30.0, 0.0, floor + 0.2), 1.0), arena.blocks) { 3.0 }
        g.all.single().run { assertEquals(1.0, near, 1e-6); assertEquals(0.0, clear, 1e-6); assertEquals(0.2, drop!!, 1e-6) }
        g.update(2.99, 0.01, view(b, Vec(30.0, 0.0, floor + 5.5), 1.0), arena.blocks) { 3.0 }
        g.all.single().run { assertEquals(0.0, near, 0.0); assertEquals(1.0, clear, 0.0); assertTrue(ending > 0.9 && shine > 0.9) }
    }

    @Test fun manySmallTurnsKeepItsShape() {
        val g = Grenades(); var at = Vec(0.0, 0.0, 9.0)
        for (i in 0..5000) { at = Vec(3 * Math.sin(i / 50.0), 3 * Math.cos(i / 70.0), 9.0); g.update(i / 120.0, 1 / 120.0, view(at, at, 1.0), arena.blocks) { 3.0 } }
        val m = g.all.single().turn
        for (i in 0..2) for (j in 0..2) assertEquals(if (i == j) 1.0 else 0.0, (0..2).sumOf { (m[4 * i + it] * m[4 * j + it]).toDouble() }, 1e-3)
    }

    // ---------- What the commanders say to those who watch ----------
    @Test fun readsHintsAndCommanders() {
        val s = Snapshot.parse(Json.parseObject("""{"players": [], "commanders": {"0": "Viper", "1": null}, "hints": {"4": {"n": 3, "job": "go", "text": "Hold", "at": [1, 2, 3]}, "x": 5, "6": null}}"""))
        assertEquals(listOf("Viper", null), s.commanders); assertEquals(setOf(4), s.hints.keys); assertEquals("Hold", s.hints[4]!!.text)
        assertEquals(listOf(null, null), Snapshot.parse(Json.parseObject("""{"players": []}""")).commanders)
    }

    @Test fun asksForTheLightingToo() {
        for ((answer, want) in listOf(
            """{"map": "bearpit", "theme": "dawn"}""" to Playing("bearpit", "dawn"), """{"map": "bearpit"}""" to Playing("bearpit"),
            """{"map": "bearpit", "theme": "../x"}""" to Playing("bearpit"), """{"theme": "dawn"}""" to null,
        )) ServerSocket(0).use { server ->
            thread(isDaemon = true) { server.accept().use { it.getInputStream().bufferedReader().readLine(); it.getOutputStream().write((answer + "\n").toByteArray()) } }
            assertEquals(want, askForArena("127.0.0.1", server.localPort))
        }
    }

    @Test fun whoIsOutSeesTheHintsOfWhomTheyWatch() {
        ServerSocket(0).use { server ->
            thread(isDaemon = true) {
                while (true) server.accept().use { s ->
                    val hello = Json.parseObject(s.getInputStream().bufferedReader().readLine()); val out = s.getOutputStream()
                    if (hello["type"] == "info") { out.write("{\"map\": \"crossroads\"}\n".toByteArray()); return@use }
                    out.write("{\"type\": \"welcome\", \"pid\": 1, \"team\": 0, \"gameplay\": {\"player_height\": 1.8}}\n".toByteArray())
                    for (i in 0 until 200) {
                        fun robot(pid: Int, alive: Boolean) = """{"pid": $pid, "name": "p$pid", "team": 0, "x": $pid, "y": 0, "z": 1, "alive": $alive}"""
                        out.write(("""{"type": "state", "time": ${5 + i / 30.0}, "players": [${robot(1, false)}, ${robot(2, true)}, ${robot(3, true)}],
                            "rounds": {"round": 1, "phase": "live", "seconds": 50}, "you": null, "hint": null, "commanders": {"0": "Viper", "1": "Comet"},
                            "hints": {"2": {"n": 5, "job": "go", "text": "Hold A", "at": [20, 0, 0]}, "3": {"n": 6, "job": "take", "text": "Take B", "at": [9, 0, 0]}}}""".replace("\n", " ") + "\n").toByteArray())
                        Thread.sleep(33)
                    }
                }
            }
            val client = GameClient("127.0.0.1", server.localPort, Visit("me")) { arena }
            client.start()
            val controls = Controls(); var match: Game? = null; val seen = LinkedHashSet<String?>()
            val end = seconds() + 6
            while (seconds() < end && "Take B" !in seen) {
                Thread.sleep(8)
                val g = match ?: client.session?.let { Game(it, controls) }?.also { match = it } ?: continue
                g.update(seconds(), 0.008)
                if (g.view == null) continue
                val hud = g.hud(seconds())
                assertEquals(listOf("Viper", "Comet"), hud.commanders)
                seen.add(hud.orders?.text)
                if (hud.orders?.text == "Hold A") {
                    assertTrue(g.guide.marked); assertEquals("from the one watched", 18.0, g.guide.distance, 0.1)
                    controls.fire = true  // on to the next
                }
            }
            assertEquals(listOf(null, "Hold A", "Take B"), seen.toList())
            match!!.hints = false; match!!.update(seconds(), 0.008); assertNull(match!!.hud(seconds()).orders)
            client.leave()
        }
    }
}
