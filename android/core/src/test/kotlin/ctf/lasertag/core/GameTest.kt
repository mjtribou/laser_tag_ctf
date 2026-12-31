package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.net.ServerSocket
import kotlin.concurrent.thread

class GameTest {
    private val game = File(System.getProperty("game"))

    private fun flat(points: String = "") = Arena.parse(
        """{"bounds": [40, 40], "red_base": [-15, 0, 0], "blue_base": [15, 0, 0], $points
            "blocks": [{"pos": [0, 0, -0.5], "size": [40, 40, 1]}, {"op": "subtract", "box_type": 2, "children": [
              {"pos": [0, 5, 1], "size": [6, 2, 2]}, {"pos": [0, 5, 1], "size": [2, 2, 2]}]}]}""",
    )

    private fun player(pid: Int, team: Int, x: Double, alive: Boolean = true) =
        """{"pid": $pid, "name": "p$pid", "team": $team, "x": $x, "y": 0, "z": 0.9, "alive": $alive, "yaw": 350, "pitch": 0, "shots": 20, "new_field": [1]}"""

    private fun snapshot(time: Double, players: String, more: String = "") =
        Snapshot.parse(Json.parseObject("""{"type": "state", "time": $time, "players": [$players] $more}"""))

    @Test fun jsonFromPython() {
        val m = Json.parseObject("""{"a": [1, -2.5e-3, NaN, -Infinity, null, true], "b\u00e9\n": "\ud83e\udd16\"", "c": {}}""")
        assertEquals(listOf(1.0, -0.0025, Double.NaN, Double.NEGATIVE_INFINITY, null, true), m["a"])
        assertEquals("🤖\"", m["bé\n"])
        assertEquals(m["b\u00e9\n"], Json.parse(Json.write(m["bé\n"])))
        for (bad in listOf("{", "[1,]", "{\"a\" 1}", "1 2", "\"abc", "", "nul", "[".repeat(5000)))
            assertThrows(bad, Json.Bad::class.java) { Json.parse(bad) }
    }

    @Test fun arenasWithOneSeveralOrNoCapturePoints() {
        assertEquals(0, flat().capturePoints.size)
        assertEquals(1, flat().flagStands.size)
        assertEquals(listOf(Vec(0.0, 9.0, 0.0)), flat("\"capture_point\": [0, 9, 0],").capturePoints)
        val two = flat("\"flag_stands\": [[0, 3, 0], [0, -3, 0]], \"capture_points\": [[0, 9, 0], [0, -9, 0]],")
        assertEquals(2, two.flagStands.size)
        assertEquals(2, two.capturePoints.size)
        assertEquals(2, two.blocks.type(-3, 5, 0))
        assertFalse(two.blocks.solid(0, 5, 0))
    }

    @Test fun roundsInWords() {
        val s = snapshot(1.0, player(1, 0, 0.0), """, "flags": [{"team": 2, "carried_by": 1, "back_in": 0}, {"team": 3, "x": 4}], "winner": null,
            "rounds": {"enabled": true, "round": 3, "phase": "live", "seconds": 71.6, "capture": {"team": 1, "seconds": 2.51, "of": 5, "point": 1},
            "alive": {"0": 2, "1": 4}, "to_win": 5, "wins": {"0": 1, "1": 2}, "result": null}, "you": null""")
        assertEquals(listOf(2, 3), s.flags.map { it.key })
        assertEquals(listOf("BLUE IS CAPTURING AT B", "2.5") to 1, Words.banner(s, 2))
        assertEquals(listOf("BLUE IS CAPTURING", "2.5") to 1, Words.banner(s, 1))
        assertEquals("1:11", Words.clock(s).first)
        assertNull(s.you)
        val over = snapshot(1.0, "", """, "rounds": {"round": 3, "phase": "over", "seconds": 2, "wins": {"0": 2, "1": 2}, "result": {"team": null, "why": "time"}}""")
        assertEquals(listOf("DRAW", "Time ran out   2 : 2") to null, Words.banner(over, 2))
    }

    @Test fun blasters() {
        val rules = Rules(Json.parseObject("""{"rapid_fire_rate_hz": 5, "run_speed": 7, "blasters": {"pulse": {}, "scatter": {"rapid_fire_rate_hz": 1.4, "pellets": 8}, "cannon": {}}}"""))
        assertEquals(listOf(5.0, 1.4, 5.0), Blaster.entries.map { rules.of(it).fireRate })
        assertEquals(listOf(1, 8, 1), Blaster.entries.map { rules.of(it).pellets })
        assertTrue(rules.severalBlasters)
        assertFalse("an older server", Rules(emptyMap()).severalBlasters)
        val s = snapshot(1.0, """{"pid": 1, "blaster": "longshot", "hp": 1.5, "max_hp": 3}, {"pid": 2, "blaster": "cannon"}, {"pid": 3}""",
            """, "beams": [{"t": 1, "kind": "scatter", "pellet": 0}, {"t": 1, "kind": "scatter", "pellet": 1}, {"t": 0.9}]""")
        assertEquals(listOf(Blaster.LONGSHOT, Blaster.PULSE, Blaster.PULSE), s.players.map { it.blaster })
        assertEquals(listOf(1.5, 1.0, 1.0), s.players.map { it.health })
        assertEquals(listOf(Blaster.SCATTER to 0, Blaster.SCATTER to 1, Blaster.PULSE to 0), s.beams.map { it.blaster to it.pellet })
    }

    @Test fun gadgets() {
        val rules = Rules(Json.parseObject("""{"grenade_fuse": 3, "gadgets": {"blast": {}, "smoke": {"grenade_fuse": 2.2}, "sensor": {"grenade_fuse": 2}}}"""))
        assertEquals(listOf(3.0, 2.2, 2.0), Gadget.entries.map { rules.of(it).get("grenade_fuse", 0.0) })
        assertTrue(rules.severalGadgets); assertFalse("an older server", Rules(emptyMap()).severalGadgets)
        fun at(age: Double) = snapshot(1.0, """{"pid": 1, "gadget": "smoke"}, {"pid": 2, "gadget": "horn"}, {"pid": 3}""",
            """, "smoke": [{"id": 5, "x": 1, "y": 2, "z": 3, "r": 4.5, "age": $age, "of": 8}], "grenades": [{"id": 1, "kind": "sensor"}, {"id": 2}],
            "sensors": [{"id": 6, "team": 1, "x": 9, "y": 2, "z": 0.3, "reach": 9, "sees": true}, {"id": 7, "team": 0, "x": 1}]""")
        val s = at(2.0)
        assertEquals(listOf(Gadget.SMOKE, Gadget.BLAST, Gadget.BLAST), s.players.map { it.gadget })
        assertEquals(listOf(Gadget.SENSOR, Gadget.BLAST), s.grenades.map { it.gadget })
        assertEquals(listOf(true, false), s.sensors.map { it.sees })
        val none = snapshot(1.0, "")
        assertTrue(none.smoke.isEmpty() && none.sensors.isEmpty())
        // On the map, a team has its own sensors only, and smoke that is about to go is not there.
        assertEquals(listOf(null, 1), MiniMap.discs(s, 1).map { it.team })
        assertEquals(listOf(null, 1, 0), MiniMap.discs(s, null).map { it.team })
        assertEquals(listOf(0), MiniMap.discs(at(7.8), 0).map { it.team })
        // It moves on between two updates.
        assertEquals(2.25, Smoke.between(Timeline.Pair(s, at(3.0), 0.25)).single().age, 1e-9)
    }

    @Test fun smokeComesAndGoes() {
        // The same as in render/gadgets.py.
        assertEquals(listOf(0.0, 0.75, 1.0, 1.0, 0.75, 0.0), listOf(0.0, 0.25, 0.5, 7.5, 7.75, 8.0).map { Smoke.size(it, 8.0) })
        assertEquals(1.0, Smoke.rim(1.0), 0.0); assertEquals(0.0, Smoke.rim(0.9) + Smoke.rim(1.4) + Smoke.wisp(0.99, 1.0) + Smoke.spill(1.4), 0.0)
        assertTrue(Smoke.rim(1.05) > Smoke.rim(1.2) && Smoke.rim(1.2) > 0.0)
        assertEquals(2 / Math.sqrt(3.0), Smoke.widened(2.0), 1e-12)
        val cloud = Cloud(1, Vec(0.0, 0.0, 1.0), 4.5, 3.0, 8.0)
        fun veil(x: Double) = Smoke.around(Vec(x, 0.0, 1.0), listOf(cloud))
        assertEquals(listOf(1.0, 0.5, 0.0), listOf(2.0, 4.25, 5.0).map(::veil))
        assertEquals(0.0, Smoke.around(Vec.ZERO, emptyList()), 0.0)
    }

    @Test fun grenades() {
        val news = NewExplosions()
        fun heard(list: String) = news.of(snapshot(1.0, "", """, "explosions": $list""").explosions).size
        assertEquals(listOf(1, 0, 1, 0), listOf("""[{"id": 4, "x": 1}]""", """[{"id": 4, "x": 1}]""", """[{"id": 4}, {"id": 5}]""", "[]").map(::heard))
        assertEquals(listOf(1, 1), List(2) { heard("""[{"x": 1, "y": 2, "z": 3}]""") })  // older servers
        val me = snapshot(1.0, """{"pid": 1, "team": 0, "grenades": 0, "grenade_in": 3.4}""").player(1)!!
        assertEquals(0 to 3.4, me.grenades to me.grenadeIn)
        assertNull(snapshot(1.0, player(1, 0, 0.0)).player(1)!!.grenades)
    }

    @Test fun timelineStaysJustBehindEvenIfUpdatesAreLate() {
        val random = java.util.Random(4)
        val line = Timeline()
        var next = 0; var now = 0.0
        val arrivals = generateSequence(0) { it + 1 }.take(900).map { (it / 30.0 + 0.08 + 0.05 * random.nextDouble()) to 1000.0 + it / 30.0 }.toList().sortedBy { it.first }
        var stalls = 0; var frames = 0; var last = 0.0
        while (next < arrivals.size) {
            now += 1 / 90.0
            while (next < arrivals.size && arrivals[next].first <= now) { line.add(snapshot(arrivals[next].second, ""), now); next++ }
            line.advance(now, 1 / 90.0)
            if (now > 2.0) {
                frames++
                if (line.time - last < 0.5 / 90.0) stalls++
                assertTrue("goes backwards", line.time >= last)
                assertTrue("too far behind: ${1000 + now - line.time}", 1000 + now - line.time < 0.3)
            }
            last = line.time
        }
        assertTrue("$stalls of $frames frames stood still", stalls < frames / 50)
    }

    @Test fun watchesTeammatesInTurn() {
        val w = Watching()
        val s = snapshot(1.0, listOf(player(1, 0, 0.0, false), player(2, 0, 1.0), player(3, 1, 2.0), player(4, 0, 3.0)).joinToString())
        val me = s.player(1)!!
        w.update(10.0, me, s.players, false); assertNull(w.pid)
        w.update(11.5, me, s.players, false); assertEquals(2, w.pid)
        w.update(11.6, me, s.players, true); assertEquals(4, w.pid)
        w.update(11.7, me, s.players, true); assertEquals(4, w.pid)
        w.update(11.8, me, s.players, false); w.update(11.9, me, s.players, true); assertEquals(2, w.pid)
    }

    @Test fun edgesOfTheMeshAreClosed() {
        val look = Look(game.resolve("configs/defaults.json").readText())
        val arena = flat()
        val mesh = BlockMesh(arena.blocks, look.blocks())
        assertEquals(mesh.faceCount * 6, mesh.chunks.sumOf { it.indexCount })
        assertEquals(mesh.faceCount * 4 * BlockMesh.STRIDE, mesh.vertices.limit())
        // Around every corner of every triangle, the sides must face outwards: the volume is then that of the blocks.
        fun at(i: Int) = mesh.indices.get(i).let { n -> Vec(mesh.vertices.getShort(16 * n).toDouble(), mesh.vertices.getShort(16 * n + 2).toDouble(), mesh.vertices.getShort(16 * n + 4).toDouble()) }
        var volume = 0.0
        for (i in 0 until mesh.indices.limit() step 3) {
            val a = at(i); val b = at(i + 1); val c = at(i + 2)
            volume += (a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x)) / 6
        }
        assertEquals(arena.blocks.count.toDouble(), volume, 1e-6)
        assertTrue(Trim.build(arena, Theme.load(game.resolve("configs/themes.json").readText(), "night")).corners > 0)
    }

    @Test fun joinsAgainAfterTheConnectionIsLost() {
        ServerSocket(0).use { server ->
            var hellos = 0
            thread(isDaemon = true) {
                while (true) server.accept().use { s ->
                    val hello = Json.parseObject(s.getInputStream().bufferedReader().readLine())
                    val out = s.getOutputStream()
                    if (hello["type"] == "info") { out.write("{\"type\": \"info\", \"map\": \"flat\"}\n".toByteArray()); return@use }
                    hellos++
                    out.write("{\"type\": \"welcome\", \"pid\": $hellos, \"team\": 1, \"gameplay\": {\"player_height\": 1.8}}\n".toByteArray())
                    out.write("{\"type\": \"state\", \"time\": 5, \"players\": []}\n".toByteArray())
                    Thread.sleep(300)
                }
            }
            val text = game.resolve("configs/maps/reactor.json").readText()
            val client = GameClient("127.0.0.1", server.localPort, Visit("me")) { if (it.arena == "flat") Arena.parse(text) else null }
            client.start()
            val end = seconds() + 15
            while (seconds() < end && client.session?.pid != 2) Thread.sleep(20)
            assertEquals(2, client.session?.pid)
            client.leave()
            Thread.sleep(200)
            assertEquals(Status.Left, client.status)
        }
    }

    @Test fun movesAlongWithTheUsualServer() {
        val s = UsualServer("new.example:50007", "old.example,old:50007")
        assertEquals("new.example" to 50007, s.host to s.port)
        assertTrue("never been anywhere", s.isMeant(null, 50007))
        assertTrue(s.isMeant("new.example", 50007)); assertTrue(s.isMeant("Old.example", 50007) && s.isMeant("old", 50007))
        assertFalse("another game there", s.isMeant("old.example", 50100)); assertFalse(s.isMeant("10.0.0.5", 50007))
        assertFalse(UsualServer("new.example", "").isMeant("", 50007))
    }

    @Test fun givesItsJoinCodeAndSaysWhyItWasRefused() {
        ServerSocket(0).use { server ->
            var tries = 0
            thread(isDaemon = true) {
                while (true) server.accept().use { s ->
                    val hello = Json.parseObject(s.getInputStream().bufferedReader().readLine())
                    val out = s.getOutputStream()
                    if (hello["type"] == "info") { out.write("{\"type\": \"info\", \"map\": \"flat\"}\n".toByteArray()); return@use }
                    if (hello["code"] != "green-duck") { out.write("{\"type\": \"refused\", \"why\": \"code\"}\n".toByteArray()); return@use }
                    if (tries++ == 0) { out.write("{\"type\": \"refused\", \"why\": \"full\"}\n".toByteArray()); return@use }
                    out.write("{\"type\": \"welcome\", \"pid\": 1, \"team\": 1, \"gameplay\": {\"player_height\": 1.8}}\n".toByteArray())
                    Thread.sleep(2000)
                }
            }
            val text = game.resolve("configs/maps/reactor.json").readText()
            fun visit(code: String, until: (GameClient) -> Boolean): GameClient {
                val client = GameClient("127.0.0.1", server.localPort, Visit("me", code = code)) { Arena.parse(text) }
                client.start()
                val end = seconds() + 15
                while (seconds() < end && !until(client)) Thread.sleep(5)
                return client.also { it.leave() }
            }
            for ((code, why) in listOf("" to "This server asks for a join code. Go back and fill it in", "blue-duck" to "The server does not accept this join code")) {
                var lost: Status.Lost? = null
                visit(code) { lost = it.status as? Status.Lost; lost != null }
                assertEquals(why, lost?.why); assertTrue("trying again does not help", lost!!.final)
            }
            var full = false
            val client = visit("green-duck") { full = full || (it.status as? Status.Lost)?.let { s -> s.why == "The server is full" && !s.final } == true; it.session != null }
            assertTrue("it said that it was full", full); assertEquals("and there was room later", 1, client.session?.pid)
        }
    }

    @Test fun saysWhyItCannotPlay() {
        val free = ServerSocket(0).use { it.localPort }
        val client = GameClient("127.0.0.1", free, Visit("me")) { null }
        client.start()
        val end = seconds() + 10
        while (seconds() < end && client.status !is Status.Lost) Thread.sleep(20)
        assertEquals("Cannot reach the server", (client.status as Status.Lost).why)
        client.leave()
    }
}
