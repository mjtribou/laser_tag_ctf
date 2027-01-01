package ctf.lasertag.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.security.MessageDigest

/** Compares this app with the game's own Python code. See tools/what_python_does.py. */
class SameAsPythonTest {
    private val expected = File(System.getProperty("expected"))
    private val game = File(System.getProperty("game"))
    private val arenas = HashMap<String, Arena>()

    private fun arena(name: String) = arenas.getOrPut(name) { Arena.parse(game.resolve("configs/maps/$name.json").readText(), name) }
    private fun load(name: String): Any? {
        val file = expected.resolve("$name.json")
        assumeTrue("not recorded: $name", file.exists())
        return Json.parse(file.readText())
    }
    private fun numbers(value: Any?) = value.asList().map { it as Double }

    @Test fun arenasHaveTheSameBlocks() {
        for ((name, want) in load("arenas").asMap()) {
            val lines = ArrayList<IntArray>()
            arena(name).blocks.forEach { x, y, z, type -> lines.add(intArrayOf(x, y, z, type)) }
            lines.sortWith(compareBy({ it[0] }, { it[1] }, { it[2] }))
            val hash = MessageDigest.getInstance("SHA-256").digest(lines.joinToString("\n") { it.joinToString(",") }.toByteArray())
            assertEquals(name, want.asMap().int("count"), lines.size)
            assertEquals(name, want.asMap().text("hash"), hash.joinToString("") { "%02x".format(it) })
        }
    }

    @Test fun miniMapsShowTheSameGround() {
        for ((name, want) in load("arenas").asMap()) {
            val plan = FloorPlan.of(arena(name))
            assertEquals(name, numbers(want.asMap()["plan"]).map { it.toInt() }, listOf(plan.lowX, plan.lowY, plan.width, plan.height))
            val text = (0 until plan.height).joinToString("\n") { y -> (0 until plan.width).joinToString(",") { x -> "${plan.floor(x, y)}" } }
            assertEquals(name, want.asMap().text("floors"), MessageDigest.getInstance("SHA-256").digest(text.toByteArray()).joinToString("") { "%02x".format(it) })
        }
    }

    @Test fun playersMoveTheSame() {
        val data = load("runs").asMap()
        val every = data.int("every")
        var moves = 0; var worst = 0.0; var warps = 0; var flights = 0
        for (run in data["runs"].asList().map { it.asMap() }) {
            val arena = arena(run.text("arena"))
            val settings = data["gameplay"].asMap() + mapOf("player_radius" to run["radius"]) +
                (run["step_height"]?.let { mapOf("step_height" to it) } ?: emptyMap())
            val mover = PlayerMover(arena.blocks, Rules(settings))
            val features = ArenaFeatures(arena, mover.height)
            val start = numbers(run["start"])
            val at = MoverState(start[0], start[1], start[2])
            val places = run["places"].asList()
            for ((i, m) in run["moves"].asList().map { numbers(it) }.withIndex()) {
                carryOut(Move(i, m[0], m[1], m[2], m[3].toInt()), mover, features, at)
                moves++
                if ((i + 1) % every != 0 || (i + 1) / every > places.size) continue
                val want = places[(i + 1) / every - 1].asList()
                val have = listOf(at.x, at.y, at.z, at.vx, at.vy, at.vz)
                for (k in 0..5) {
                    val off = Math.abs(have[k] - want[k] as Double)
                    worst = maxOf(worst, off)
                    assertTrue("${run.text("arena")} move $i: $have is not $want", off < 1e-6)
                }
                assertEquals(want[6], at.onGround)
                assertEquals(want[7], at.warped)
                if (at.warped) warps++
                if (!at.onGround) flights++
            }
        }
        println("compared $moves moves in ${arenas.size} arenas; furthest apart $worst m; $warps in portals, $flights in the air")
        assertTrue(moves > 100_000 && warps > 0 && flights > 1000)
    }

    @Test fun shotsGoTheSameWay() {
        var hits = 0
        for (s in load("shots").asList().map { it.asMap() }) {
            val chance = Shooting.chance(s.int("pid"), s.int("number"), s.int("pellet"))
            assertEquals(numbers(s["chance"]), listOf(chance.first, chance.second))
            val direction = Shooting.direction(s.num("yaw"), s.num("pitch"), s.num("spread"), chance)
            val want = s["direction"].asPoint()!!
            assertTrue((direction - want).length() < 1e-9)
            val places = s["places"].asMap().map { (k, v) -> k.toInt() to v.asPoint()!! }.toMap()
            val trace = Shooting.trace(arena(s.text("arena")).blocks, s["eye"].asPoint()!!, want, 200.0, places, 0.4, 1.8)
            assertEquals(s.intOrNull("who"), trace.who)
            assertEquals(s.bool("hit"), trace.hit)
            assertTrue((trace.end - s["end"].asPoint()!!).length() < 1e-6)
            if (trace.who != null) hits++
        }
        assertTrue(hits > 50)
    }

    @Test fun spreadIsTheSame() {
        val rules = Rules(load("runs").asMap()["gameplay"].asMap())
        for (row in load("spread").asList().map { it.asList() })
            assertEquals(row[4] as Double, Shooting.spreadDegrees(rules.of(Blaster.of(row[0] as String)), row[1] as Double, row[2] as Boolean, row[3] as Double), 1e-12)
    }

    @Test fun robotsHaveTheSameColours() {
        val python = load("colours").asMap()
        assertEquals(python.keys.toList(), Outfit.PALETTES.keys.toList())
        for ((name, p) in Outfit.PALETTES) {
            val (bands, six) = python[name].asList()
            assertEquals(name, bands, p.bands)
            assertEquals(name, six.asList().map { c -> c.asList().map { (it as Number).toFloat() } }, p.six.map { it.toList() })
        }
    }

    @Test fun takesOnlyWhatItKnowsOfALook() {
        val look = Outfit.of(mapOf("type" to "crown", "skin" to 7, "stripes" to "rainbow", "wheels" to "red", "blaster_skin" to "camo"))
        assertEquals(Outfit("crown", null, "rainbow", null, null, "camo"), look)
        assertEquals(mapOf("type" to "crown", "stripes" to "rainbow", "blaster_skin" to "camo"), look.said)
        assertEquals(listOf(0 to "rainbow"), look.robotAreas)
        assertEquals(listOf(1 to "white"), look.blasterAreas)
        assertEquals(listOf(Outfit.SOLID to "bee"), Outfit(blaster = "bee").blasterAreas)
        assertEquals(null, Outfit().said)
    }

    @Test fun everyoneWearsTheSameHat() {
        for ((name, hat) in load("hats").asMap()) assertEquals(name, hat, Hats.choose(name, null, null))
    }

    @Test fun blocksShowTheSameTiles() {
        val all = Look(game.resolve("configs/defaults.json").readText())
        for ((look, rows) in load("tiles").asMap()) {
            val data = rows.asMap(); val paint = all.blocks(look)
            for (row in data["tiles"].asList().map { r -> numbers(r).map { it.toInt() } })
                assertEquals("$look $row", row[5], paint.tile(row[0], row[1], row[2], row[3], row[4]))
            for (row in data["tints"].asList().map { numbers(it) })
                paint.tintAt(row[0]).forEachIndexed { i, c -> assertEquals(row[i + 1], c.toDouble(), 1e-5) }
        }
    }

    @Test fun aTownLooksLikeOneAndSaysWhoAttacks() {
        val town = arena("saltmarket"); val look = Look(game.resolve("configs/defaults.json").readText())
        assertTrue(town.assault && !arena("homestretch").assault && !arena("reactor").assault)
        assertEquals(listOf("town", "blocks", "blocks"), listOf(look.sheet(town.look), look.sheet(), look.sheet("no such")))
        assertEquals(listOf("blocks", "town"), look.sheets)
        for (sheet in look.sheets) for (kind in listOf("base", "normal", "rough", "glow")) assertTrue(game.resolve("models/textures/${sheet}_$kind.jpg").exists())
        assertTrue("attack" in Words.task(town, RED)!! && "defend" in Words.task(town, BLUE)!!)
        assertEquals(null, Words.task(arena("homestretch"), RED))
    }

    @Test fun flagsWaveTheSame() {
        var turned = 0.0; var banner = Banner()
        for (row in load("banner").asList().map { numbers(it) }) {
            if (row[0] != turned) { turned = row[0]; banner = Banner(turned) }
            banner.update(row[1], row[2], row[3])
            for ((want, have) in row.drop(4).zip(listOf(banner.heading) + banner.bends())) assertEquals(want, have, 1e-6)
        }
    }

    @Test fun aFlagHasAllItsCloth() {
        val flag = Model(game.resolve("models/flag.glb").readBytes())
        val strips = List(Banner.STRIPS) { flag.find("Cloth$it") }
        assertTrue(strips.all { it >= 0 } && strips.zipWithNext().all { (a, b) -> flag.nodes[b].parent == a })
    }

    @Test fun theRobotBendsTheSame() {
        val model = Model(game.resolve("models/robot_textured.glb").readBytes())
        for (pose in load("robot").asMap()["poses"].asList().map { it.asMap() }) {
            val turns = if (pose["base"] == null) emptyMap() else mapOf(
                model.find("Base") to Mat4.turn(pose.num("base"), 0.0, 0.0),
                model.find("Head") to Mat4.turn(0.0, 0.0, pose.num("tilt")),
                model.find("Shoulder.R") to Mat4.turn(0.0, 0.0, pose.num("tilt")),
            )
            val places = model.pose(Mat4.identity(), turns)
            for ((name, want) in pose["parts"].asMap())
                numbers(want).forEachIndexed { i, w -> assertEquals("$name $i", w, places[model.find(name)][i].toDouble(), 1e-3) }
        }
    }

    // ---------- Noises ----------
    private fun point(value: Any?) = numbers(value).let { Vec(it[0], it[1], it[2]) }

    private fun assertSame(what: String, want: List<Any?>, have: List<Noise>) {
        assertEquals("$what: ${have.map { it.kind }}", want.map { it.asList()[0] }, have.map { it.kind })
        for ((w, h) in want.map { it.asList() }.zip(have)) {
            assertEquals("$what ${h.kind}", w[1] == null, h.at == null)
            if (h.at != null) assertTrue("$what ${h.kind} at ${h.at}, not ${w[1]}", (h.at - point(w[1])).length() < 1e-6)
            assertEquals("$what ${h.kind}", w[2] as Double, h.much, 1e-9)
            assertEquals("$what ${h.kind}", (w[3] as Double?)?.toInt(), h.pid)
        }
    }

    @Test fun theSameIsLeftOfANoise() {
        val data = load("noise").asMap()
        val noises = Noises(game.resolve("configs/noises.json").readText())
        val blocks = arena("crossroads").blocks
        var behind = 0; var audible = 0
        for (c in data["left"].asList().map { it.asMap() }) {
            val a = point(c["from"]); val b = point(c["to"])
            val wall = Noises.wallBetween(blocks, a, b)
            assertEquals(c.num("wall"), wall, 1e-9)
            val heard = noises.heard(c.text("kind"), (b - a).length(), wall, c.num("much"))
            val want = numbers(c["heard"])
            assertEquals(c.text("kind"), want[0], heard.strength, 1e-9); assertEquals(c.text("kind"), want[1], heard.dull, 1e-9)
            if (wall > 0) behind++
            if (heard.strength > 0) audible++
        }
        println("$behind of 400 behind a wall, $audible heard")
        assertTrue(behind in 50..350)
        for (r in data["rolling"].asList().map { it.asList() }) assertEquals(r[2] as Double, Noises.rolling(r[0] as Double, 7.0, r[1] as Boolean), 1e-9)
        for (r in data["landing"].asList().map { numbers(it) }) assertEquals(r[1], Noises.landing(r[0]), 1e-9)
    }

    @Test fun theSameIsHeardInAMatch() {
        val data = load("noise").asMap()["match"].asMap()
        val finder = NoiseFinder(arena("crossroads").blocks, data["points"].asList().map(::point), 7.0, me = 0, team = 0)
        val kinds = java.util.TreeMap<String, Int>()
        for ((i, pair) in data["updates"].asList().zip(data["heard"].asList()).withIndex()) {
            val update = Snapshot.parse(pair.first.asMap())
            for (e in pair.first.asMap()["effects"].asList().map { it.asMap() }) if (e.bool("own")) finder.already(e.text("kind"), Vec(e.num("x"), 2.0, 1.0))
            val have = finder.hear(update)
            assertSame("update $i", pair.second.asMap()["noises"].asList(), have)
            for ((pid, much) in pair.second.asMap()["motors"].asMap()) assertEquals("update $i, motor $pid", much as Double, finder.motors[pid.toInt()]!!.much, 1e-9)
            for (n in have) kinds.merge(n.kind, 1, Int::plus)
        }
        println("heard $kinds")
        val every = Noises(game.resolve("configs/noises.json").readText()).kinds.keys
        assertEquals("some kinds never came up", every - "motor", kinds.keys as Set<String>)
    }

    @Test fun youHearTheSameOfYourself() {
        val data = load("noise").asMap()["own"].asMap()
        val own = OwnNoises(7.0, 5.0)
        for ((i, pair) in data["steps"].asList().zip(data["heard"].asList()).withIndex()) {
            val s = pair.first.asList(); val v = s.take(6).map { it as Double }
            val have = own.move(Vec(v[0], v[1], v[2]), Vec(v[3], v[4], v[5]), s[6] as Boolean)
            assertSame("step $i", pair.second.asMap()["noises"].asList(), have)
            assertEquals(pair.second.asMap().num("motor"), own.motor, 1e-9)
        }
    }
}
