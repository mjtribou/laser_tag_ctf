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
            val chance = Shooting.chance(s.int("pid"), s.int("number"))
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
            assertEquals(row[4] as Double, Shooting.spreadDegrees(rules, row[0] as Double, row[1] as Double, row[2] as Boolean, row[3] as Double), 1e-12)
    }

    @Test fun everyoneWearsTheSameHat() {
        for ((name, hat) in load("hats").asMap()) assertEquals(name, hat, Hats.choose(name, null, null))
    }

    @Test fun blocksShowTheSameTiles() {
        val data = load("tiles").asMap()
        val paint = Look(game.resolve("configs/defaults.json").readText()).blocks
        for (row in data["tiles"].asList().map { r -> numbers(r).map { it.toInt() } })
            assertEquals("$row", row[5], paint.tile(row[0], row[1], row[2], row[3], row[4]))
        for (row in data["tints"].asList().map { numbers(it) })
            paint.tintAt(row[0]).forEachIndexed { i, c -> assertEquals(row[i + 1], c.toDouble(), 1e-5) }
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
}
