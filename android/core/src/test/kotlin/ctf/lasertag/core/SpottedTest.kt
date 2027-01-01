package ctf.lasertag.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SpottedTest {
    @Test fun whoeverIsOutIsGoneAfterASecondAndAHalf() {
        val fading = Fading()
        assertEquals(1.0, fading.share(1, true, 10.0), 1e-9)
        for ((after, left) in listOf(0.0 to 1.0, 0.7 to 1.0, 1.1 to 0.5, 1.5 to 0.0, 9.0 to 0.0)) assertEquals(left, fading.share(1, false, 10.0 + after), 1e-9)
        assertEquals(1.0, fading.share(1, true, 30.0), 1e-9)
        assertEquals("and again the next time", 1.0, fading.share(1, false, 31.0), 1e-9)
        assertEquals("out before we came", 0.0, fading.share(2, false, 31.0), 1e-9)
        fading.keep(setOf(2))
        assertEquals("another robot with that number", 0.0, fading.share(1, false, 31.1), 1e-9)
    }

    private fun snapshot(seen: List<List<Double>>, heights: List<Double>?, phase: String = "live", smoke: List<Map<String, Any?>> = emptyList()) = Snapshot.parse(buildMap {
        put("time", 1.0)
        put("players", (1..10).map { mapOf("pid" to it.toDouble(), "team" to if (it > 4) 1.0 else 0.0, "alive" to (it != 9), "x" to (if (it == 6) 3.0 else 10.0), "y" to 0.5, "z" to 1.0) })
        put("rounds", mapOf("phase" to phase, "round" to 1.0))
        put("seen", seen); if (heights != null) put("seen_z", heights)
        put("smoke", smoke)
    })

    private fun marks(s: Snapshot, blocks: Blocks) = Spotted.of(s, s.players.map { ShownPlayer(it, it.at, 0.0, 0.0, Vec.ZERO) }, RED, Vec(0.5, 0.5, 1.5), blocks)

    private val open = Blocks(mapOf(Blocks.Cell(0, 0, -3) to 0), 1.0)
    private val wall = Blocks((0..4).flatMap { z -> (-4..4).map { y -> Blocks.Cell(5, y, z) to 0 } }.toMap(), 1.0)

    @Test fun onlyThoseWhomYouCannotSeeAreMarked() {
        val both = listOf(listOf(5.0, 9.0, 0.5, 0.0), listOf(6.0, 3.0, 0.5, 0.1))
        val behind = marks(snapshot(both, listOf(1.0, 1.0)), wall)
        assertEquals(listOf(5), behind.map { it.pid })
        assertEquals("where it is on the screen", 10.0, behind[0].at.x, 1e-9)
        assertTrue(marks(snapshot(both, listOf(1.0, 1.0)), open).isEmpty())
        val cloud = mapOf("id" to 1.0, "x" to 1.8, "y" to 0.5, "z" to 1.0, "r" to 1.0, "age" to 1.0, "of" to 8.0)
        assertEquals("smoke hides them too", listOf(5, 6), marks(snapshot(both, listOf(1.0, 1.0), smoke = listOf(cloud)), open).map { it.pid })
        val old = marks(snapshot(listOf(listOf(6.0, 2.0, 0.5, 1.5), listOf(5.0, 9.0, 0.5, 2.9)), listOf(1.0, 4.0)), open)
        assertEquals(listOf(2.0 to 0.5, 9.0 to Spotted.FAINTEST), old.map { it.at.x to it.strength })
        assertEquals(4.0, old[1].at.z, 1e-9)
    }

    @Test fun nobodyIsMarkedWhoIsOutOrForgottenOrOutsideARound() {
        val seen = listOf(listOf(9.0, 9.0, 0.5, 0.5), listOf(7.0, 9.0, 0.5, 3.0), listOf(2.0, 9.0, 0.5, 0.5))
        assertTrue(marks(snapshot(seen, listOf(1.0, 1.0, 1.0)), wall).isEmpty())
        val one = listOf(listOf(5.0, 9.0, 0.5, 0.5))
        assertEquals(1, marks(snapshot(one, listOf(1.0)), wall).size)
        assertTrue(marks(snapshot(one, listOf(1.0), phase = "ready"), wall).isEmpty())
        assertTrue("a server that does not say how high", marks(snapshot(one, null), wall).isEmpty())
        assertEquals("but the mini map has them", 1, snapshot(one, null).seen.size)
    }
}
