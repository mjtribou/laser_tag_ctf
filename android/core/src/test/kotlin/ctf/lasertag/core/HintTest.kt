package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.abs
import kotlin.math.hypot

class HintTest {
    private fun hint(json: String) = Hint.parse(Json.parseObject(json))
    private fun update(more: String) = Snapshot.parse(Json.parseObject("""{"type": "state", "time": 5.0, "players": [] $more}"""))

    // ---------- Reading ----------
    @Test fun readsEverythingInAHint() {
        val h = update(""", "you": null, "hint": {"n": 12, "job": "escort", "text": "Escort Ann", "at": [1.5, -2, 0], "pid": 7, "look": [4, 5, 1.6],
            "secs": 6.2, "grenade": true, "low": true, "plan": "Hold B", "new_field": {"a": [1]}}""").hint!!
        assertEquals(12, h.number); assertEquals(Hint.Icon.SHIELD, h.icon); assertEquals("Escort Ann", h.text)
        assertEquals(Vec(1.5, -2.0, 0.0), h.at); assertEquals(Vec(4.0, 5.0, 1.6), h.look)
        assertEquals(6.2, h.seconds!!, 0.0); assertTrue(h.grenade && h.low); assertEquals("Hold B", h.plan)
    }

    @Test fun everyJobHasItsPicture() {
        val icons = listOf("take", "escort", "hunt", "go", "carry").map { hint("""{"n": 1, "job": "$it", "text": "x", "at": [0, 0, 0]}""")!!.icon }
        assertEquals(listOf(Hint.Icon.FLAG, Hint.Icon.SHIELD, Hint.Icon.CROSSHAIR, Hint.Icon.EYE, Hint.Icon.POINT), icons)
    }

    @Test fun showsJobsItDoesNotKnow() {
        for (job in listOf("\"dance\"", "null", "3")) {
            val h = hint("""{"n": 1, "job": $job, "text": "Dance on A", "at": [1, 2, 3]}""")!!
            assertEquals(Hint.Icon.OTHER, h.icon); assertEquals("Dance on A", h.text); assertEquals(Vec(1.0, 2.0, 3.0), h.at)
        }
    }

    @Test fun hintsThatAreMissingOrBroken() {
        assertNull(update("").hint); assertNull(update(""", "hint": null""").hint); assertNull(update(""", "hint": "go"""").hint); assertNull(update(""", "hint": {}""").hint)
        assertNull(hint("""{"n": 4, "job": "go", "at": [1, 2]}"""))
        val h = hint("""{"n": 4, "job": "go", "text": "Go", "at": [1, NaN, 2], "secs": Infinity, "look": 7}""")!!
        assertNull(h.at); assertNull(h.look); assertNull(h.seconds); assertFalse(h.grenade || h.low); assertEquals("", h.plan)
        Guide().run { hear(h, 0.0, 0.0); update(0.01, Vec.ZERO, 0.9); assertFalse(marked); assertEquals("Go", line(0.0)!!.text) }
    }

    // ---------- Following ----------
    private fun go(n: Int, x: Double, look: Vec? = null, seconds: Double? = null) = Hint(n, Hint.Icon.EYE, "Go", Vec(x, 0.0, 0.0), look, seconds, false, false, "")
    private val me = Vec(-20.0, 0.0, 0.9)

    @Test fun glidesWhileItIsTheSameAndJumpsToANewOne() {
        val g = Guide()
        g.hear(go(1, 0.0), 0.0, 0.0); g.update(0.01, me, 0.9)
        assertTrue(g.marked); assertEquals("there at once", 0.0, g.x, 0.0); assertEquals(Guide.ABOVE_FLOOR, g.z, 1e-9); assertEquals(20.0, g.distance, 1e-9)
        g.hear(go(1, 2.0), 0.0, 0.0); g.update(1 / 120.0, me, 0.9)
        assertTrue("only a little on in one frame: ${g.x}", g.x in 0.05..0.5)
        var before = g.x
        repeat(60) { g.update(1 / 120.0, me, 0.9); assertTrue(g.x >= before); before = g.x }
        assertEquals("and there soon", 2.0, g.x, 0.01)
        // The same at any frame rate.
        val slow = Guide().apply { hear(go(1, 0.0), 0.0, 0.0); update(0.01, me, 0.9); hear(go(1, 2.0), 0.0, 0.0); update(0.1, me, 0.9) }
        val fast = Guide().apply { hear(go(1, 0.0), 0.0, 0.0); update(0.01, me, 0.9); hear(go(1, 2.0), 0.0, 0.0); repeat(12) { update(0.1 / 12, me, 0.9) } }
        assertEquals(slow.x, fast.x, 1e-9)
        g.hear(go(2, 9.0), 0.0, 3.0); g.update(1 / 120.0, me, 0.9)
        assertEquals(9.0, g.x, 0.0); assertEquals(3.0, g.since, 0.0)
        g.stop(); assertFalse(g.marked); assertNull(g.line(3.0))
    }

    @Test fun showsWhatToWatchOnceYouAreThere() {
        val g = Guide(); val look = Vec(0.0, 15.0, 1.6)
        fun at(x: Double) { g.hear(go(1, 0.0, look), 0.0, 0.0); g.update(0.01, Vec(x, 0.0, 0.9), 0.9) }
        at(-5.0); assertFalse(g.watching); assertEquals(1.0, g.clear, 0.0)
        at(-2.9); assertTrue(g.watching); assertEquals("without gliding there", 15.0, g.y, 0.0); assertEquals(1.6, g.z, 1e-9); assertEquals(1.0, g.clear, 0.0)
        at(-3.5); assertTrue("does not flicker", g.watching)
        at(-4.1); assertFalse(g.watching); assertEquals(0.0, g.y, 0.0)
        // Without anything to watch, it goes away.
        g.hear(go(2, 0.0), 0.0, 0.0)
        val clear = listOf(-6.0, -2.5, -2.0, -1.0).map { g.update(0.01, Vec(it, 0.0, 0.9), 0.9); g.clear }
        assertEquals(clear.sortedDescending(), clear); assertEquals(1.0, clear.first(), 0.0); assertEquals(0.0, clear.last(), 0.0)
    }

    @Test fun countsDownBetweenUpdates() {
        val g = Guide()
        g.hear(go(1, 0.0, seconds = 6.2), sent = 10.0, now = 10.1)
        assertEquals(7, g.line(10.1)!!.soon)
        val shown = (0..80).map { i -> g.line(10.1 + i * 0.1)!!.soon!! }
        assertEquals(shown.sortedDescending(), shown); assertEquals(0, shown.last()); assertEquals(setOf(7, 6, 5, 4, 3, 2, 1, 0), shown.toSet())
        // The server rounds, so its seconds do not quite fit the clock.
        val random = java.util.Random(2); var last = 99
        g.hear(go(2, 0.0, seconds = 8.0), 20.0, 20.0)
        for (i in 0..200) {
            val now = 20.0 + i / 30.0
            g.hear(go(2, 0.0, seconds = 28.0 - now + 0.1 * random.nextDouble()), now, now)
            val soon = g.line(now)!!.soon!!
            assertTrue("$soon after $last", soon <= last); last = soon
        }
        assertEquals(2, last)
        // But a changed plan counts.
        g.hear(go(2, 0.0, seconds = 9.0), 27.0, 27.0); assertEquals(9, g.line(27.0)!!.soon)
        g.hear(go(2, 0.0), 27.1, 27.1); assertNull(g.line(27.1)!!.soon)
    }

    @Test fun newWordsForTheSameHintAreNoNews() {
        val g = Guide(); g.hear(go(5, 0.0), 0.0, 1.0); g.update(0.01, me, 0.9)
        g.hear(Hint(5, Hint.Icon.SHIELD, "Escort Bo", Vec(1.0, 0.0, 0.0), null, null, false, false, ""), 2.0, 2.0); g.update(0.001, me, 0.9)
        assertEquals("Escort Bo", g.line(2.0)!!.text); assertEquals(5, g.line(2.0)!!.number)
        assertEquals("no pulse", 1.0, g.since, 0.0); assertTrue("and no jump", g.x < 0.5)
    }

    @Test fun makesNothingNewWhileNothingChanges() {
        val g = Guide(); g.hear(go(1, 0.0, seconds = 6.0), 0.0, 0.0)
        assertSame(g.line(0.2), g.line(0.4)); assertNotSame(g.line(0.4), g.line(1.4))
    }

    // ---------- Where it is on the screen ----------
    private val aspect = 2.0
    private val eye = Vec(3.0, -4.0, 1.7)
    private val edge = doubleArrayOf(-0.7, 0.3, 0.7, 0.3, 0.7, -0.1, 0.4, -0.8, -0.5, -0.8, -0.7, -0.1)
    private val pointer = Pointer()

    /** Looks for something this many degrees to the left of where you look, and this far away and up. */
    private fun find(yaw: Double, left: Double, far: Double = 10.0, up: Double = 0.0, pitch: Double = 0.0) {
        val camera = Mat4.times(Mat4.perspective(60.0, aspect, 0.03, 400.0), Mat4.view(eye, yaw, pitch))
        val at = eye + Vec.forward(Math.toRadians(yaw + left), 0.0) * far + Vec(0.0, 0.0, up)
        pointer.find(camera, eye, yaw, aspect, at.x, at.y, at.z, edge, 0.05, 0.1)
    }

    private fun onEdge() {
        // Between two corners, and so on the line between them.
        val off = (0 until 6).minOf { i ->
            val a = Vec(edge[2 * i], edge[2 * i + 1], 0.0); val j = (i + 1) % 6; val b = Vec(edge[2 * j], edge[2 * j + 1], 0.0); val p = Vec(pointer.x, pointer.y, 0.0)
            (p - a).length() + (p - b).length() - (b - a).length()
        }
        assertEquals("(${pointer.x}, ${pointer.y})", 0.0, off, 1e-6)
    }

    @Test fun pointsAtWhatIsInView() {
        for (yaw in listOf(0.0, 90.0, 215.0)) {
            find(yaw, 0.0); assertTrue(pointer.onScreen); assertEquals(0.0, pointer.x, 1e-5); assertEquals(0.0, pointer.y, 1e-5)
            find(yaw, 20.0); assertTrue(pointer.onScreen)
            assertEquals("as far to the left as it should be", -Math.tan(Math.toRadians(20.0)) / Math.tan(Math.toRadians(30.0)) / aspect, pointer.x, 1e-5)
            find(yaw, 0.0, up = 2.0); assertTrue(pointer.y > 0.3 && pointer.onScreen)
        }
    }

    @Test fun turnsToTheNearerSide() {
        for (yaw in listOf(0.0, 90.0, 215.0)) for (pitch in listOf(0.0, -25.0, 30.0)) for (left in listOf(60.0, 85.0, 95.0, 120.0, 170.0)) {
            find(yaw, left, pitch = pitch); assertFalse(pointer.onScreen); onEdge()
            assertTrue("$yaw $pitch $left: ${pointer.x}", pointer.x < -0.1); assertTrue("${pointer.angle}", pointer.angle in 15.0..165.0)
            find(yaw, -left, pitch = pitch); onEdge()
            assertTrue(pointer.x > 0.1); assertTrue(pointer.angle in -165.0..-15.0)
        }
        find(0.0, 170.0); assertEquals("level, so straight to the side", 90.0, pointer.angle, 1.0)
    }

    @Test fun showsWhetherItIsAboveOrBelow() {
        find(0.0, 0.0, far = 4.0, up = 9.0); assertFalse(pointer.onScreen); onEdge(); assertEquals(0.0, pointer.angle, 0.1); assertEquals(0.3, pointer.y, 1e-6)
        find(0.0, 0.0, far = 1.0, up = -3.0); assertEquals(180.0, abs(pointer.angle), 0.1); assertEquals(-0.8, pointer.y, 1e-6)
        find(0.0, 150.0, far = 8.0, up = 6.0); assertTrue(pointer.angle in 30.0..80.0)
    }

    @Test fun doesNotJumpAsYouTurnRound() {
        var x = 0.0; var y = 0.0; var before = false
        for (i in 0..1790) {
            find(0.0, -i / 10.0, up = -1.0)
            if (!pointer.onScreen) {
                if (before) assertTrue("at ${i / 10.0}", hypot(pointer.x - x, pointer.y - y) < 0.05)
                x = pointer.x; y = pointer.y; before = true
            }
        }
        assertTrue(before)
        // Straight behind it keeps to one side, whichever way you waver.
        val sides = (0..40).map { find(0.0, 180.0 + (if (it % 2 == 0) 2 else -2)); pointer.x > 0 }.toSet()
        assertEquals(setOf(true), sides)
        find(0.0, 180.0, far = 0.0); onEdge()
    }

    @Test fun staysOutOfTheCrosshair() {
        find(0.0, 0.0); val middle = pointer.clearOfCrosshair(aspect, 360.0)
        find(0.0, 5.0); val near = pointer.clearOfCrosshair(aspect, 360.0)
        find(0.0, 25.0); val far = pointer.clearOfCrosshair(aspect, 360.0)
        assertTrue("$middle $near $far", middle < 0.2 && near < 0.5 && far == 1.0)
        find(0.0, 120.0); assertEquals(1.0, pointer.clearOfCrosshair(aspect, 360.0), 0.0)
    }
}
