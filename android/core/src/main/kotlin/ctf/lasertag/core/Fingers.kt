package ctf.lasertag.core

import kotlin.math.hypot
import kotlin.math.min

/**
 * Fingers on the glass that are not on a button. One that slides on the left moves you, and the
 * others turn you. A short touch that hardly moves is a tap, which fires at what was in the
 * crosshair when the finger came down, whatever the other fingers do meanwhile.
 *
 * Places are in dp and times in seconds, by the clock of [seconds]. A finger that moves no more
 * than [slop] may still be tapping. [reach] is how far the stick goes.
 */
class Fingers(private val controls: Controls, private val slop: Double, private val reach: Double) {
    /** Whether a tap fires. If not, a finger moves or turns you from the start. */
    var taps = true
    /** Degrees for each dp. */
    var turning = 0.28
    var invertPitch = false

    private class Finger(val left: Boolean, val startX: Double, val startY: Double, val aim: Aim, var mayTap: Boolean) {
        var x = startX
        var y = startY
        // Movement held back while this may be a tap, to be made up for afterwards.
        var owedX = 0.0
        var owedY = 0.0
    }

    /** Where the stick is, and where the finger on it. */
    class Stick(val x: Double, val y: Double, val fingerX: Double, val fingerY: Double)

    private val fingers = LinkedHashMap<Int, Finger>()
    private var mover: Finger? = null
    val stick: Stick? get() = mover?.let { Stick(it.startX, it.startY, it.x, it.y) }

    fun down(id: Int, x: Double, y: Double, time: Double, left: Boolean) {
        up(id)
        val f = Finger(left, x, y, controls.aim(time), taps)
        fingers[id] = f
        if (!f.mayTap) slide(f, 0.0, 0.0)
    }

    fun move(id: Int, x: Double, y: Double, time: Double) {
        val f = fingers[id] ?: return
        val dx = x - f.x; val dy = y - f.y
        f.x = x; f.y = y
        if (f.mayTap && mayTap(f, x, y, time)) {
            f.owedX += dx; f.owedY += dy
            return
        }
        f.mayTap = false
        slide(f, dx, dy)
    }

    /** Lifts a finger, which is when a tap counts. */
    fun up(id: Int, x: Double, y: Double, time: Double) {
        val f = up(id) ?: return
        if (f.mayTap && mayTap(f, x, y, time)) controls.tap(f.aim)
    }

    /** Forgets a finger that turned out not to be meant, such as the palm of a hand. */
    fun cancel(id: Int) { up(id) }

    /** Forgets them all. */
    fun clear() {
        fingers.clear()
        if (mover != null) { mover = null; controls.strafe = 0.0; controls.forward = 0.0 }
    }

    private fun mayTap(f: Finger, x: Double, y: Double, time: Double) =
        hypot(x - f.startX, y - f.startY) <= slop && time - f.aim.time <= LONGEST_TAP

    private fun up(id: Int): Finger? {
        val f = fingers.remove(id) ?: return null
        if (f === mover) {
            mover = null
            controls.strafe = 0.0; controls.forward = 0.0
            // Another may have been waiting on the left, such as a thumb put down during a tap there.
            fingers.values.firstOrNull { it.left && !it.mayTap }?.let { slide(it, 0.0, 0.0) }
        }
        return f
    }

    private fun slide(f: Finger, dx: Double, dy: Double) {
        if (f.left) {
            if (mover == null) mover = f
            if (mover === f) push(f)
            return
        }
        // Make up for what was held back bit by bit, so that the view neither jumps nor falls behind.
        val owed = hypot(f.owedX, f.owedY)
        val share = if (owed == 0.0) 0.0 else min(1.0, hypot(dx, dy) / owed)
        val x = dx + f.owedX * share; val y = dy + f.owedY * share
        f.owedX *= 1.0 - share; f.owedY *= 1.0 - share
        if (x != 0.0 || y != 0.0) controls.turn(-x * turning, -y * turning * (if (invertPitch) -1 else 1))
    }

    private fun push(f: Finger) {
        val ox = f.x - f.startX; val oy = f.startY - f.y
        val far = hypot(ox, oy) / reach
        // A little slack in the middle, and full speed before the edge.
        val share = if (far < 0.12) 0.0 else min(1.0, (far - 0.12) / 0.6) / far
        controls.strafe = ox / reach * share
        controls.forward = oy / reach * share
    }

    companion object {
        const val LONGEST_TAP = 0.2  // seconds
    }
}
