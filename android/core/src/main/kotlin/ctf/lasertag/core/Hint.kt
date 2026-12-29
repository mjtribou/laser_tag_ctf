package ctf.lasertag.core

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sqrt

/** What the commander of your team would have you do. You may ignore it. */
class Hint(
    /** Goes up with every new hint. The same one may still move. */
    val number: Int,
    val icon: Icon, val text: String,
    /** Where to go, on the floor. */
    val at: Vec?,
    /** What to watch from there, at the height of the eyes. */
    val look: Vec?,
    /** Seconds from this update until you should be there. */
    val seconds: Double?,
    /** Whether to throw a grenade ahead first, and whether to stay low and wait. */
    val grenade: Boolean, val low: Boolean,
    /** What the whole team is up to. */
    val plan: String,
) {
    /** The picture for each job. Newer servers may have jobs that this app does not know. */
    enum class Icon(internal val job: String?) { FLAG("take"), SHIELD("escort"), CROSSHAIR("hunt"), EYE("go"), POINT("carry"), OTHER(null) }

    companion object {
        /** Returns null if there is nothing in it to show. */
        fun parse(m: Map<String, Any?>): Hint? {
            fun place(key: String) = m[key].asPoint()?.takeIf { it.x.isFinite() && it.y.isFinite() && it.z.isFinite() }
            val at = place("at"); val text = m.text("text").trim().take(60)
            if (at == null && text.isEmpty()) return null
            val job = m.text("job")
            return Hint(
                m.int("n"), Icon.entries.firstOrNull { it.job == job } ?: Icon.OTHER, text, at, place("look"),
                (m["secs"] as? Double)?.takeIf { it.isFinite() }, m.bool("grenade"), m.bool("low"), m.text("plan").trim().take(60),
            )
        }
    }
}

/** What to write about a hint. [soon] is how many seconds are left to get there, and 0 when it is time. */
data class HintLine(val number: Int, val icon: Hint.Icon, val text: String, val grenade: Boolean, val low: Boolean, val soon: Int?, val plan: String)

/**
 * Follows the hints as they come, and works out where the marker is: at the place to go to, or at
 * what to watch once you are there. Makes no new objects while a hint stays the same.
 */
class Guide {
    private var hint: Hint? = null
    private var due: Double? = null  // by our clock
    private var line: HintLine? = null

    /** Whether there is a marker to show, and where. */
    var marked = false
        private set
    var x = 0.0
        private set
    var y = 0.0
        private set
    var z = 0.0
        private set
    /** True while the marker shows what to watch. */
    var watching = false
        private set
    /** Metres to the place to go to. */
    var distance = 0.0
        private set
    /** When this hint came, by our clock. */
    var since = 0.0
        private set
    val icon get() = if (watching) Hint.Icon.EYE else hint?.icon ?: Hint.Icon.OTHER

    /** Takes the newest hint, or null if there is none, and when it was [sent], by our clock. */
    fun hear(new: Hint?, sent: Double, now: Double) {
        val old = hint
        hint = new
        if (new == null) { stop(); return }
        val fresh = old == null || old.number != new.number
        if (fresh) { since = now; marked = false; watching = false }
        val seconds = new.seconds
        val then = due
        // The server rounds a little, which must not make the seconds jump back and forth.
        due = if (seconds == null) null else (sent + seconds).let { if (!fresh && then != null && abs(it - then) < 0.25) then else it }
    }

    /** Forgets the hint at once. */
    fun stop() { hint = null; due = null; line = null; marked = false; watching = false }

    /** Moves the marker, for someone whose feet are [feet] below [me]. */
    fun update(dt: Double, me: Vec, feet: Double) {
        val h = hint ?: return
        val at = h.at
        if (at == null) { marked = false; return }
        val dx = at.x - me.x; val dy = at.y - me.y; val dz = at.z - (me.z - feet)
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        val watch = h.look != null && distance < (if (watching) LEAVE else NEAR)
        val target = if (watch) h.look!! else at
        val height = if (watch) 0.0 else ABOVE_FLOOR
        if (!marked || watch != watching) {
            x = target.x; y = target.y; z = target.z + height
        } else {
            val share = 1.0 - exp(-12.0 * dt)
            x += (target.x - x) * share; y += (target.y - y) * share; z += (target.z + height - z) * share
        }
        marked = true; watching = watch
    }

    /** How clear the marker is, from 0 to 1. It goes away when you are there. */
    val clear get() = if (watching) 1.0 else ((distance - 1.5) / (NEAR - 1.5)).coerceIn(0.0, 1.0)

    /** Returns what to write, or null. The same object for as long as it says the same. */
    fun line(now: Double): HintLine? {
        val h = hint ?: return null
        if (h.text.isEmpty()) return null
        val soon = due?.let { max(0, ceil(it - now).toInt()) }
        val old = line
        if (old != null && old.number == h.number && old.soon == soon && old.text == h.text && old.icon == h.icon && old.grenade == h.grenade && old.low == h.low && old.plan == h.plan) return old
        return HintLine(h.number, h.icon, h.text, h.grenade, h.low, soon, h.plan).also { line = it }
    }

    companion object {
        const val NEAR = 3.0  // metres
        private const val LEAVE = 4.0  // a little more, or it would flicker
        const val ABOVE_FLOOR = 1.5
    }
}

/**
 * Where a place is on the screen. If it is not on it, this gives a spot nearer the middle for an
 * arrow, and which way that points. X and Y go from -1 to 1, to the right and up, as in OpenGL.
 */
class Pointer {
    var onScreen = false
        private set
    var x = 0.0
        private set
    var y = 0.0
        private set
    /** Which way to turn, in degrees to the left from straight up. */
    var angle = 0.0
        private set
    private var side = 1.0

    /**
     * [camera] is the matrix from the world to the screen, and [yaw] where it looks, in degrees.
     * [edge] is what the arrows go around: the corners of a shape without dents that has the middle
     * of the screen in it, one after the other. [marginX] and [marginY] are how near the edge of
     * the screen a place may be and still count as on it.
     */
    fun find(camera: FloatArray, eye: Vec, yaw: Double, aspect: Double, px: Double, py: Double, pz: Double, edge: DoubleArray, marginX: Double, marginY: Double) {
        val cx = camera[0] * px + camera[4] * py + camera[8] * pz + camera[12]
        val cy = camera[1] * px + camera[5] * py + camera[9] * pz + camera[13]
        val w = camera[3] * px + camera[7] * py + camera[11] * pz + camera[15]
        if (w > 0.05 && abs(cx) <= w * (1.0 - marginX) && abs(cy) <= w * (1.0 - marginY)) {
            onScreen = true
            x = cx / w; y = cy / w; angle = 0.0
            return
        }
        onScreen = false
        var dx: Double; var dy: Double  // in heights of the screen
        if (w > 0.05) {
            dx = cx * aspect; dy = cy
            if (abs(dx) > 1e-9) side = if (dx > 0) 1.0 else -1.0
        } else {
            // Behind you: turn to the nearer side. Straight behind, keep to the side it was on.
            val a = Math.toRadians(yaw); val ex = px - eye.x; val ey = py - eye.y
            val right = ex * Math.cos(a) + ey * Math.sin(a); val flat = hypot(ex, ey)
            if (abs(right) > 0.1 * flat) side = if (right > 0) 1.0 else -1.0
            dx = side * max(flat, 0.01); dy = pz - eye.z
        }
        val length = hypot(dx, dy)
        if (length < 1e-9) { dx = side; dy = 0.0 } else { dx /= length; dy /= length }
        angle = Math.toDegrees(atan2(-dx, dy))
        dx /= aspect
        // Go that way until the edge.
        var far = Double.MAX_VALUE
        val corners = edge.size / 2
        for (i in 0 until corners) {
            val j = (i + 1) % corners
            val ax = edge[2 * i]; val ay = edge[2 * i + 1]
            val bx = edge[2 * j] - ax; val by = edge[2 * j + 1] - ay
            val cross = dx * by - dy * bx
            if (abs(cross) < 1e-12) continue
            val t = (ax * by - ay * bx) / cross; val s = (ax * dy - ay * dx) / cross
            if (t > 0.0 && s >= -1e-9 && s <= 1.0 + 1e-9 && t < far) far = t
        }
        if (far == Double.MAX_VALUE) far = 0.0
        x = dx * far; y = dy * far
    }

    /** How clear a marker may be here, so that it never hides whom you aim at. [size] is the height of the screen in dp. */
    fun clearOfCrosshair(aspect: Double, size: Double): Double {
        if (!onScreen) return 1.0
        val off = hypot(x * aspect, y) * size / 2
        return ((off - 26.0) / 50.0).coerceIn(0.0, 1.0) * 0.85 + 0.15
    }
}
