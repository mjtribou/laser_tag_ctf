package ctf.lasertag.core

import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** Where shots go and what they hit, by the same rules as game/shooting.py, to draw your own at once. */
object Shooting {
    const val EYE_HEIGHT = 0.30  // above a player's centre, as a share of their height
    private const val MOST_RECOIL = 4.0  // degrees

    class Trace(val end: Vec, val who: Int?, val hit: Boolean)

    /** Returns how far from the aim a shot may go. [speed] is in metres a second, across the floor. */
    fun spreadDegrees(rules: Rules, speed: Double, onGround: Boolean, recoil: Double): Double =
        rules.get("base_spread_deg", 1.0) + rules.get("spread_move_factor", 2.0) * (if (onGround) min(1.0, speed / max(0.1, rules.runSpeed)) else 1.0) + recoil

    fun recoilAfterShot(rules: Rules, recoil: Double) = min(MOST_RECOIL, recoil + abs(rules.get("recoil_per_shot_deg", 0.18)))

    fun recoilAfterTime(rules: Rules, recoil: Double, dt: Double): Double {
        val left = recoil * exp(-max(0.0, rules.get("recoil_decay_hz", 7.5)) * max(0.0, dt))
        return if (left >= 1e-4) left else 0.0
    }

    /** Returns the luck of one shot: which way it strays, and what share of the spread. Some blasters fire several at once. */
    fun chance(pid: Int, number: Int, pellet: Int = 0): Pair<Double, Double> {
        val dice = PythonRandom(if (pellet == 0) "$pid:$number" else "$pid:$number:$pellet")
        return 2.0 * Math.PI * dice.random() to sqrt(dice.random())
    }

    /** Returns the direction of a shot. [yaw] and [pitch] are in radians. */
    fun direction(yaw: Double, pitch: Double, spreadDegrees: Double, chance: Pair<Double, Double>): Vec {
        val f = Vec.forward(yaw, pitch)
        val stray = Math.toRadians(max(0.0, spreadDegrees)) * chance.second
        if (stray <= 1e-9) return f
        val rx = cos(yaw); val ry = sin(yaw)  // to the right, and level
        val ux = ry * f.z; val uy = -rx * f.z; val uz = rx * f.y - ry * f.x  // up from the shot
        val across = sin(stray) * cos(chance.first); val up = sin(stray) * sin(chance.first)
        val ahead = cos(stray)
        return Vec(f.x * ahead + rx * across + ux * up, f.y * ahead + ry * across + uy * up, f.z * ahead + uz * up)
    }

    /** Returns how far a shot goes before it meets a block, or null. */
    fun distanceToWall(blocks: Blocks, start: Vec, d: Vec, reach: Double): Double? {
        val cube = blocks.cube
        val cell = intArrayOf(floor(start.x / cube).toInt(), floor(start.y / cube).toInt(), floor(start.z / cube).toInt())
        val from = doubleArrayOf(start.x, start.y, start.z); val by = doubleArrayOf(d.x, d.y, d.z)
        val step = IntArray(3); val next = DoubleArray(3); val width = DoubleArray(3)
        for (i in 0..2) {
            if (abs(by[i]) <= 1e-12) {
                next[i] = Double.POSITIVE_INFINITY; width[i] = Double.POSITIVE_INFINITY
            } else {
                step[i] = if (by[i] > 0) 1 else -1
                next[i] = ((cell[i] + (if (by[i] > 0) 1 else 0)) * cube - from[i]) / by[i]
                width[i] = cube / abs(by[i])
            }
        }
        while (true) {
            val i = if (next[0] <= next[1] && next[0] <= next[2]) 0 else if (next[1] <= next[2]) 1 else 2
            val gone = next[i]
            if (gone > reach) return null
            cell[i] += step[i]
            next[i] += width[i]
            if (blocks.solid(cell[0], cell[1], cell[2])) return max(0.0, gone)
        }
    }

    private fun distanceToPlayer(start: Vec, d: Vec, reach: Double, c: Vec, radius: Double, height: Double): Double? {
        var enter = 0.0; var leave = reach
        for (i in 0..2) {
            val s = if (i == 0) start.x else if (i == 1) start.y else start.z
            val by = if (i == 0) d.x else if (i == 1) d.y else d.z
            val at = if (i == 0) c.x else if (i == 1) c.y else c.z
            val h = if (i == 2) 0.5 * height else radius
            if (abs(by) < 1e-9) {
                if (abs(s - at) > h) return null
                continue
            }
            val a = (at - h - s) / by; val b = (at + h - s) / by
            enter = max(enter, min(a, b)); leave = min(leave, max(a, b))
            if (enter > leave) return null
        }
        return enter
    }

    fun trace(blocks: Blocks, start: Vec, direction: Vec, reach: Double, places: Map<Int, Vec>, radius: Double, height: Double): Trace {
        val wall = distanceToWall(blocks, start, direction, reach)
        var who: Int? = null
        var gone = wall ?: reach
        val limit = gone
        for ((pid, centre) in places) {
            val d = distanceToPlayer(start, direction, limit, centre, radius, height) ?: continue
            if (who == null || d < gone) { who = pid; gone = d }
        }
        return Trace(start + direction * gone, who, who != null || wall != null)
    }
}

/** Python's random.Random for a text seed, as the server and its clients must roll the same dice. */
class PythonRandom(seed: String) {
    private val state = IntArray(N)
    private var at = N

    init {
        // The seed is the text followed by its SHA-512, read as one big number, lowest 32 bits first.
        val text = seed.toByteArray(Charsets.UTF_8)
        val bytes = (text + MessageDigest.getInstance("SHA-512").digest(text)).dropWhile { it == 0.toByte() }
        val key = IntArray((bytes.size + 3) / 4)
        for ((i, b) in bytes.asReversed().withIndex()) key[i / 4] = key[i / 4] or ((b.toInt() and 0xff) shl (8 * (i % 4)))
        initialise(key)
    }

    private fun initialise(key: IntArray) {
        state[0] = 19650218
        for (i in 1 until N) state[i] = 1812433253 * (state[i - 1] xor (state[i - 1] ushr 30)) + i
        var i = 1; var j = 0
        repeat(max(N, key.size)) {
            state[i] = (state[i] xor ((state[i - 1] xor (state[i - 1] ushr 30)) * 1664525)) + key[j] + j
            i++; j++
            if (i >= N) { state[0] = state[N - 1]; i = 1 }
            if (j >= key.size) j = 0
        }
        repeat(N - 1) {
            state[i] = (state[i] xor ((state[i - 1] xor (state[i - 1] ushr 30)) * 1566083941)) - i
            i++
            if (i >= N) { state[0] = state[N - 1]; i = 1 }
        }
        state[0] = 1 shl 31
    }

    private fun next(): Int {
        if (at >= N) {
            for (k in 0 until N) {
                val y = (state[k] and (1 shl 31)) or (state[(k + 1) % N] and 0x7fffffff)
                state[k] = state[(k + M) % N] xor (y ushr 1) xor (if (y and 1 != 0) 0x9908b0df.toInt() else 0)
            }
            at = 0
        }
        var y = state[at++]
        y = y xor (y ushr 11)
        y = y xor ((y shl 7) and 0x9d2c5680.toInt())
        y = y xor ((y shl 15) and 0xefc60000.toInt())
        return y xor (y ushr 18)
    }

    /** Returns a number from 0 up to, but not including, 1. */
    fun random(): Double {
        val a = (next() ushr 5).toLong(); val b = (next() ushr 6).toLong()
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }

    private companion object {
        const val N = 624
        const val M = 397
    }
}
