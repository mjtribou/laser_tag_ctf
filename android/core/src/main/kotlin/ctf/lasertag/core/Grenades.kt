package ctf.lasertag.core

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** Grenades in flight, and the light they give off, which beats faster as the fuse runs out. Matches render/grenades.py. */
class Grenades {
    class Flying(val team: Int, private val began: Double, val gadget: Gadget = Gadget.BLAST) {
        var at = Vec.ZERO
            internal set
        /** How it has rolled so far, as a matrix. */
        var turn = Mat4.identity()
            internal set
        /** Metres down to the floor, or null if that is far. */
        var drop: Double? = null
            internal set
        internal var last: Vec? = null
        internal var spun = 0
        internal val trail = ArrayDeque<kotlin.Pair<Double, Vec>>()  // when, and where it was, newest first

        /** How bright it is, and how far it has swollen to go off, both up to 1. */
        var shine = 1.0
            internal set
        var ending = 0.0
            internal set

        /** How close to the floor its light is, from 0 to 1, and how clear of it a halo is. */
        val near get() = drop?.let { max(0.0, 1.0 - max(0.0, it - SIZE) / POOL_REACH) } ?: 0.0
        val clear get() = drop?.let { min(1.0, max(0.0, it - SIZE) / 0.5) } ?: 1.0

        internal fun age(now: Double, fuse: Double) {
            val age = now - began
            ending = if (age < fuse) max(0.0, 1.0 - (fuse - age) / 0.35) else 1.0
            shine = max(beat(age, fuse), ending)
        }
    }

    private val byId = HashMap<Int, Flying>()
    val all: Collection<Flying> get() = byId.values

    fun clear() = byId.clear()

    fun update(now: Double, dt: Double, view: Timeline.Pair, blocks: Blocks, fuse: (Gadget) -> Double) {
        val there = view.after.grenades
        byId.keys.retainAll(there.mapTo(HashSet()) { it.id })
        for (g in there) {
            val before = view.before.grenades.firstOrNull { it.id == g.id }
            val at = if (before == null || (before.at - g.at).length() > TELEPORT_DISTANCE) g.at else before.at.mix(g.at, view.share)
            val one = byId.getOrPut(g.id) { Flying(g.team, now, g.gadget) }
            one.age(now, fuse(one.gadget))
            move(one, at, now, dt)
            one.drop = Shooting.distanceToWall(blocks, at, Vec(0.0, 0.0, -1.0), 6.0)
        }
    }

    private fun move(one: Flying, at: Vec, now: Double, dt: Double) {
        var gone = at - (one.last ?: at)
        if (gone.length() > TELEPORT_DISTANCE) { one.trail.clear(); gone = Vec.ZERO }
        one.last = at; one.at = at
        // Roll the way it goes, around an axis that lies across that.
        val far = gone.flat()
        if (dt > 0.0 && far > 1e-4) {
            val half = min(far / SIZE, MOST_SPIN * dt) / 2; val s = (sin(half) / far).toFloat()
            one.turn = Mat4.times(Mat4.quaternion((-gone.y).toFloat() * s, gone.x.toFloat() * s, 0f, cos(half).toFloat()), one.turn)
            if (++one.spun % 100 == 0) one.turn = straightened(one.turn)
        }
        if (one.trail.isEmpty() || now - one.trail.first().first >= TRAIL_STEP) one.trail.addFirst(now to at)
        while (one.trail.isNotEmpty() && now - one.trail.last().first > TRAIL_TIME) one.trail.removeLast()
    }

    /** Adds the trails to [mesh]: strips of light that face the [eye] and fade. */
    fun trails(mesh: GlowMesh, now: Double, eye: Vec, colorOf: (Flying) -> FloatArray) {
        for (one in all) {
            val points = ArrayList<kotlin.Pair<Double, Vec>>(one.trail.size + 1)
            points.add(now to one.at); points.addAll(one.trail)
            if ((points.last().second - one.at).length() < 0.15) continue  // it lies still
            val color = colorOf(one)
            val edges = points.mapIndexed { i, (then, spot) ->
                val d = points[max(0, i - 1)].second - points[min(points.size - 1, i + 1)].second; val e = eye - spot
                var side = Vec(d.y * e.z - d.z * e.y, d.z * e.x - d.x * e.z, d.x * e.y - d.y * e.x)
                val left = max(0.0, 1.0 - (now - then) / TRAIL_TIME)
                side = if (side.length() < 1e-6) Vec.ZERO else side * (TRAIL_WIDTH * (0.3 + 0.7 * left) / side.length())
                Triple(spot, side, FloatArray(3) { (0.9 * left * left * color[it]).toFloat() })
            }
            for ((a, b) in edges.zipWithNext()) for (way in WAYS) {
                mesh.quad(listOf(a.first, a.first + a.second * way, b.first + b.second * way, b.first), listOf(a.third, NONE, NONE, b.third))
            }
        }
    }

    companion object {
        const val SIZE = 0.2  // metres from the middle to the outside
        private const val SLOW = 1.5  // beats a second, when thrown
        private const val FAST = 9.0  // and when it goes off
        const val FAINT = 0.25
        const val POOL_REACH = 4.0
        private const val TRAIL_TIME = 0.4
        private const val TRAIL_WIDTH = 0.17
        private const val TRAIL_STEP = 1.0 / 25.0
        private const val MOST_SPIN = 14.0
        private val NONE = floatArrayOf(0f, 0f, 0f)
        private val WAYS = doubleArrayOf(-1.0, 1.0)

        /** How bright a grenade is, from [FAINT] to 1, [age] seconds after it was thrown. */
        fun beat(age: Double, fuse: Double): Double {
            val t = age.coerceIn(0.0, fuse)
            val wave = 0.5 + 0.5 * cos(2 * PI * (SLOW * t + (FAST - SLOW) * t * t / (2 * fuse)))
            return FAINT + (1.0 - FAINT) * wave * wave
        }

        /** Many small turns add up to small errors, which would bend the shape. */
        internal fun straightened(m: FloatArray): FloatArray {
            fun column(i: Int) = Vec(m[4 * i].toDouble(), m[4 * i + 1].toDouble(), m[4 * i + 2].toDouble())
            fun dot(a: Vec, b: Vec) = a.x * b.x + a.y * b.y + a.z * b.z
            val x = column(0).let { it * (1 / sqrt(dot(it, it))) }
            val y = column(1).let { it - x * dot(x, it) }.let { it * (1 / sqrt(dot(it, it))) }
            val z = Vec(x.y * y.z - x.z * y.y, x.z * y.x - x.x * y.z, x.x * y.y - x.y * y.x)
            return Mat4.identity().also { for ((i, v) in listOf(x, y, z).withIndex()) { it[4 * i] = v.x.toFloat(); it[4 * i + 1] = v.y.toFloat(); it[4 * i + 2] = v.z.toFloat() } }
        }
    }
}
