package ctf.lasertag.app

import ctf.lasertag.core.Blaster
import ctf.lasertag.core.GlowMesh
import ctf.lasertag.core.Vec
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/** Returns a stronger version of a team colour, for light rather than paint. */
fun vivid(c: FloatArray): FloatArray = max(c[0], max(c[1], c[2])).coerceAtLeast(1e-3f).let { top -> FloatArray(3) { (c[it] / top).pow(1.6f) } }

/** Shots and flashes, drawn like render/tracers.py: a pulse, and a line of light that fades. */
class Tracers {
    private class Flight(val from: Vec, val along: Vec, val length: Double, val hit: Boolean, val color: FloatArray, var age: Double, val wide: Double)
    private class Burst(val at: () -> Vec?, val color: FloatArray, val size: Double, val lasts: Double, var left: Double)

    private val flights = ArrayList<Flight>()
    private val bursts = ArrayList<Burst>()
    val mesh = GlowMesh()

    fun fire(from: Vec, to: Vec, hit: Boolean, color: FloatArray, age: Double, blaster: Blaster) {
        val length = (to - from).length()
        if (length > 1e-3) flights.add(Flight(from, (to - from) * (1 / length), length, hit, vivid(color), max(age, STEP), WIDE[blaster] ?: 1.0))
    }

    /** Shows a muzzle flash, at a place that may move. */
    fun flash(color: FloatArray, size: Double, at: () -> Vec?) { bursts.add(Burst(at, vivid(color), size, FLASH_TIME, FLASH_TIME)) }

    fun clear() { flights.clear(); bursts.clear() }

    /** Moves everything on by [dt], and shapes it for an eye at [eye] whose picture goes along [right] and [up]. */
    fun update(dt: Double, eye: Vec, right: Vec, up: Vec) {
        mesh.clear()
        flights.removeAll { f ->
            f.age += dt
            f.age > f.length / SPEED + max(BOLT_LENGTH / SPEED, max(FADE, SPARK_TIME))
        }
        for (f in flights) draw(f, max(dt, STEP), eye, right, up)
        bursts.removeAll { b ->
            b.left -= dt
            val at = b.at()
            if (b.left <= 0.0 || at == null) true
            else {
                star(at, b.color, b.size * grown(eye, at) * (0.6 + 0.4 * b.left / b.lasts), 1f, 7, right, up)
                false
            }
        }
    }

    private fun grown(eye: Vec, at: Vec) = max(1.0, (eye - at).length() / (2 * FULL_SIZE))

    private fun draw(f: Flight, dt: Double, eye: Vec, right: Vec, up: Vec) {
        val travelled = f.age * SPEED
        val sinceHit = f.age - f.length / SPEED
        val head = min(f.length, travelled)
        val tail = max(0.0, travelled - max(BOLT_LENGTH, SPEED * dt))
        // The line stays where it is once the pulse has landed, and fades.
        val left = (1.0 - max(0.0, sinceHit) / FADE).toFloat()
        if (left > 0f) {
            val c = f.color
            val from = max(0.0, head - TRAIL_LENGTH)
            strip(f, from, head, TRAIL_WIDTH, eye, FloatArray(3) { 0.45f * c[it] * left }, FloatArray(3) { 0.8f * c[it] * left })
            strip(f, from, head, 0.35 * TRAIL_WIDTH, eye, FloatArray(3) { (0.2f + 0.5f * c[it]) * left }, FloatArray(3) { (0.4f + 0.6f * c[it]) * left })
        }
        if (head - tail > 0.01) {
            strip(f, tail, head, BOLT_WIDTH, eye, NONE, f.color)
            strip(f, tail, head, 0.55 * BOLT_WIDTH, eye, NONE, f.color)
            strip(f, tail, head, 0.3 * BOLT_WIDTH, eye, FloatArray(3) { 0.45f * f.color[it] }, WHITE)
        }
        val spark = 1.0 - sinceHit / SPARK_TIME
        if (f.hit && sinceHit >= 0.0 && spark > 0.0) {
            val at = f.from + f.along * (f.length - 0.05)
            star(at, f.color, SPARK_SIZE * f.wide * grown(eye, at) * (0.5 + 0.5 * spark), spark.toFloat(), 9, right, up)
        }
    }

    /** Adds a strip along part of a shot's path, facing the eye. Each end is as wide as its own distance calls for. */
    private fun strip(f: Flight, from: Double, to: Double, width: Double, eye: Vec, tail: FloatArray, head: FloatArray) {
        val a = f.from + f.along * from; val b = f.from + f.along * to
        val e = eye - a; val d = f.along
        var side = Vec(d.y * e.z - d.z * e.y, d.z * e.x - d.x * e.z, d.x * e.y - d.y * e.x)
        if (side.length() < 1e-5) side = Vec(d.y, -d.x, 0.0)
        side *= 1 / side.length().coerceAtLeast(1e-6)
        val near = side * (f.wide * width * max(LEAST_WIDTH, (eye - a).length() / FULL_SIZE))
        val far = side * (f.wide * width * max(LEAST_WIDTH, (eye - b).length() / FULL_SIZE))
        for (s in SIDES) mesh.quad(listOf(a, a + near * s, b + far * s, b), listOf(tail, NONE, NONE, head))
    }

    private fun star(at: Vec, color: FloatArray, size: Double, bright: Float, points: Int, right: Vec, up: Vec) {
        val white = FloatArray(3) { bright }
        val edge = FloatArray(3) { (0.35f + 0.65f * color[it]) * bright }
        val glow = FloatArray(3) { 0.6f * color[it] * bright }
        for (i in 0 until points) {
            val angle = 2 * PI * i / points; val half = PI / points
            fun spot(a: Double, r: Double) = at + right * (size * r * cos(a)) + up * (size * r * sin(a))
            mesh.quad(listOf(at, spot(angle - half, 0.3), spot(angle, if (i % 2 == 1) 1.0 else 0.62), spot(angle + half, 0.3)), listOf(white, edge, NONE, edge))
            mesh.quad(listOf(at, spot(angle - half, 0.8), spot(angle, 0.8), spot(angle + half, 0.8)), listOf(glow, NONE, NONE, NONE))
        }
    }

    private companion object {
        val WIDE = mapOf(Blaster.SCATTER to 0.55, Blaster.LONGSHOT to 1.7)  // than the usual ones
        const val SPEED = 1200.0
        const val BOLT_LENGTH = 3.5
        const val TRAIL_LENGTH = 60.0
        const val FADE = 0.12
        const val BOLT_WIDTH = 0.24
        const val TRAIL_WIDTH = 0.12
        const val SPARK_SIZE = 0.8
        const val SPARK_TIME = 0.16
        const val FLASH_TIME = 0.08
        const val FULL_SIZE = 6.0  // metres; pulses further off are drawn wider, and nearer ones narrower
        const val LEAST_WIDTH = 0.2
        const val STEP = 1.0 / 60.0
        val NONE = floatArrayOf(0f, 0f, 0f)
        val WHITE = floatArrayOf(1f, 1f, 1f)
        val SIDES = doubleArrayOf(-1.0, 1.0)
    }
}
