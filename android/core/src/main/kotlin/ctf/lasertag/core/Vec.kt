package ctf.lasertag.core

import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt

/** A place or direction. X is right, Y is forward and Z is up, in metres, as everywhere in the game. */
data class Vec(val x: Double, val y: Double, val z: Double) {
    operator fun plus(o: Vec) = Vec(x + o.x, y + o.y, z + o.z)
    operator fun minus(o: Vec) = Vec(x - o.x, y - o.y, z - o.z)
    operator fun times(s: Double) = Vec(x * s, y * s, z * s)
    fun length() = sqrt(x * x + y * y + z * z)
    fun flat() = hypot(x, y)
    fun mix(o: Vec, share: Double) = Vec(x + (o.x - x) * share, y + (o.y - y) * share, z + (o.z - z) * share)

    companion object {
        val ZERO = Vec(0.0, 0.0, 0.0)

        /** Where a player looks. Yaw 0 faces +Y and grows to the left; pitch grows upwards. In radians. */
        fun forward(yaw: Double, pitch: Double) = Vec(-sin(yaw) * cos(pitch), cos(yaw) * cos(pitch), sin(pitch))
    }
}

const val RED = 0
const val BLUE = 1

/** The first neutral flag. In arenas with several, the others count on from here. */
const val NEUTRAL = 2

fun lerpDegrees(a: Double, b: Double, share: Double): Double = a + (((b - a + 180.0).mod(360.0)) - 180.0) * share
