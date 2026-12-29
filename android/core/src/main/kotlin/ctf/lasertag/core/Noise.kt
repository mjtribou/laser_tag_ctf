package ctf.lasertag.core

import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Something that was to be heard. [much] is how loud it was for one of its kind, from 0 to 1, and
 * [pid] whose it is, or whom it happened to.
 */
data class Noise(val kind: String, val at: Vec? = null, val much: Double = 1.0, val pid: Int? = null)

/** What is left of a noise somewhere: how loud, and how much of its treble is lost, both from 0 to 1. */
class Heard(val strength: Double, val dull: Double)

/** What makes a noise, from configs/noises.json, and how much of it gets to you. Matches game/noise.py. */
class Noises(json: String) {
    class Kind(val loud: Double, val reach: Double?, val walls: Double, val everywhere: Boolean)

    val kinds: Map<String, Kind> = Json.parseObject(json)["kinds"].asMap().mapValues { (_, v) ->
        v.asMap().let { Kind(it.num("loud"), it["reach"] as? Double, it.num("walls", 1.0), it.bool("everywhere")) }
    }

    /** Returns what is left of a noise so many metres away, with so many metres of [wall] in between. */
    fun heard(name: String, distance: Double, wall: Double = 0.0, much: Double = 1.0): Heard {
        val kind = kinds.getValue(name)
        if (much <= 0.0) return SILENCE
        if (kind.reach == null) return Heard(kind.loud * much, 0.0)
        val reach = kind.reach * sqrt(much)
        var left = max(0.0, 1.0 - (distance / reach).pow(2)) / (1.0 + distance / NEAR)
        if (kind.everywhere) left = 0.5 + 0.5 * left
        var dull = 0.3 * min(1.0, distance / 100.0)
        if (wall > 0.0) {
            left *= kind.walls.pow(0.7 + 0.1 * wall)
            dull = min(1.0, dull + 0.55 + 0.03 * wall)
        }
        val strength = kind.loud * much * left
        return Heard(if (strength >= FAINTEST) strength else 0.0, dull)
    }

    companion object {
        const val FAINTEST = 0.01
        const val QUIETEST_FALL = 2.5
        private const val NEAR = 5.0
        private const val CROUCHING = 0.45
        private const val QUIETEST_SPEED = 0.3
        private const val HARDEST_FALL = 12.0
        private const val SURFACE = 0.3
        private val SILENCE = Heard(0.0, 0.0)

        /** Returns how loud a robot's motor and tyres are. */
        fun rolling(speed: Double, runSpeed: Double, crouching: Boolean): Double =
            if (speed < QUIETEST_SPEED) 0.0 else min(1.0, (speed / max(0.1, runSpeed)).pow(2.7)) * (if (crouching) CROUCHING else 1.0)

        /** Returns how loud it is to land at this speed. */
        fun landing(fallSpeed: Double) = if (fallSpeed < QUIETEST_FALL) 0.0 else min(1.0, fallSpeed / HARDEST_FALL)

        /** Returns how many metres there are from the first wall to the last between two places, or 0 if nothing is in the way. */
        fun wallBetween(blocks: Blocks, a: Vec, b: Vec): Double {
            val far = (b - a).length()
            if (far <= SURFACE) return 0.0
            val way = (b - a) * (1.0 / far)
            val first = Shooting.distanceToWall(blocks, a, way, far - SURFACE) ?: return 0.0
            val last = Shooting.distanceToWall(blocks, b, way * -1.0, far) ?: 0.0
            return max(0.1, far - first - last)
        }
    }
}
