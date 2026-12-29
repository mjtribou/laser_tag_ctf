package ctf.lasertag.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/** How a sound reaches both ears. Made once and filled in again and again, as this happens many times a frame. */
class Reach {
    var loud = 0f
    /** How much of the treble gets through a wall and the air: a share for each sample of a lowpass filter. */
    var open = 1f
    /** How loud the treble is next to the rest, as a robot in front sounds brighter than one behind. */
    var ahead = 1f
    // For each ear: how loud, how loud its treble is, and how much later it hears it, in samples.
    var left = 1f; var right = 1f
    var leftShade = 1f; var rightShade = 1f
    var leftLate = 0f; var rightLate = 0f

    fun copy(o: Reach) {
        loud = o.loud; open = o.open; ahead = o.ahead
        left = o.left; right = o.right; leftShade = o.leftShade; rightShade = o.rightShade
        leftLate = o.leftLate; rightLate = o.rightLate
    }

    /** Goes some of the way to another one. */
    fun near(o: Reach, share: Float) {
        loud += (o.loud - loud) * share; open += (o.open - open) * share; ahead += (o.ahead - ahead) * share
        left += (o.left - left) * share; right += (o.right - right) * share
        leftShade += (o.leftShade - leftShade) * share; rightShade += (o.rightShade - rightShade) * share
        leftLate += (o.leftLate - leftLate) * share; rightLate += (o.rightLate - rightLate) * share
    }
}

/**
 * Makes directions audible, by what a head does to a sound.
 *
 * With headphones, the far ear hears it up to 0.66 ms later and without much of its treble, as
 * round a ball the size of a head (Brown and Duda's model). What is behind you loses treble for
 * both ears, more than a real ear would do, as nobody's own ears are known here. Turning your head
 * settles the rest. A phone's speakers are heard by both ears, so there only the loudness of
 * each side differs, and the treble.
 */
class Ears(private val rate: Int) {
    @Volatile var headphones = true

    /**
     * Fills in how a sound gets to you. [right] and [ahead] say where it comes from, as parts of a
     * direction of length 1: both are 0 for what is straight above you.
     */
    fun hear(right: Double, ahead: Double, strength: Double, dull: Double, out: Reach) {
        val r = right.coerceIn(-1.0, 1.0)
        val behind = (0.5 * (1.0 - ahead)).coerceIn(0.0, 1.0)
        out.loud = (strength * (1.0 - 0.15 * behind)).toFloat()
        out.open = share(OPEN * (SHUT / OPEN).pow(dull)).toFloat()
        out.ahead = (FRONT * (BACK / FRONT).pow(behind.pow(1.3))).toFloat()
        if (headphones) {
            out.left = side(-r).toFloat(); out.right = side(r).toFloat()
            out.leftShade = shade(-r).toFloat(); out.rightShade = shade(r).toFloat()
            val angle = asin(abs(r))
            val late = (HEAD / SOUND * (angle + sin(angle)) * rate).toFloat()
            out.leftLate = if (r > 0) late else 0f
            out.rightLate = if (r < 0) late else 0f
        } else {
            val turn = (r + 1.0) * PI / 4
            out.left = (SQRT2 * cos(turn)).toFloat(); out.right = (SQRT2 * sin(turn)).toFloat()
            out.leftShade = 1f; out.rightShade = 1f
            out.leftLate = 0f; out.rightLate = 0f
        }
    }

    /** Fills in a sound that is inside your head, or has no place. */
    fun centre(strength: Double, out: Reach, dull: Double = 0.0) {
        out.loud = strength.toFloat(); out.open = share(OPEN * (SHUT / OPEN).pow(dull)).toFloat(); out.ahead = 1f
        out.left = 1f; out.right = 1f; out.leftShade = 1f; out.rightShade = 1f; out.leftLate = 0f; out.rightLate = 0f
    }

    /** How loud it is at an ear, for a sound that is this much on its side. */
    private fun side(side: Double) = 1.0 + (if (side > 0) 0.12 else 0.3) * side

    /** How loud the treble is at an ear, for a sound that is this much on its side. */
    private fun shade(side: Double) = 1.05 + 0.95 * cos(1.2 * acos(side.coerceIn(-1.0, 1.0)))

    private fun share(frequency: Double) = 1.0 - exp(-2.0 * PI * min(frequency, 0.45 * rate) / rate)

    /** The same for the filters that do not change. */
    val aheadShare = share(2500.0).toFloat()
    val shadeShare = share(SOUND / HEAD / PI).toFloat()
    /** The most that an ear can be late, in samples. */
    val mostLate = max(1, (HEAD / SOUND * (PI / 2 + 1) * rate).toInt() + 2)

    private companion object {
        const val HEAD = 0.0875  // metres, half its width
        const val SOUND = 343.0  // metres a second
        const val OPEN = 15000.0  // Hz
        const val SHUT = 420.0
        const val FRONT = 1.12
        const val BACK = 0.3
        const val SQRT2 = 1.4142135623730951
    }
}
