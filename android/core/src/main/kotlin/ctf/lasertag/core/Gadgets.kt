package ctf.lasertag.core

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/** What to take along besides a blaster, as in game/gadgets.py. What each of them does is in the server's [Rules]. */
enum class Gadget(val key: String, val label: String, val about: List<String>) {
    BLAST("blast", "Blast", listOf("takes two bars from", "whoever is near")),
    SMOKE("smoke", "Smoke", listOf("nobody sees", "through the cloud")),
    SENSOR("sensor", "Sensor", listOf("shows enemies near", "it on your map"));

    companion object {
        /** Returns the gadget of that name, or else the usual one. */
        fun of(key: String?) = entries.firstOrNull { it.key == key } ?: BLAST
    }
}

/** Smoke that is [age] seconds old and goes [of] seconds after it came. */
class Cloud(val id: Int, val at: Vec, val radius: Double, val age: Double, val of: Double)

/** A sensor on the floor. [at] is its eye, and [sees] whether it has found someone. */
class Sensor(val id: Int, val team: Int, val at: Vec, val reach: Double, val sees: Boolean)

/** How a cloud looks: a black ball with light around it. Matches render/gadgets.py. */
object Smoke {
    private const val GROWS = 0.5
    private const val FADES = 1.0
    /** How far the light around it goes, in radii, and how many degrees a second its wisps turn. */
    const val OUTER = 1.4
    val SPIN = doubleArrayOf(14.0, -23.0)
    /** Metres that the middle is above the floor. */
    const val FLOOR = 1.35

    /** How bright it is [out] radii from the middle: a sharp line around the ball, and a glow that fades. */
    fun rim(out: Double): Double {
        val past = out - 1.0
        if (past < -0.03 || out >= OUTER) return 0.0
        val line = if (past < 0.0) exp(-(past / 0.014).pow(2)) else exp(-past / 0.022)
        return minOf(1.0, line + 0.42 * exp(-maxOf(0.0, past) / 0.11) * (1.0 - maxOf(0.0, past) / (OUTER - 1.0)))
    }

    /** The same for the light on the floor, which one sees at a flat angle, so it is wider. */
    fun spill(out: Double): Double {
        val past = maxOf(0.0, out - 1.0)
        return if (out < 0.95 || out >= OUTER) 0.0 else (0.9 * exp(-past / 0.07) + 0.25 * exp(-past / 0.2)) * (1.0 - past / (OUTER - 1.0))
    }

    /** How bright the light is that is being drawn in: streaks that wind towards the ball. [turn] is in radians. */
    fun wisp(out: Double, turn: Double): Double {
        val past = (out - 1.0) / (OUTER - 1.0)
        if (past < 0.0 || past >= 1.0) return 0.0
        val streak = maxOf(0.0, sin(5.0 * turn + 7.0 * past)).pow(4) + 0.6 * maxOf(0.0, sin(3.0 * turn + 5.0 * past + 1.0)).pow(6)
        return minOf(1.0, 0.55 * streak * (1.0 - past).pow(2))
    }

    /** How big a cloud is, as a share of its full size. It opens fast, and falls into itself at the end. */
    fun size(age: Double, of: Double): Double {
        val left = 1.0 - (age / GROWS).coerceIn(0.0, 1.0)
        val ending = ((age - (of - 0.5 * FADES)) / (0.5 * FADES)).coerceIn(0.0, 1.0)
        return (1.0 - left * left) * (1.0 - ending * ending)
    }

    /** How much wider the edge of a ball looks than it is, from [away] radii: from nearby one sees less than half of it. */
    fun widened(away: Double) = away / sqrt(abs(away * away - 1.0))

    /** The clouds as they are between two updates. */
    fun between(view: Timeline.Pair): List<Cloud> = view.after.smoke.map { c ->
        val before = view.before.smoke.firstOrNull { it.id == c.id } ?: return@map c
        Cloud(c.id, c.at, c.radius, before.age + (c.age - before.age) * view.share, c.of)
    }

    /** How dark it is for an [eye] that may be in one of them, from 0 to 1. */
    fun around(eye: Vec, clouds: List<Cloud>): Double = clouds.maxOfOrNull {
        ((size(it.age, it.of) * it.radius - (it.at - eye).length()) / 0.5).coerceIn(0.0, 1.0)
    } ?: 0.0
}
