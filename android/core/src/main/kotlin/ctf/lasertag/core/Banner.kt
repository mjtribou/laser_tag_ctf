package ctf.lasertag.core

import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sin

/** How the cloth of a flag hangs at a moment: it waves, and trails behind whoever carries it. The same as render/flag.py. */
class Banner(turned: Double = 0.0) {
    /** Which way the cloth goes from the pole, in degrees. */
    var heading = turned
        private set
    private var phase = turned / 40.0  // so that two flags do not wave alike
    private var pace = 0.0
    private var was: Vec? = null

    /** Tells it where its flag is by now. */
    fun moveTo(at: Vec, dt: Double) {
        val before = was ?: at
        was = at
        val vx = (at.x - before.x) / maxOf(dt, 1e-3)
        val vy = (at.y - before.y) / maxOf(dt, 1e-3)
        if (hypot(vx, vy) > 40.0) update(dt, 0.0, 0.0) else update(dt, vx, vy)  // it was put back
    }

    fun update(dt: Double, vx: Double, vy: Double) {
        val speed = min(9.0, hypot(vx, vy))
        pace += (speed - pace) * (1.0 - exp(-4.0 * dt))
        val want = if (speed > TRAIL) Math.toDegrees(atan2(-vy, -vx)) else heading
        heading += ((want - heading + 180.0).mod(360.0) - 180.0) * (1.0 - exp(-5.0 * dt))
        phase += dt * (3.0 + 1.1 * pace)
    }

    /** Returns how much each strip of cloth turns against the one before it, in degrees. */
    fun bends(): List<Double> {
        val swing = 5.0 + 0.35 * pace
        return List(STRIPS) { swing * (0.6 + 0.8 * it / STRIPS) * sin(phase - 0.62 * it) }
    }

    companion object {
        const val STRIPS = 14
        const val TRAIL = 1.5  // metres a second from which the cloth streams behind
    }
}
