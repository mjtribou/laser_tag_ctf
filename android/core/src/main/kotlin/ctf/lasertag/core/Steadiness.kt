package ctf.lasertag.core

import kotlin.math.exp
import kotlin.math.max

/** Watches how well the connection does, to tell the player when it is not their own fault. */
class Steadiness {
    private var slow = 0.0  // how long answers take, evened out, in seconds
    private var badAt = Double.NEGATIVE_INFINITY
    private var shown = 0

    /** How long it takes, in milliseconds, or null while all is well. */
    var trouble: Int? = null
        private set

    /** Takes how long nothing has arrived, and how long the server's answers take now, in seconds. */
    fun update(now: Double, dt: Double, silent: Double, answer: Double) {
        slow += (answer - slow) * (1.0 - exp(-dt / EVEN_OUT))
        val late = max(if (silent > SILENT) silent else 0.0, if (slow > SLOW) slow else 0.0)
        if (late > 0.0) {
            // Few different numbers, as they are hard to read when they flicker.
            if (now - badAt > 0.4 || late * 1000 > shown + 200) shown = (late * 20).toInt() * 50
            badAt = now
        }
        trouble = shown.takeIf { now - badAt < FINE_AGAIN }
    }

    companion object {
        const val SILENT = 0.7
        const val SLOW = 0.4
        const val FINE_AGAIN = 2.0
        private const val EVEN_OUT = 1.5
    }
}
