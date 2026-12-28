package ctf.lasertag.core

import kotlin.math.max
import kotlin.math.min

private const val BEHIND = 4.0  // metres from the player watched
private const val ABOVE = 1.0
private const val SOON = 1.2  // seconds to see what happened to you first

/** Watching teammates while you are out of a round. Matches render/watching.py. */
class Watching {
    var pid: Int? = null
        private set
    private var outSince: Double? = null
    private var pressed = false

    /** Decides who to watch, if anyone. A new press moves on to the next one. */
    fun update(now: Double, me: PlayerState, players: List<PlayerState>, pressedNow: Boolean) {
        val clicked = pressedNow && !pressed
        pressed = pressedNow
        if (me.alive) { stop(); return }
        val since = outSince ?: now.also { outSince = it }
        if (now - since < SOON) return
        val mates = players.filter { it.team == me.team && it.alive && it.pid != me.pid }.map { it.pid }.sorted()
        val watched = pid
        if (mates.isEmpty()) pid = null
        else if (watched !in mates || clicked) pid = mates.firstOrNull { watched != null && it > watched } ?: mates[0]
    }

    /** Moves on to the next one for a tap, which is over at once. */
    fun next(now: Double, me: PlayerState, players: List<PlayerState>) {
        val held = pressed
        pressed = false
        update(now, me, players, true)
        pressed = held
    }

    fun stop() { pid = null; outSince = null }

    companion object {
        /** Returns where to look over someone's shoulder from, this side of any wall. Angles are in degrees. */
        fun cameraBehind(at: Vec, yaw: Double, pitch: Double, blocks: Blocks): Vec =
            shoulder(at) + back(yaw, pitch) * roomBehind(at, yaw, pitch, blocks)

        /** Returns how far back the camera can go before it meets a wall. */
        fun roomBehind(at: Vec, yaw: Double, pitch: Double, blocks: Blocks): Double {
            val wall = Shooting.distanceToWall(blocks, shoulder(at), back(yaw, pitch), BEHIND + 0.3)
            return if (wall == null) BEHIND else max(0.0, min(BEHIND, wall - 0.3))
        }

        internal fun shoulder(at: Vec) = at + Vec(0.0, 0.0, ABOVE)
        internal fun back(yaw: Double, pitch: Double) = Vec.forward(Math.toRadians(yaw), Math.toRadians(pitch)) * -1.0
    }
}
