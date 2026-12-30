package ctf.lasertag.core

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.min

const val MOVE_HZ = 60.0
const val MOVE_DT = 1.0 / MOVE_HZ
const val JUMP = 1
const val WALK = 2
const val CROUCH = 4

/** One sixtieth of a second of movement. Yaw is in degrees; keys are JUMP, WALK and CROUCH added together. */
class Move(val number: Int, val strafe: Double, val forward: Double, val yaw: Double, val keys: Int) {
    fun toJson(): List<Any> = listOf(number, strafe, forward, yaw, keys)
}

fun carryOut(move: Move, mover: PlayerMover, features: ArenaFeatures, at: MoverState) {
    mover.step(
        at, move.strafe, move.forward, Math.toRadians(move.yaw), MOVE_DT,
        jump = move.keys and JUMP != 0, walk = move.keys and WALK != 0, crouch = move.keys and CROUCH != 0,
    )
    features.apply(at)
}

/** Rounds so that both sides work with exactly the same numbers, without sending long ones. */
fun tidy(value: Double): Double = Math.round(value * 1000.0) / 1000.0

/**
 * Moves you at once, and agrees with the server afterwards. The counterpart of Predictor in
 * game/prediction.py.
 */
class Predictor(private val mover: PlayerMover, private val features: ArenaFeatures) {
    private class Done(val move: Move, val led: MoverState)

    private var now: MoverState? = null
    private var before = MoverState()
    private var answered = MoverState()  // after the last move the server has done
    private val waiting = ArrayDeque<Done>()  // moves, and where each one led
    private var time = 0.0
    private var off = Vec.ZERO  // difference still being blended away
    private var next = 0
    var corrections = 0
        private set

    /** Corrections that you would notice: how many metres, and how many moves had no answer yet. */
    class Pull(val metres: Double, val moves: Int)
    private val pulls = ArrayList<Pull>()
    private var left: Vec? = null  // where you were when the server took too long to answer

    fun takePulls(): List<Pull> = pulls.toList().also { pulls.clear() }

    /** How long the oldest move without an answer has been waiting for one, in seconds. */
    val waitingFor get() = MOVE_DT * (if (left != null) MOST_WAITING else waiting.size)

    val active get() = now != null

    /** Stops predicting until the server next says where the player is. */
    fun stop() {
        now = null
        before = MoverState(); answered = before
        waiting.clear()
        time = 0.0
        off = Vec.ZERO
        left = null
    }

    /** Moves on by [dt] seconds. Returns the moves to send to the server. */
    fun advance(dt: Double, strafe: Double, forward: Double, yaw: Double, keys: Int): List<Move> {
        if (now == null) return emptyList()
        off *= exp(-BLEND * dt)
        time += min(dt, 0.25)
        if (time < MOVE_DT) return emptyList()
        val moves = ArrayList<Move>(2)
        while (time >= MOVE_DT) {
            time -= MOVE_DT
            val move = Move(next++, strafe, forward, tidy(yaw), keys)
            carryOut(move)
            moves.add(move)
        }
        if (waiting.size > MOST_WAITING) {
            val at = now!!.spot
            stop()
            left = at
        }
        return moves
    }

    private fun carryOut(move: Move) {
        before = now!!
        val after = before.copy()
        carryOut(move, mover, features, after)
        now = after
        waiting.addLast(Done(move, after))
    }

    /** Compares with where the server has the player, and corrects the prediction if it differs. */
    fun check(server: OwnState) {
        val truth = server.at.copy()
        val shown = now
        if (shown == null) {
            now = truth; before = truth; answered = truth
            left?.let { notePull((it - truth.spot).length(), MOST_WAITING) }
            left = null
            return
        }
        var guess = answered
        while (waiting.isNotEmpty() && waiting.first().move.number <= server.done) guess = waiting.removeFirst().led
        answered = truth
        if (agree(guess, truth)) return

        corrections++
        val redo = waiting.map { it.move }
        waiting.clear()
        now = truth; before = truth
        for (move in redo) carryOut(move)
        notePull((shown.spot - now!!.spot).length(), redo.size)
        off += shown.spot - now!!.spot
        if (off.length() >= SNAP) off = Vec.ZERO
    }

    private fun notePull(metres: Double, moves: Int) {
        if (metres >= NOTICED && pulls.size < 20) pulls.add(Pull(metres, moves))
    }

    private fun agree(a: MoverState, b: MoverState) =
        a.onGround == b.onGround && a.warped == b.warped &&
            abs(a.x - b.x) < SAME && abs(a.y - b.y) < SAME && abs(a.z - b.z) < SAME &&
            abs(a.vx - b.vx) < SAME && abs(a.vy - b.vy) < SAME && abs(a.vz - b.vz) < SAME

    val onGround get() = now?.onGround ?: true
    fun velocity(): Vec = now?.let { Vec(it.vx, it.vy, it.vz) } ?: Vec.ZERO

    /** Returns where to show the player: between the last two moves, so it looks smooth. */
    fun position(): Vec {
        val a = before.spot; val b = (now ?: before).spot
        val share = if ((b - a).length() < 1.0) time / MOVE_DT else 1.0  // do not glide through a portal
        return a.mix(b, share) + off
    }

    /** Returns exactly where the last move led, for tests. */
    fun state(): MoverState? = now?.copy()

    companion object {
        const val SAME = 1e-4  // metres, or metres a second
        const val NOTICED = 0.2  // metres
        const val SNAP = 2.0  // metres; anything further off is shown at once
        const val BLEND = 12.0  // how fast a difference fades, per second
        const val MOST_WAITING = 120  // moves; give up on a server that has not answered for this long
    }
}
