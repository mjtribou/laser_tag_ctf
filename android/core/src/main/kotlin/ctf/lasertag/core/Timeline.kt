package ctf.lasertag.core

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

const val TELEPORT_DISTANCE = 3.0  // metres between two updates

/**
 * Decides which moment of the game to show, and blends between the updates around it.
 *
 * Others are shown a little in the past, so that there is nearly always an update on both sides
 * of the moment shown. How far depends on how evenly the updates arrive, which varies a lot on
 * mobile networks. The server is told the moment with every shot, and checks it against where
 * the others were then. [mostDelay] is how far in the past it may be, in seconds.
 */
class Timeline(private val mostDelay: Double = MOST_DELAY) {
    /** Two updates, and how far the moment shown is from the first to the second. */
    class Pair(val before: Snapshot, val after: Snapshot, val share: Double)

    private val snapshots = ArrayDeque<Snapshot>()
    private val offsets = ArrayDeque<DoubleArray>()  // when an update arrived, and its own time minus that
    private var shownBefore = Double.NEGATIVE_INFINITY  // updates up to here have been handed out by passed()

    /** The server's clock minus ours, less the shortest time an update took to get here lately. */
    private var offset = 0.0
    private var jitter = 0.0
    private var gap = GAP  // a little more than the time between updates, which is longer on a slow connection
    /** How much later than the quickest ones the newest update got here, in seconds. */
    val late get() = offsets.lastOrNull()?.let { offset - it[1] } ?: 0.0

    /** The moment shown, by the server's clock. */
    var time = 0.0
        private set
    val latest: Snapshot? get() = snapshots.lastOrNull()
    val delay get() = (gap + jitter).coerceIn(LEAST_DELAY, mostDelay)

    fun add(s: Snapshot, arrived: Double) {
        if (snapshots.isNotEmpty() && s.time <= snapshots.last().time) return
        snapshots.addLast(s)
        val between = snapshots.zipWithNext { a, b -> b.time - a.time }.takeLast(30).sorted()
        gap = between.getOrNull(between.size * 9 / 10)?.takeIf { it > 0.05 }?.let { 1.1 * it } ?: GAP
        while (snapshots.size > 2 && s.time - snapshots[1].time > 1.0 + mostDelay && snapshots[1].time < time) snapshots.removeFirst()
        while (snapshots.size > 120) snapshots.removeFirst()

        offsets.addLast(doubleArrayOf(arrived, s.time - arrived))
        while (arrived - offsets.first()[0] > 8.0) offsets.removeFirst()
        offset = offsets.maxOf { it[1] }
        val lately = offsets.takeLast(60).map { offset - it[1] }.sorted()
        jitter = lately[(lately.size * 9) / 10]
    }

    /** Returns the server's clock at the time that an update arriving now would have been sent. */
    fun serverTime(now: Double) = now + offset

    fun advance(now: Double, dt: Double) {
        val newest = latest?.time ?: return
        val want = now + offset - delay
        val behind = want - time
        // Run a little faster or slower to get back to where it should be, or jump if that is far.
        time = if (abs(behind) > 0.5) want else time + dt * (1.0 + (2.0 * behind).coerceIn(-0.1, 0.1))
        time = min(time, newest)
    }

    fun pair(): Pair? {
        if (snapshots.isEmpty()) return null
        var i = snapshots.size - 1
        while (i > 0 && snapshots[i].time > time) i--
        val a = snapshots[i]
        val b = snapshots.getOrNull(i + 1)
        if (b == null || a.time > time) return Pair(a, a, 0.0)
        return Pair(a, b, ((time - a.time) / max(1e-6, b.time - a.time)).coerceIn(0.0, 1.0))
    }

    /** Returns the updates whose moment has come since this was last asked. */
    fun passed(): List<Snapshot> {
        val out = snapshots.filter { it.time > shownBefore && it.time <= time }
        if (out.isNotEmpty()) shownBefore = out.last().time
        return out
    }

    companion object {
        private const val GAP = 0.04  // seconds, just over the time between updates
        private const val LEAST_DELAY = 0.04
        const val MOST_DELAY = 0.25  // the server looks back half a second at most
    }
}

class ShownPlayer(val state: PlayerState, val at: Vec, val yaw: Double, val pitch: Double, val going: Vec)

fun Timeline.Pair.players(): List<ShownPlayer> {
    val out = ArrayList<ShownPlayer>(after.players.size)
    for (b in after.players) {
        val a = before.player(b.pid) ?: b
        if ((a.at - b.at).length() > TELEPORT_DISTANCE) out.add(ShownPlayer(b, b.at, b.yaw, b.pitch, Vec.ZERO))
        else out.add(ShownPlayer(b, a.at.mix(b.at, share), lerpDegrees(a.yaw, b.yaw, share), lerpDegrees(a.pitch, b.pitch, share), b.at - a.at))
    }
    return out
}

/**
 * Returns where living players appear, for shots. This has to match shown_between() in
 * game/rewind.py, which the server uses to work out what a shooter saw.
 */
fun Timeline.Pair.targets(): Map<Int, Vec> {
    val out = HashMap<Int, Vec>()
    for (pid in (before.players + after.players).mapTo(LinkedHashSet()) { it.pid }) {
        val a = before.player(pid) ?: after.player(pid)!!
        val b = after.player(pid) ?: a
        if (!a.alive || !b.alive) continue
        out[pid] = if ((a.at - b.at).length() > TELEPORT_DISTANCE) b.at else a.at.mix(b.at, share)
    }
    return out
}
