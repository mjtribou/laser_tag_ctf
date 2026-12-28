package ctf.lasertag.core

/**
 * Decides which robot to follow while you watch a match.
 *
 * By itself it looks for the action: whoever is capturing, else a flag carrier, else someone
 * who is shooting. It leaves a robot alone for a few seconds before it goes on to another.
 * Once you pick a robot, it stays with that one until it is out for good.
 */
class Director {
    var pid: Int? = null
        private set
    /** Whether to look for the action. */
    var auto = true
    private var since = Double.NEGATIVE_INFINITY  // when it began to follow this one
    private var outSince: Double? = null
    private val shotAt = HashMap<Int, Double>()

    fun shot(now: Double, by: Int) { shotAt[by] = now }

    /** Starts with someone in particular. */
    fun begin(now: Double, who: Int) = follow(now, who)

    /** Goes to the next robot, or the previous one if [step] is -1, over both teams. */
    fun pick(now: Double, s: Snapshot, step: Int) {
        auto = false
        follow(now, neighbour(s, step) ?: return)
    }

    fun update(now: Double, s: Snapshot, points: List<Vec>) {
        shotAt.values.removeAll { now - it > SHOOTING }
        val current = s.player(pid)
        if (current == null) {  // the first time, or they left
            follow(now, best(s, points) ?: return)
            return
        }
        if (!current.alive) {
            val out = outSince ?: now.also { outSince = it }
            // Stay to see what happened. Whoever you picked comes back by itself, except in rounds.
            if (now - out < LINGER || s.matchOver || (!auto && s.rounds == null)) return
            follow(now, (if (auto) best(s, points) else neighbour(s, 1)) ?: return)
            return
        }
        outSince = null
        if (!auto || now - since < STAY) return
        val other = best(s, points) ?: return
        if (worth(s.player(other)!!, s, points) > worth(current, s, points)) follow(now, other)
    }

    private fun follow(now: Double, who: Int) {
        if (who == pid) return
        pid = who
        since = now
        outSince = null
    }

    /** Returns whoever is alive and most worth watching. If several are, one of the same team as just now. */
    private fun best(s: Snapshot, points: List<Vec>): Int? {
        val team = s.player(pid)?.team
        return s.players.filter { it.alive }.sortedBy { it.pid }.maxWithOrNull(compareBy({ worth(it, s, points) }, { it.team == team }))?.pid
    }

    private fun worth(p: PlayerState, s: Snapshot, points: List<Vec>): Int = when {
        isCapturing(p, s, points) -> 3
        s.flags.any { it.carriedBy == p.pid } -> 2
        p.pid in shotAt -> 1
        else -> 0
    }

    private fun neighbour(s: Snapshot, step: Int): Int? {
        val all = s.players.sortedWith(compareBy({ it.team }, { it.pid }))
        val start = all.indexOfFirst { it.pid == pid }.let { if (it < 0 && step < 0) 0 else it }
        return (1..all.size).map { all[(start + step * it).mod(all.size)] }.firstOrNull { it.alive && it.pid != pid }?.pid
    }

    companion object {
        const val STAY = 5.0  // seconds with a robot before going on to a better one
        const val LINGER = 2.5  // seconds with a robot that was tagged out
        private const val SHOOTING = 2.0  // seconds that a shot counts for

        fun isCapturing(p: PlayerState, s: Snapshot, points: List<Vec>): Boolean {
            val capture = s.rounds?.capture ?: return false
            if (!p.alive || p.team != capture.team) return false
            val carriers = s.flags.mapNotNull { it.carriedBy }
            if (carriers.isNotEmpty() && p.pid !in carriers) return false
            return (capture.point?.let { listOfNotNull(points.getOrNull(it)) } ?: points).any { (it - p.at).flat() <= CAPTURE_POINT_RADIUS + 0.5 }
        }
    }
}
