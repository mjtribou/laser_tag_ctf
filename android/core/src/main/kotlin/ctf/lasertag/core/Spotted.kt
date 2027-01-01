package ctf.lasertag.core

// Robots that fade away once they are out, and marks for enemies whom your teammates see but you
// do not. The desktop client has the same in render/spotted.py.

/** Knows how well those who are out can still be seen. */
class Fading {
    private val there = HashSet<Int>()  // who has been seen in one piece
    private val out = HashMap<Int, Double>()  // since when they are not

    /** Returns how much there is to see of someone, from 0 to 1. Whoever was out before we came is gone already. */
    fun share(pid: Int, alive: Boolean, now: Double): Double {
        if (alive) {
            there.add(pid)
            out.remove(pid)
            return 1.0
        }
        val since = out.getOrPut(pid) { if (there.remove(pid)) now else Double.NEGATIVE_INFINITY }
        return ((GONE - (now - since)) / (GONE - WHOLE)).coerceIn(0.0, 1.0)
    }

    /** Forgets everyone but these. */
    fun keep(pids: Set<Int>) {
        there.retainAll(pids)
        out.keys.retainAll(pids)
    }

    companion object {
        /** Seconds after which someone who is out cannot be seen any more, and until when they can be seen well. */
        const val GONE = 1.5
        const val WHOLE = 0.7
    }
}

/** Where to mark an enemy, and how strongly: less, the longer ago they were seen there. */
class Spotted(val pid: Int, val at: Vec, val strength: Double) {
    companion object {
        private const val FRESH = 0.25  // seconds since an enemy was seen, up to which they are where they are now
        const val FAINTEST = 0.2
        private const val THICK = 1.0  // metres of smoke that nobody sees through

        /** Returns those whom the [team] sees or just did, but whom you do not see from [eye]. [shown] is where robots are on the screen. */
        fun of(s: Snapshot, shown: List<ShownPlayer>, team: Int, eye: Vec, blocks: Blocks): List<Spotted> {
            if (s.seen.isEmpty() || s.rounds != null && s.rounds.phase != "live") return emptyList()
            return s.seen.mapNotNull { seen ->
                val p = s.player(seen.pid)
                if (seen.z == null || p == null || !p.alive || p.team == team || seen.age >= MiniMap.FADES) return@mapNotNull null
                val fresh = seen.age < FRESH
                val at = (if (fresh) shown.firstOrNull { it.state.pid == seen.pid }?.at else null) ?: Vec(seen.x, seen.y, seen.z)
                if (fresh && inSight(eye, at, blocks, s.smoke)) null  // you can see for yourself
                else Spotted(seen.pid, at, (1.0 - seen.age / MiniMap.FADES).coerceAtLeast(FAINTEST))
            }
        }

        private fun inSight(eye: Vec, at: Vec, blocks: Blocks, smoke: List<Cloud>): Boolean {
            val way = at - eye
            val far = way.length()
            if (far < 0.1) return true
            return Shooting.distanceToWall(blocks, eye, way * (1.0 / far), far) == null && smoke.sumOf { smokeBetween(eye, way * (1.0 / far), far, it.at, it.radius) } < THICK
        }

        /** How many metres of the way from [from] are within a ball. */
        private fun smokeBetween(from: Vec, way: Vec, far: Double, middle: Vec, radius: Double): Double {
            val to = middle - from
            val nearest = to.x * way.x + to.y * way.y + to.z * way.z
            val off = to.x * to.x + to.y * to.y + to.z * to.z - nearest * nearest
            if (off >= radius * radius) return 0.0
            val half = Math.sqrt(radius * radius - off)
            return (minOf(far, nearest + half) - maxOf(0.0, nearest - half)).coerceAtLeast(0.0)
        }
    }
}
