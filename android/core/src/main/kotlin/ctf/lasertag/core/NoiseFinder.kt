package ctf.lasertag.core

import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

private const val STALE = 2.0  // seconds

/** How fast one robot moves, and whether it falls, from where it was in each update. */
private class Wheels {
    private var at: Vec? = null
    var speed = 0.0
        private set
    private var fall = 0.0  // the fastest it has fallen since it left the floor

    /** Takes the next place. Returns how fast it hit the floor, or 0. */
    fun move(to: Vec, dt: Double): Double {
        val before = at
        at = to
        if (before == null || dt <= 0.0 || (to - before).length() > TELEPORT_DISTANCE) { fall = 0.0; return 0.0 }
        val now = hypot(to.x - before.x, to.y - before.y) / dt
        speed += (now - speed) * (1.0 - exp(-dt / 0.08))
        val up = (to.z - before.z) / dt
        if (up < -1.0) { fall = max(fall, -up); return 0.0 }
        val fell = fall
        fall = 0.0
        return if (up < 1.5 && fell >= Noises.QUIETEST_FALL) fell else 0.0  // going up, it was a launch pad
    }
}

/**
 * Works out what was to be heard from the updates that the server sends anyway, in the same way as
 * game/noise_finder.py. Give it every update once, in order.
 */
class NoiseFinder(private val blocks: Blocks, private val capturePoints: List<Vec>, private val runSpeed: Double, private val me: Int? = null, private val team: Int? = null) {
    /** Where a living robot is, and how loud it rolls. */
    class Motor(val at: Vec, val much: Double)
    val motors = HashMap<Int, Motor>()

    private class Flying(val at: Vec, val speed: Vec?, val bounced: Double)
    private class Own(val kind: String, val at: Vec, val time: Double)

    private var time: Double? = null
    private var beam = 0.0
    private val told = HashMap<Any, Double>()  // what was heard already, and when
    private var wheels = HashMap<Int, Wheels>()
    private val reloading = HashSet<Int>()
    private var grenades = HashMap<Int, Flying>()
    private var gadgets = HashSet<Pair<String, Int>>()  // the smoke and the sensors that were there last time
    private var count: Pair<String, Int>? = null
    private var beat: Triple<Int, Int, Int>? = null
    private val own = ArrayList<Own>()

    /** Leaves out a noise of your own that you have heard already, once the server tells of it. */
    fun already(kind: String, at: Vec) { own.add(Own(kind, at, time ?: 0.0)) }

    /** Returns the noises of the time between the last update and this one. */
    fun hear(s: Snapshot): List<Noise> {
        val now = s.time
        val before = time
        val dt = if (before == null) 0.0 else now - before
        if (before != null && dt <= 0.0) return emptyList()
        time = now
        own.removeAll { now - it.time >= STALE }
        val out = ArrayList<Noise>()
        shots(s, out)
        robots(s, dt, out)
        thrown(s, now, dt, out)
        for (e in s.effects) if ((e.kind == "launch" || e.kind == "portal") && !mine(e.kind, e.at)) out.add(Noise(e.kind, e.at))
        feeds(s, now, out)
        round(s.rounds, out)
        told.values.removeAll { now - it >= 30.0 }
        return if (before == null) emptyList() else out  // the first one also tells of what was before you came
    }

    private fun new(now: Double, what: Any) = told.put(what, now) == null

    private fun mine(kind: String, at: Vec): Boolean {
        val i = own.indexOfFirst { it.kind == kind && (it.at - at).length() < SAME_PLACE }
        if (i >= 0) own.removeAt(i)
        return i >= 0
    }

    private fun shots(s: Snapshot, out: MutableList<Noise>) {
        val already = beam
        for (b in s.beams.filter { it.time > already && it.pellet == 0 }.sortedBy { it.time }) {
            beam = b.time
            if (b.owner != null && b.owner == me) continue  // heard when you fired
            out.add(Noise(b.blaster.noise, b.from, 1.0, b.owner))
            if (b.hit) out.add(struck(b.from, b.to, null, s.players))
        }
    }

    /** Returns the noise at the far end of a shot that hit something: a wall, or else a robot. */
    fun struck(from: Vec, to: Vec, victim: Int?, players: List<PlayerState> = emptyList()): Noise {
        val far = max(1e-6, (to - from).length())
        val way = (to - from) * (1.0 / far)
        fun cell(v: Double, w: Double) = floor((v + 0.02 * w) / blocks.cube).toInt()
        if (victim == null && blocks.solid(cell(to.x, way.x), cell(to.y, way.y), cell(to.z, way.z))) return Noise("wall_hit", to)
        val who = victim ?: players.minWithOrNull(compareBy({ (it.at - to).length() }, { it.pid }))?.pid
        // You hear which side it came from.
        return Noise("robot_hit", if (who != null && who == me) to - way * min(2.0, far) else to, 1.0, who)
    }

    private fun robots(s: Snapshot, dt: Double, out: MutableList<Noise>) {
        motors.clear()
        val now = HashMap<Int, Wheels>()
        for (p in s.players) {
            if (p.pid == me || !p.alive) continue
            val mine = wheels[p.pid] ?: Wheels()
            now[p.pid] = mine
            val fell = mine.move(p.at, dt)
            if (fell > 0.0) out.add(Noise("landing", p.at, Noises.landing(fell), p.pid))
            motors[p.pid] = Motor(p.at, Noises.rolling(mine.speed, runSpeed, p.crouching))
            if (p.reload > 0.0) { if (reloading.add(p.pid)) out.add(Noise("reload", p.at, 1.0, p.pid)) } else reloading.remove(p.pid)
        }
        wheels = now
    }

    private fun thrown(s: Snapshot, now: Double, dt: Double, out: MutableList<Noise>) {
        val flying = HashMap<Int, Flying>()
        for (g in s.grenades) {
            val was = grenades[g.id]
            if (was == null) {
                if (!mine("throw", g.at)) out.add(Noise("throw", g.at))
                flying[g.id] = Flying(g.at, null, now)
                continue
            }
            val going = (g.at - was.at) * (1.0 / max(1e-3, dt))
            var bounced = was.bounced
            if (was.speed != null) {
                val hard = (going - was.speed + Vec(0.0, 0.0, GRAVITY * dt)).length()
                if (hard >= SOFTEST_BOUNCE && now - bounced >= BOUNCE_GAP) {
                    out.add(Noise("bounce", g.at, min(1.0, hard / HARDEST_BOUNCE)))
                    bounced = now
                }
            }
            flying[g.id] = Flying(g.at, going, bounced)
        }
        grenades = flying
        for (e in s.explosions) if (e.id == null || new(now, "blast" to e.id)) out.add(Noise("blast", e.at))
        val there = s.smoke.map { Triple("smoke", it.id, it.at) } + s.sensors.map { Triple("sensor", it.id, it.at) }
        for ((kind, id, at) in there) if (kind to id !in gadgets) out.add(Noise(kind, at))
        gadgets = there.mapTo(HashSet()) { it.first to it.second }
    }

    private fun feeds(s: Snapshot, now: Double, out: MutableList<Noise>) {
        for (t in s.tags) {
            if (!new(now, Triple("out", t.time, t.victim))) continue
            s.player(t.victim)?.let { out.add(Noise("out", it.at, 1.0, t.victim)) }
            if (t.attacker != null && t.attacker == me && t.victim != me) out.add(Noise("tagged", null, 1.0, t.victim))
        }
        for (n in s.news) {
            if (!new(now, listOf("news", n.time, n.event, n.actor))) continue
            val actor = s.player(n.actor)
            when (n.event) {
                "pickup" -> if (actor != null) out.add(Noise("flag_taken", actor.at, 1.0, n.actor))
                "drop" -> if (actor != null) out.add(Noise("flag_dropped", actor.at, 1.0, n.actor))
                "round_start" -> out.add(Noise("round_start"))
                "match_start" -> if (s.rounds == null) out.add(Noise("round_start"))
                "round_draw" -> out.add(Noise("round_drawn"))
                "round_win", "capture" -> {
                    val by = if (n.event == "round_win") n.team else actor?.team
                    out.add(Noise(if (team == null || by == team) "round_won" else "round_lost"))
                }
            }
        }
    }

    /** Counts down to the start and the end of a round, and beats time while someone captures. */
    private fun round(r: Rounds?, out: MutableList<Noise>) {
        val now = if (r != null && (r.phase == "ready" || r.phase == "live" && r.seconds <= LAST_SECONDS)) r.phase to ceil(r.seconds).toInt() else null
        if (now != null && now != count && now.second > 0) out.add(Noise("countdown"))
        count = now
        val capture = r?.capture?.takeIf { r.phase == "live" }
        if (capture == null) { beat = null; return }
        val whole = max(0.1, capture.of); val point = capture.point ?: 0
        val held = whole - capture.seconds
        val new = Triple(capture.team, point, (held / CAPTURE_BEAT).toInt())
        if (new != beat && point < capturePoints.size) {
            out.add(Noise("capturing", capturePoints[point] + Vec(0.0, 0.0, 1.0), 0.5 + 0.5 * min(1.0, held / whole)))
        }
        beat = new
    }

    private companion object {
        const val GRAVITY = 9.81
        const val HARDEST_BOUNCE = 12.0
        const val SOFTEST_BOUNCE = 2.0
        const val BOUNCE_GAP = 0.12
        const val CAPTURE_BEAT = 0.5
        const val LAST_SECONDS = 5
        const val SAME_PLACE = 4.0
    }
}

/** What you do yourself, from where your own game has you, so that you hear it at once. */
class OwnNoises(private val runSpeed: Double, private val jumpSpeed: Double) {
    private var was: Vec? = null
    private var went = Vec.ZERO
    var motor = 0.0
        private set

    /** You are out, or have yet to come back. */
    fun stop() { was = null; motor = 0.0 }

    /** Takes where you are now, and returns what noise it made to get there. */
    fun move(at: Vec, speed: Vec, crouching: Boolean): List<Noise> {
        val before = was; val beforeSpeed = went
        was = at; went = speed
        motor = Noises.rolling(speed.flat(), runSpeed, crouching)
        return when {
            before == null -> emptyList()
            (at - before).length() > TELEPORT_DISTANCE -> listOf(Noise("portal", before), Noise("portal", at))
            speed.z > jumpSpeed + 1.0 && speed.z > beforeSpeed.z + 1.0 -> listOf(Noise("launch", at))
            beforeSpeed.z < -Noises.QUIETEST_FALL && speed.z > -1.0 -> listOf(Noise("landing", at, Noises.landing(-beforeSpeed.z)))
            else -> emptyList()
        }
    }
}
