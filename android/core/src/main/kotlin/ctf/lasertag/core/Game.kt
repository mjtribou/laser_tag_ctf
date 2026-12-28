package ctf.lasertag.core

import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

const val FLAG_CARRY_HEIGHT = 0.8

/** What the player is doing with their hands. Set by the screen, and read once a frame by the game. */
class Controls {
    @Volatile var strafe = 0.0
    @Volatile var forward = 0.0
    @Volatile var jump = false
    @Volatile var crouch = false
    @Volatile var fire = false
    @Volatile var grenade = false

    // Presses since last asked, so that a tap between two frames still counts.
    private val jumps = AtomicInteger()
    private val shots = AtomicInteger()
    private var turnYaw = 0.0
    private var turnPitch = 0.0

    fun pressJump() { jump = true; jumps.incrementAndGet() }
    fun pressFire() { fire = true; shots.incrementAndGet() }
    @Synchronized fun turn(yaw: Double, pitch: Double) { turnYaw += yaw; turnPitch += pitch }

    /** Keeps a tap for the next frame, as this one was too short to move in. */
    internal fun pressAgain() { jumps.incrementAndGet() }

    internal fun takeJump() = (jumps.getAndSet(0) > 0) || jump
    internal fun takeFire() = (shots.getAndSet(0) > 0) || fire
    @Synchronized internal fun takeTurn(): kotlin.Pair<Double, Double> = (turnYaw to turnPitch).also { turnYaw = 0.0; turnPitch = 0.0 }

    /** Lets go of everything. */
    fun release() {
        strafe = 0.0; forward = 0.0
        jump = false; crouch = false; fire = false; grenade = false
        jumps.set(0); shots.set(0)
    }
}

/** A shot to draw. [from] is null for your own, which start from your blaster. */
class Shot(val team: Int, val owner: Int?, val from: Vec?, val to: Vec, val hit: Boolean, val age: Double)

/**
 * The game as you see it: moves you, fires, and works out what to show. Call [update] once a
 * frame. Knows nothing about screens, so that it can be tested against a real server.
 */
class Game(private val session: Session, private val controls: Controls) {
    val arena get() = session.arena
    val rules get() = session.rules
    val pid get() = session.pid
    val team get() = session.team

    val timeline = Timeline()
    private val mover = PlayerMover(arena.blocks, rules)
    val predictor = Predictor(mover, ArenaFeatures(arena, mover.height))
    val watching = Watching()
    private val tagFeed = Feed(5, 5.0)
    private val newsFeed = Feed(4, 5.0)

    var yaw = 0.0
        private set
    var pitch = 0.0
        private set
    /** How far the shots have climbed above where you look, in degrees. */
    var climb = 0.0
        private set
    /** Where you are, and whether that is as a living player. */
    var me: Vec? = null
        private set
    var alive = false
        private set

    /** The updates being shown, or null before the first. */
    var view: Timeline.Pair? = null
        private set
    /** Everyone in them, with where they appear now. */
    var players: List<ShownPlayer> = emptyList()
        private set

    /** How many players you have tagged so far, and who tagged you last. */
    var hits = 0
        private set
    private var taggedBy: String? = null

    // What happened since the last frame, for the screen to show.
    val shots = ArrayList<Shot>()
    val explosions = ArrayList<Vec>()
    private val newExplosions = NewExplosions()
    val effects = ArrayList<Effect>()

    private var own: OwnState? = null
    private var lastShot = -1
    private var lastFired = 0.0
    private var recoil = 0.0  // kept in step with the server, for spread
    private var ammo = rules.magazine
    private var reloadUntil = 0.0  // by our clock
    private var grenadeSince: Double? = null
    private var hasGrenade = true
    private var nextGrenadeAt = 0.0  // by our clock
    private var newestBeam = 0.0
    private val beams = ArrayDeque<Beam>()  // received but not shown yet, oldest first
    private var lastSent = 0.0
    private var facedRound: Int? = null
    private var wasOut = true
    private var gap: Vec? = Vec.ZERO  // from where you were last shown to where the updates have you
    private var corrected = 0
    private var updates = 0
    private var correctionsBefore = 0

    /** True if the server keeps moving you to places that make no sense in this copy of the arena. */
    var arenaSeemsWrong = false
        private set

    fun update(now: Double, dt: Double) {
        shots.clear(); explosions.clear(); effects.clear()
        receive()
        timeline.advance(now, dt)
        val view = timeline.pair() ?: return
        this.view = view
        players = view.players()
        val newest = timeline.latest!!
        turn(newest)

        val strafe = tidy(controls.strafe); val forward = tidy(controls.forward)
        val jump = controls.takeJump(); val crouch = controls.crouch; val firing = controls.takeFire()
        val moves = predictor.advance(dt, strafe, forward, yaw, (if (jump) JUMP else 0) + (if (crouch) CROUCH else 0))
        if (jump && moves.isEmpty() && predictor.active) controls.pressAgain()

        findMe(dt)
        watching.update(now, view.after.player(pid) ?: newest.player(pid) ?: return, view.after.players, firing && newest.rounds != null)
        if (newest.rounds == null) watching.stop()

        val data = LinkedHashMap<String, Any?>()
        data["mx"] = strafe; data["mz"] = forward
        data["jump"] = jump; data["crouch"] = crouch; data["walk"] = false; data["interact"] = false
        data["yaw"] = tidy(yaw); data["pitch"] = tidy(pitch)
        data["moves"] = moves.map { it.toJson() }
        val fired = fire(now, dt, firing, strafe, forward, crouch, view, data)
        val threw = holdGrenade(now, data)
        if (moves.isNotEmpty() || fired || threw || now - lastSent > 0.05) {
            lastSent = now
            session.send(mapOf("type" to "input", "time" to timeline.serverTime(now), "data" to data))
        }
        showEvents(view)
        readFeeds(now)
    }

    // ---------- What the server says ----------
    private fun receive() {
        var latest: Snapshot? = null
        while (true) {
            val update = session.inbox.poll() ?: break
            val s = update.snapshot
            timeline.add(s, update.arrived)
            latest = s
            // Each shot is in a few updates, so take it once.
            val new = s.beams.filter { it.time > newestBeam }.sortedBy { it.time }
            if (new.isNotEmpty()) newestBeam = new.last().time
            beams.addAll(new)
        }
        if (latest == null) return
        own = latest.you
        val you = latest.you
        if (you == null) predictor.stop() else predictor.check(you)
        countCorrections()

        val state = latest.player(pid) ?: return
        ammo = if (you == null) state.shots else max(0, you.ammo - max(0, lastShot - you.lastShot))
        hasGrenade = state.grenades == null || state.grenades > 0
        nextGrenadeAt = if (state.grenadeIn > 0.0) latest.time + state.grenadeIn - timeline.serverTime(0.0) else 0.0
        // By our clock, this is when the server will be done or a little later.
        if (state.reload > 0.0) reloadUntil = latest.time + state.reload - timeline.serverTime(0.0)
    }

    /** Bumping into others is corrected now and then. Different walls are corrected all the time. */
    private fun countCorrections() {
        if (++updates < 90) return
        val recent = predictor.corrections - correctionsBefore
        corrected = if (recent > 45) corrected + 1 else 0
        arenaSeemsWrong = corrected >= 2
        correctionsBefore = predictor.corrections
        updates = 0
    }

    private fun turn(newest: Snapshot) {
        val (byYaw, byPitch) = controls.takeTurn()
        yaw = (yaw + byYaw).mod(360.0)
        pitch = (pitch + byPitch).coerceIn(-89.0, 89.0)
        val rounds = newest.rounds
        val out = newest.player(pid)?.alive != true
        // Look towards the enemy when a round is about to start, or on coming back.
        if ((rounds != null && rounds.phase == "ready" && rounds.round != facedRound) || (wasOut && !out)) {
            val ours = arena.base(team); val theirs = arena.base(1 - team)
            yaw = Math.toDegrees(atan2(ours.x - theirs.x, theirs.y - ours.y)).mod(360.0)
            pitch = 0.0
            if (rounds != null) facedRound = rounds.round
        }
        wasOut = out
    }

    private fun findMe(dt: Double) {
        if (predictor.active) {
            me = predictor.position()
            alive = true
            gap = null
            return
        }
        val shown = players.firstOrNull { it.state.pid == pid } ?: return
        // The updates are a little behind what was shown, so ease back to them.
        val left = gap ?: ((me ?: shown.at) - shown.at).let { if (it.length() < 5.0) it else Vec.ZERO }
        gap = left * exp(-8.0 * dt)
        me = shown.at + gap!!
        alive = shown.state.alive
    }

    // ---------- Shooting ----------
    private fun fire(
        now: Double, dt: Double, firing: Boolean, strafe: Double, forward: Double, crouch: Boolean,
        view: Timeline.Pair, data: MutableMap<String, Any?>,
    ): Boolean {
        recoil = Shooting.recoilAfterTime(rules, recoil, dt)
        val reloading = now < reloadUntil
        if (!reloading && ammo == 0 && own != null && lastShot <= own!!.lastShot) ammo = rules.magazine
        val shooting = firing && predictor.active && !reloading && ammo > 0
        if (!shooting) climb *= exp(-rules.get("recoil_decay_hz", 7.5) * dt)
        data["fire"] = false
        if (!shooting || now - lastFired < 1.0 / rules.fireRate) return false

        climb -= rules.get("recoil_per_shot_deg", 0.1)
        val aimPitch = tidy(pitch + climb)
        lastShot++
        data["fire"] = true
        data["fire_t"] = timeline.time
        data["pitch"] = aimPitch
        data["shot"] = lastShot
        val spread = Shooting.spreadDegrees(rules, strafe, forward, crouch, recoil)
        val direction = Shooting.direction(Math.toRadians(tidy(yaw)), Math.toRadians(aimPitch), spread, Shooting.chance(pid, lastShot))
        val targets = view.targets().filterKeys { it != pid && (session.friendlyFire || view.after.player(it)?.team != team) }
        val trace = Shooting.trace(arena.blocks, eye()!!, direction, rules.laserRange, targets, rules.radius, rules.height)
        shots.add(Shot(team, pid, null, trace.end, trace.hit, 0.0))
        recoil = Shooting.recoilAfterShot(rules, recoil)
        lastFired = now
        if (--ammo == 0) reloadUntil = now + rules.reloadSeconds
        return true
    }

    /** A grenade goes further the longer it is held. It is thrown on letting go. */
    private fun holdGrenade(now: Double, data: MutableMap<String, Any?>): Boolean {
        val since = grenadeSince
        if (!predictor.active || !hasGrenade) {
            grenadeSince = null
            return false
        }
        if (controls.grenade) {
            if (since == null) grenadeSince = now
            return false
        }
        grenadeSince = null
        // Even a tap throws it a little way.
        data["grenade"] = max(0.15, now - (since ?: return false))
        return true
    }

    fun eye(): Vec? = me?.let { it + Vec(0.0, 0.0, Shooting.EYE_HEIGHT * rules.height) }

    // ---------- What to show ----------
    private fun showEvents(view: Timeline.Pair) {
        while (beams.isNotEmpty() && beams.first().time <= timeline.time) {
            val b = beams.removeFirst()
            val age = timeline.time - b.time
            if (age > 0.5 || b.owner == pid) continue  // from before a long pause, or drawn when you fired
            shots.add(Shot(b.team, b.owner, b.from, b.to, b.hit, age))
        }
        for (s in timeline.passed()) {
            newExplosions.of(s.explosions).mapTo(explosions) { it.at }
            effects.addAll(s.effects)
        }
    }

    private fun readFeeds(now: Double) {
        val shown = view!!.after
        val teamOf = { who: Int? -> shown.player(who)?.team }
        for (t in shown.tags) tagFeed.add(now, listOf(t.time, t.attacker, t.victim)) {
            if (t.attacker == pid && t.victim != pid) hits++
            if (t.victim == pid) taggedBy = t.attackerName.takeIf { t.cause != "fall" }
            Words.tag(t, teamOf)
        }
        if (alive) taggedBy = null
        for (n in shown.news) newsFeed.add(now, listOf(n.time, n.actor, n.event)) { Words.news(n, arena.capturePoints.size, teamOf) }
    }

    fun hud(now: Double): HudState {
        val s = view?.after ?: return HudState(team = team, ammo = ammo, magazine = rules.magazine)
        val (banner, bannerTeam) = Words.banner(s, arena.capturePoints.size)
        val (timer, below, hurry) = Words.clock(s)
        val capture = s.rounds?.capture
        val watched = s.player(watching.pid)
        val left = reloadUntil - now
        return HudState(
            team = team, score = s.rounds?.wins ?: s.captures, timer = timer, hurry = hurry, below = below,
            banner = banner, bannerTeam = bannerTeam,
            capturing = capture?.let { (1.0 - it.seconds / max(0.1, it.of)).coerceIn(0.0, 1.0).toFloat() },
            hint = when {
                watched != null -> "Watching ${watched.name}. Fire for the next"
                !alive && taggedBy != null -> "Tagged by $taggedBy"
                !alive && s.rounds != null && s.rounds.phase == "live" -> "You are out until the next round"
                alive && s.flags.any { it.carriedBy == pid } -> when (arena.capturePoints.size) {
                    0 -> "You have the flag! Take it to your base"
                    1 -> "You have the flag! Take it to the capture point"
                    else -> "You have the flag! Take it to " + arena.capturePoints.indices.joinToString(" or ") { Words.point(it)!! }
                }
                arenaSeemsWrong -> "This app's copy of the arena may be out of date"
                else -> ""
            },
            alive = alive, ammo = ammo, magazine = rules.magazine,
            reloading = if (alive && left > 0.0) (1.0 - left / rules.reloadSeconds).coerceIn(0.0, 1.0).toFloat() else null,
            grenade = grenadeSince?.let { min(1.0, (now - it) / rules.grenadeCharge).toFloat() },
            hasGrenade = hasGrenade,
            grenadeIn = if (!hasGrenade && nextGrenadeAt > now) ceil(nextGrenadeAt - now).toInt() else null,
            tags = tagFeed.shown(now), news = newsFeed.shown(now),
            ping = s.player(pid)?.ping ?: 0,
        )
    }
}
