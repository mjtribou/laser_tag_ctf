package ctf.lasertag.core

import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

const val FLAG_CARRY_HEIGHT = 0.8
private const val OWN_HIT = 10.0  // metres

/** Which way you were looking at some [time], by the clock of [seconds]. Angles are in degrees. */
class Aim(val yaw: Double, val pitch: Double, val time: Double)

/** What the player is doing with their hands. Set by the screen, and read once a frame by the game. */
class Controls {
    @Volatile var strafe = 0.0
    @Volatile var forward = 0.0
    @Volatile var jump = false
    @Volatile var walk = false
    @Volatile var fire = false
    @Volatile var grenade = false
    /** Whether to watch teammates through their own eyes, rather than from behind them. */
    @Volatile var eyes = false
    /** What you would like to have. The server hands it out before the next round. */
    @Volatile var blaster = Blaster.PULSE
    @Volatile var gadget = Gadget.BLAST

    // Presses since last asked, so that a tap between two frames still counts.
    private val jumps = AtomicInteger()
    private val shots = AtomicInteger()
    private var turnYaw = 0.0
    private var turnPitch = 0.0
    private var facing = Aim(0.0, 0.0, 0.0)
    private val taps = ArrayDeque<Aim>()

    fun pressJump() { jump = true; jumps.incrementAndGet() }
    fun pressFire() { fire = true; shots.incrementAndGet() }
    @Synchronized fun turn(yaw: Double, pitch: Double) { turnYaw += yaw; turnPitch += pitch }

    /** Returns which way you look now, with the turns that the game has yet to make. */
    @Synchronized fun aim(time: Double) = turned(facing, time)
    /** Fires one shot that way, or goes on to the next teammate if you are out. */
    @Synchronized fun tap(aim: Aim) { if (taps.size < 10) taps.addLast(aim) }

    /** Makes the turns since last time, and returns which way you look then. */
    @Synchronized internal fun turnFrom(yaw: Double, pitch: Double): Aim {
        facing = turned(Aim(yaw, pitch, 0.0), 0.0)
        turnYaw = 0.0; turnPitch = 0.0
        return facing
    }
    @Synchronized internal fun face(yaw: Double, pitch: Double) { facing = Aim(yaw, pitch, 0.0) }
    private fun turned(from: Aim, time: Double) = Aim((from.yaw + turnYaw).mod(360.0), (from.pitch + turnPitch).coerceIn(-89.0, 89.0), time)

    @Synchronized internal fun takeTaps(): List<Aim> = taps.toList().also { taps.clear() }
    /** Keeps a tap for when the next shot is possible. */
    @Synchronized internal fun keepTap(aim: Aim) { taps.addFirst(aim) }

    /** Keeps a jump for the next frame, as this one was too short to move in. */
    internal fun pressAgain() { jumps.incrementAndGet() }

    internal fun takeJump() = (jumps.getAndSet(0) > 0) || jump
    internal fun takeFire() = (shots.getAndSet(0) > 0) || fire
    @Synchronized internal fun takeTurn(): kotlin.Pair<Double, Double> = (turnYaw to turnPitch).also { turnYaw = 0.0; turnPitch = 0.0 }

    /** Lets go of everything. */
    fun release() {
        strafe = 0.0; forward = 0.0
        jump = false; walk = false; fire = false; grenade = false
        jumps.set(0); shots.set(0)
        synchronized(this) { taps.clear() }
    }
}

/**
 * The game as you see it: moves you, fires, and works out what to show. Call [update] once a
 * frame. Knows nothing about screens, so that it can be tested against a real server.
 */
class Game(session: Session, private val controls: Controls) : Match(session) {
    val team get() = session.team

    private val mover = PlayerMover(arena.blocks, rules)
    val predictor = Predictor(mover, ArenaFeatures(arena, mover.height))
    val watching = Watching()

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
    override var alive = false
        private set

    /** How many players you have tagged so far, and who tagged you last. */
    var hits = 0
        private set
    private var taggedBy: String? = null

    private var own: OwnState? = null
    private val pulled = ArrayList<List<Any>>()  // not told to the server yet
    private var lastShot = -1
    private var lastFired = 0.0

    /** What was on the screen at some moment. */
    private class Seen(val at: Double, val time: Double, val view: Timeline.Pair, val eye: Vec)
    private val seen = ArrayDeque<Seen>()
    private var recoil = 0.0  // kept in step with the server, for spread
    var blaster = controls.blaster
        private set
    private var gadget = controls.gadget
    /** The rules for the blaster you have. */
    private val mine get() = rules.of(blaster)
    private var ammo = mine.magazine
    /** How far a shot fired now may stray, in degrees. */
    var spread = 0.0
        private set
    private var reloadUntil = 0.0  // by our clock
    private var grenadeSince: Double? = null
    private var hasGrenade = true
    private var nextGrenadeAt = 0.0  // by our clock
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

    private val ownNoises = OwnNoises(rules.runSpeed, rules.jumpSpeed)
    override val ownMotor get() = if (alive) ownNoises.motor else super.ownMotor

    override fun update(now: Double, dt: Double) {
        shots.clear(); explosions.clear(); effects.clear(); noises.clear()
        receive()
        timeline.advance(now, dt)
        watchConnection(now, dt, predictor.waitingFor)
        val view = timeline.pair() ?: return
        this.view = view
        players = view.players()
        val newest = timeline.latest!!
        film()
        val hands = !filming.on && !flying  // or else whatever you press is not for the game
        if (!hands) controls.takeTurn()
        if (filming.on) facedRound = null
        turn(newest)

        val strafe = if (hands) tidy(controls.strafe) else 0.0; val forward = if (hands) tidy(controls.forward) else 0.0
        val jump = controls.takeJump() && hands; val walk = controls.walk; val firing = controls.takeFire() && hands
        // An old one is from before the connection was lost.
        val taps = controls.takeTaps().filter { hands && now - it.time < 1.0 }
        val moves = predictor.advance(dt, strafe, forward, yaw, (if (jump) JUMP else 0) + (if (walk) WALK else 0))
        if (jump && moves.isEmpty() && predictor.active) controls.pressAgain()

        findMe(dt)
        fly()
        hearYourself(walk)
        val state = view.after.player(pid) ?: newest.player(pid) ?: return
        if (newest.rounds != null) for (tap in taps) watching.next(now, state, view.after.players)
        watching.update(now, state, view.after.players, firing && newest.rounds != null)
        if (newest.rounds == null) watching.stop()

        val data = LinkedHashMap<String, Any?>()
        data["mx"] = strafe; data["mz"] = forward
        data["jump"] = jump; data["crouch"] = false; data["walk"] = walk; data["interact"] = false
        data["yaw"] = tidy(yaw); data["pitch"] = tidy(pitch)
        data["blaster"] = controls.blaster.key; data["gadget"] = controls.gadget.key
        data["moves"] = moves.map { it.toJson() }
        remember(now, view)
        val fired = fire(now, dt, firing, taps, view, data)
        val threw = holdGrenade(now, data)
        if (moves.isNotEmpty() || fired || threw || now - lastSent > 0.05) {
            lastSent = now
            val message = linkedMapOf<String, Any?>("type" to "input", "time" to timeline.serverTime(now), "seen" to session.seen, "data" to data)
            if (pulled.isNotEmpty()) message["pulled"] = pulled.toList()
            pulled.clear()
            session.send(message)
        }
        followHints(now, dt)
        showEvents()
        readFeeds(now)
        if (alive) taggedBy = null
    }

    // ---------- What the server says ----------
    private fun receive() {
        val latest = takeUpdates() ?: return
        own = latest.you
        val you = latest.you
        if (you == null) predictor.stop() else predictor.check(you)
        notePulls()
        countCorrections()

        val state = latest.player(pid) ?: return
        blaster = state.blaster; gadget = state.gadget
        ammo = if (you == null) state.shots else max(0, you.ammo - max(0, lastShot - you.lastShot))
        feelHits(state)
        hasGrenade = state.grenades == null || state.grenades > 0
        nextGrenadeAt = if (state.grenadeIn > 0.0) latest.time + state.grenadeIn - timeline.serverTime(0.0) else 0.0
        // By our clock, this is when the server will be done or a little later.
        if (state.reload > 0.0) reloadUntil = latest.time + state.reload - timeline.serverTime(0.0)
    }

    private fun followHints(now: Double, dt: Double) {
        // Not a moment longer than you are in the round. After that, those of whom you watch.
        if (alive) follow(timeline.latest!!.hint, pid, me, now, dt) else followOther(watching.pid, now, dt)
    }

    /** Remembers when you were pulled back, to tell the server for its log. */
    private fun notePulls() {
        for (p in predictor.takePulls()) {
            val metres = Math.round(100 * p.metres) / 100.0
            pulled.add(listOf(metres, p.moves, Math.round(1000 * updateGap) / 1000.0))
            val at = predictor.position()
            session.note("Pulled back $metres m to (%.1f, %.1f, %.1f): ${p.moves} moves without an answer, ${ms(updateGap)} without updates before".format(java.util.Locale.ROOT, at.x, at.y, at.z))
        }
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
        val facing = controls.turnFrom(yaw, pitch)
        yaw = facing.yaw; pitch = facing.pitch
        val rounds = newest.rounds
        val out = newest.player(pid)?.alive != true
        // Look towards the enemy when a round is about to start, or on coming back.
        if ((rounds != null && rounds.phase == "ready" && rounds.round != facedRound) || (wasOut && !out)) {
            val ours = arena.base(team); val theirs = arena.base(1 - team)
            yaw = Math.toDegrees(atan2(ours.x - theirs.x, theirs.y - ours.y)).mod(360.0)
            pitch = 0.0
            controls.face(yaw, pitch)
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

    /** Your own noises come at once, and are left out when the server tells of them. */
    private fun hearYourself(quiet: Boolean) {
        val at = me
        if (at == null || !predictor.active) return ownNoises.stop()
        for (n in ownNoises.move(at, predictor.velocity(), quiet)) {
            // Coming out of a portal, the other end is already far away.
            noises.add(if ((n.at!! - at).length() < 1.0) n.copy(pid = pid) else n)
            if (n.kind != "landing") finder.already(n.kind, n.at)
        }
    }

    // ---------- Shooting ----------
    /** Before a round starts, some can walk already, but nobody can shoot. */
    private val waiting get() = timeline.latest?.rounds?.phase == "ready"

    private fun fire(
        now: Double, dt: Double, firing: Boolean, taps: List<Aim>,
        view: Timeline.Pair, data: MutableMap<String, Any?>,
    ): Boolean {
        val rules = mine
        recoil = Shooting.recoilAfterTime(rules, recoil, dt)
        spread = predictor.velocity().let { Shooting.spreadDegrees(rules, hypot(it.x, it.y), predictor.onGround, recoil) }
        val reloading = now < reloadUntil
        if (!reloading && ammo == 0 && own != null && lastShot <= own!!.lastShot) ammo = rules.magazine
        val shooting = (firing || taps.isNotEmpty()) && predictor.active && !waiting && !reloading && ammo > 0
        if (!shooting) climb *= exp(-rules.get("recoil_decay_hz", 7.5) * dt)
        data["fire"] = false
        if (!shooting) return false
        if (now - lastFired < 1.0 / rules.fireRate) {
            // Too soon after the last shot, so the latest tap waits.
            taps.lastOrNull()?.let(controls::keepTap)
            return false
        }
        if (taps.size > 1) controls.keepTap(taps.last())
        val tap = taps.firstOrNull()
        val shown = tap?.let { t -> seen.lastOrNull { it.at <= t.time } ?: seen.firstOrNull() }
        val aim = if (tap != null && shown != null) sameSpot(tap, shown) else Aim(yaw, pitch, now)

        climb -= rules.get("recoil_per_shot_deg", 0.1)
        val aimPitch = tidy((aim.pitch + climb).coerceIn(-90.0, 90.0))
        val aimYaw = tidy(aim.yaw)
        lastShot++
        data["fire"] = true
        data["fire_t"] = shown?.time ?: timeline.time
        data["yaw"] = aimYaw
        data["pitch"] = aimPitch
        data["shot"] = lastShot
        val pellets = (0 until rules.pellets).map { pellet ->
            val direction = Shooting.direction(Math.toRadians(aimYaw), Math.toRadians(aimPitch), spread, Shooting.chance(pid, lastShot, pellet))
            val trace = trace(eye()!!, direction, shown?.view ?: view)
            shots.add(Shot(team, pid, null, trace.end, trace.hit, 0.0, blaster, pellet))
            direction to trace
        }
        noises.add(Noise(blaster.noise, eye(), 1.0, pid))
        val (direction, trace) = pellets.firstOrNull { it.second.who != null } ?: pellets.first()  // one noise for all of them
        if (trace.hit) {
            // However far away a robot is, you hear that you hit it.
            val far = if (trace.who != null) min(OWN_HIT, (trace.end - eye()!!).length()) else null
            noises.add(finder.struck(eye()!!, if (far != null) eye()!! + direction * far else trace.end, trace.who))
        }
        recoil = Shooting.recoilAfterShot(rules, recoil)
        lastFired = now
        if (--ammo == 0) {
            reloadUntil = now + rules.reloadSeconds
            noises.add(Noise("reload", eye(), 1.0, pid))
        }
        return true
    }

    private fun trace(from: Vec, direction: Vec, view: Timeline.Pair): Shooting.Trace {
        val targets = view.targets().filterKeys { it != pid && (session.friendlyFire || view.after.player(it)?.team != team) }
        return Shooting.trace(arena.blocks, from, direction, rules.laserRange, targets, rules.radius, rules.height)
    }

    private fun remember(now: Double, view: Timeline.Pair) {
        eye()?.let { seen.addLast(Seen(now, timeline.time, view, it)) }
        while (seen.isNotEmpty() && now - seen.first().at > 1.0) seen.removeFirst()
    }

    /** Returns which way to shoot now to hit what was in the crosshair then, as you may have run on since. */
    private fun sameSpot(tap: Aim, then: Seen): Aim {
        val from = eye()!!
        val moved = (from - then.eye).length()
        if (moved < 0.01 || moved > 3.0) return tap  // stood still, or went through a portal
        val spot = trace(then.eye, Vec.forward(Math.toRadians(tap.yaw), Math.toRadians(tap.pitch)), then.view).end
        val d = spot - from
        // Right in front of a wall there is no telling where that is.
        if (d.length() < 2 * moved) return tap
        return Aim(Math.toDegrees(atan2(-d.x, d.y)).mod(360.0), Math.toDegrees(atan2(d.z, hypot(d.x, d.y))), tap.time)
    }

    /** A grenade goes further the longer it is held. It is thrown on letting go. */
    private fun holdGrenade(now: Double, data: MutableMap<String, Any?>): Boolean {
        val since = grenadeSince
        if (!predictor.active || waiting || !hasGrenade || filming.on || flying) {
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
        noises.add(Noise("throw", eye(), 1.0, pid))
        finder.already("throw", eye()!!)
        return true
    }

    fun eye(): Vec? = me?.let { it + Vec(0.0, 0.0, Shooting.EYE_HEIGHT * rules.height) }

    // ---------- What to show ----------
    override val followed get() = watching.pid
    override val inside get() = if (fromOutside) null else if (alive) pid else watching.pid.takeIf { controls.eyes }

    override val flying get() = alive && filming.show.let { it != null && it.kind == Show.Kind.YOU && filming.time < it.of }
    private var flight: kotlin.Pair<Camera, Double>? = null  // round your own robot, and how far from its eyes
    override val fromOutside get() = super.fromOutside || (flight?.second ?: 0.0) > Show.TOO_CLOSE
    override val picture get() = filming.camera ?: flight?.first ?: camera

    /** At the end of the introduction, flies round your own robot and into its eyes. */
    private fun fly() {
        val eye = eye()
        flight = if (!flying || eye == null) null else Show.flight(filming.time / maxOf(0.1, filming.show!!.of), Camera(eye, yaw, pitch), arena.blocks)
    }

    override val camera: Camera? get() {
        val watched = players.firstOrNull { it.state.pid == watching.pid }
        if (watched != null && inside == watched.state.pid) return eyesOf(watched)
        val eye = if (watched != null) Watching.cameraBehind(watched.at, yaw, pitch, arena.blocks) else eye()
        return eye?.let { Camera(it, yaw, pitch) }
    }

    private var landed: Int? = null
    private var health = 1.0
    private var mostHealth = 1
    /** How often you were hit without being out. */
    var hurt = 0
        private set

    private fun feelHits(me: PlayerState) {
        val before = landed
        if (me.landed != null && before != null && me.landed > before) hits += me.landed - before
        landed = me.landed
        if (me.alive && me.health < health) hurt++
        health = me.health; mostHealth = me.mostHealth
    }

    override fun tagged(t: Tag) {
        if (t.attacker == pid && t.victim != pid && landed == null) hits++  // or they are counted one by one
        if (t.victim == pid) taggedBy = t.attackerName.takeIf { t.cause != "fall" }
    }

    override fun hud(now: Double): HudState {
        val s = view?.after ?: return HudState(team = team, ammo = ammo, magazine = mine.magazine)
        val watched = s.player(watching.pid)
        val left = reloadUntil - now
        val orders = guide.line(now)
        return matchHud(now, s, team).copy(
            hint = when {
                watched != null -> "Watching ${watched.name}. Tap for the next"
                !alive && taggedBy != null -> "Tagged by $taggedBy"
                !alive && s.rounds != null && s.rounds.phase == "live" -> "You are out until the next round"
                orders?.icon == Hint.Icon.POINT -> ""  // the commander says the same
                alive && s.flags.any { it.carriedBy == pid } -> when (arena.capturePoints.size) {
                    0 -> "You have the flag! Take it to your base"
                    1 -> "You have the flag! Take it to the capture point"
                    else -> "You have the flag! Take it to " + arena.capturePoints.indices.joinToString(" or ") { Words.point(it)!! }
                }
                arenaSeemsWrong -> "This app's copy of the arena may be out of date"
                else -> ""
            },
            orders = orders, alive = alive, health = health, mostHealth = mostHealth, ammo = ammo, magazine = mine.magazine,
            blaster = blaster.takeIf { rules.severalBlasters }, wanted = controls.blaster.takeIf { rules.severalBlasters },
            taken = rules.severalBlasters && alive && s.rounds?.phase == "ready" && blaster != controls.blaster,
            gadget = gadget.takeIf { rules.severalGadgets }, wantedGadget = controls.gadget.takeIf { rules.severalGadgets },
            choosing = rules.severalBlasters && s.rounds != null && s.rounds.phase != "live",
            throughEyes = if (watched != null) controls.eyes else null,
            mayChoose = rules.severalBlasters && (!alive || s.rounds != null && s.rounds.phase != "live"),
            reloading = if (alive && left > 0.0) (1.0 - left / mine.reloadSeconds).coerceIn(0.0, 1.0).toFloat() else null,
            grenade = grenadeSince?.let { min(1.0, (now - it) / rules.grenadeCharge).toFloat() },
            hasGrenade = hasGrenade,
            grenadeIn = if (!hasGrenade && nextGrenadeAt > now) ceil(nextGrenadeAt - now).toInt() else null,
            ping = s.player(pid)?.ping ?: 0,
            map = map(s, team, if (alive) pid else watching.pid, me.takeIf { alive }),
        )
    }
}
