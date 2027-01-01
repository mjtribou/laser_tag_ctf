package ctf.lasertag.core

/** Ways to look at a match. */
enum class Way {
    FOLLOW, EYES, ABOVE, FREE;

    /** Whether it is about one robot, from behind it or through its eyes. */
    val ofRobot get() = this == FOLLOW || this == EYES
}

/** What someone who watches wants to see. Set by the screen, and kept when the connection is lost. */
class WatchControls {
    @Volatile var way = Way.FOLLOW
        private set
    /** Whether the camera looks for the action by itself. */
    @Volatile var auto = true
        internal set
    /** Up or down, from -1 to 1, while flying. */
    @Volatile var lift = 0.0

    /** Whom you picked, by name, as robots get new numbers when the server restarts. */
    internal var picked: String? = null

    private var steps = 0
    private class Move(val right: Double, val up: Double, val grow: Double, val atRight: Double, val atUp: Double)
    private val moves = ArrayDeque<Move>()

    fun nextWay() { way = Way.entries[(way.ordinal + 1) % Way.entries.size] }
    fun toggleAuto() { auto = !auto }
    /** Goes to the next robot, or the previous one with -1. */
    @Synchronized fun pick(step: Int) { steps += step }
    /** Moves the view from above. See [AboveView.move]. */
    @Synchronized fun move(right: Double, up: Double, grow: Double, atRight: Double, atUp: Double) {
        if (moves.size < 200) moves.add(Move(right, up, grow, atRight, atUp))
    }

    @Synchronized internal fun takeSteps() = steps.also { steps = 0 }
    @Synchronized internal fun takeMoves(view: AboveView?) {
        for (m in moves) view?.move(m.right, m.up, m.grow, m.atRight, m.atUp)
        moves.clear()
    }
}

/** What to write about whom you watch. */
data class WatchHud(
    val way: Way, val auto: Boolean, val name: String = "", val team: Int = NEUTRAL,
    /** What there is to say about them, and whether they have a flag. */
    val note: String = "", val carries: Boolean = false, val alive: Boolean = true,
    val rating: Rating? = null,
)

/** A match that you only watch. Nothing is predicted: everything is where the server's updates have it. */
class Spectator(session: Session, private val controls: Controls, private val watch: WatchControls) : Match(session, Timeline(mostDelay = 1.5)) {
    val director = Director()
    private val follow = FollowView()
    val above = AboveView(arena)
    private val free = FreeView(arena)
    private var way: Way? = null
    private var taggedBy = HashMap<Int, String>()

    /** How wide the picture is for a height of 1. Set by the screen. */
    var aspect = 16.0 / 9

    override var camera: Camera? = null
        private set
    val fromAbove get() = way == Way.ABOVE && !filming.on
    override val listener get() = if (fromAbove) above.listener() else picture
    override val followed get() = director.pid.takeIf { way?.ofRobot == true }
    // Those who are out see nothing, so then it is shown from behind until you go on to another.
    override val inside get() = director.pid.takeIf { !filming.on && way == Way.EYES && players.any { p -> p.state.pid == it && p.state.alive } }

    override fun update(now: Double, dt: Double) {
        shots.clear(); explosions.clear(); effects.clear(); noises.clear()
        takeUpdates()
        timeline.advance(now, dt)
        watchConnection(now, dt, timeline.late)
        val view = timeline.pair() ?: return
        val first = this.view == null
        this.view = view
        players = view.players()
        film()
        showEvents()
        readFeeds(now)

        val s = view.after
        for (shot in shots) shot.owner?.let { director.shot(now, it) }
        choose(now, s, first)
        look(now, dt)
        followOther(followed, now, dt)
    }

    private fun choose(now: Double, s: Snapshot, first: Boolean) {
        director.auto = watch.auto
        if (first && !watch.auto) s.players.firstOrNull { it.name == watch.picked }?.let { director.begin(now, it.pid) }
        val steps = watch.takeSteps()
        if (steps != 0) {
            repeat(minOf(Math.abs(steps), s.players.size)) { director.pick(now, s, if (steps > 0) 1 else -1) }
            watch.auto = false
        }
        director.update(now, s, arena.capturePoints)
        if (!watch.auto) watch.picked = s.player(director.pid)?.name ?: watch.picked
    }

    private fun look(now: Double, dt: Double) {
        val (yaw, pitch) = controls.takeTurn().let { if (filming.on) 0.0 to 0.0 else it }
        val new = watch.way
        if (new == Way.FREE && way != Way.FREE) {
            // Start from where you were, or from the edge when that was high up in the sky.
            free.begin(camera.takeIf { way?.ofRobot == true })
        }
        way = new
        watch.takeMoves(above.takeIf { new == Way.ABOVE })
        camera = when (new) {
            Way.FOLLOW, Way.EYES -> players.firstOrNull { it.state.pid == director.pid }?.let {
                // Keep the view from behind up to date, for when this one is out.
                val still = inside != null
                val behind = follow.camera(now, dt, it, if (still) 0.0 else yaw, if (still) 0.0 else pitch, arena.blocks)
                if (still) eyesOf(it) else behind
            } ?: camera ?: above.camera(aspect)
            Way.ABOVE -> above.camera(aspect)
            Way.FREE -> free.camera(dt, controls.strafe, controls.forward, watch.lift, yaw, pitch)
        }
    }

    override fun tagged(t: Tag) {
        t.victim?.let { taggedBy[it] = if (t.cause == "fall") "" else t.attackerName }
    }

    override fun hud(now: Double): HudState {
        val s = view?.after ?: return HudState(team = NEUTRAL, watching = WatchHud(watch.way, watch.auto))
        val p = s.player(followed)
        val plate = if (p == null) WatchHud(watch.way, watch.auto) else {
            val carries = s.flags.any { it.carriedBy == p.pid }
            val by = taggedBy[p.pid]
            WatchHud(
                watch.way, watch.auto, p.name, p.team, carries = carries, alive = p.alive, rating = p.rating,
                note = when {
                    !p.alive -> if (by.isNullOrEmpty()) "Out" else "Tagged by $by"
                    Director.isCapturing(p, s, arena.capturePoints) -> "Capturing"
                    carries -> "Has the flag"
                    else -> ""
                },
            )
        }
        return matchHud(now, s, NEUTRAL).copy(alive = false, watching = plate, orders = guide.line(now), map = if (watch.way == Way.ABOVE) null else map(s, null, if (watch.way.ofRobot) followed else null))
    }
}
