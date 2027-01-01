package ctf.lasertag.core

/** A shot to draw. [from] is null for your own, which start from your blaster. */
class Shot(val team: Int, val owner: Int?, val from: Vec?, val to: Vec, val hit: Boolean, val age: Double, val blaster: Blaster, val pellet: Int)

/** Where the picture is taken from, and which way, in degrees. */
data class Camera(val eye: Vec, val yaw: Double, val pitch: Double)

/** A match as it is shown, whether you play in it or watch: what the server says, and when to show it. */
abstract class Match(protected val session: Session, val timeline: Timeline = Timeline()) {
    val arena get() = session.arena
    val rules get() = session.rules
    /** Who you are, or [NOBODY] if you only watch. */
    val pid get() = session.pid

    private val tagFeed = Feed(5, 5.0)
    private val newsFeed = Feed(4, 5.0)

    /** The updates being shown, or null before the first. */
    var view: Timeline.Pair? = null
        protected set
    /** Everyone in them, with where they appear now. */
    var players: List<ShownPlayer> = emptyList()
        protected set

    /** The show before and after a match, which takes the camera, the screen and your hands as long as it is on. */
    val filming = Filming({ session.send(it) }, { session.showSeen() })
    /** Whether you see your own robot, or the one whose eyes you would look through, from the outside. */
    open val fromOutside get() = filming.on
    /** Whether the camera is on its way into your eyes, at the end of the introduction. */
    open val flying get() = false
    /** What the picture is taken with: the camera of the show, or else [camera]. */
    open val picture: Camera? get() = filming.camera ?: camera

    /** The commander's hints for you or whom you watch, and whether you want them. */
    val guide = Guide()
    var hints = true

    // What happened since the last frame, for the screen to show.
    val shots = ArrayList<Shot>()
    val explosions = ArrayList<Vec>()
    val effects = ArrayList<Effect>()
    /** What was to be heard, with your own noises first. */
    val noises = ArrayList<Noise>()
    /** The robots' motors, and how loud your own is. */
    val motors get() = finder.motors
    open val ownMotor get() = motors[inside]?.much ?: 0.0
    protected val finder by lazy { NoiseFinder(arena.blocks, arena.capturePoints, rules.runSpeed, pid.takeIf { it != NOBODY }, session.team.takeIf { pid != NOBODY }) }
    private val newExplosions = NewExplosions()
    private var newestBeam = 0.0
    private val beams = ArrayDeque<Beam>()  // received but not shown yet, oldest first

    /** Whether you are in the arena yourself, as a living player. */
    open val alive get() = false
    /** Where to look from, or null if that is not known yet. */
    abstract val camera: Camera?
    /** From where to listen, and which way. */
    open val listener: Camera? get() = picture
    /** Whom the camera follows, if anyone. */
    abstract val followed: Int?
    /** Through whose eyes you look, if anyone's: your own, or those of a robot you watch. */
    abstract val inside: Int?

    /** Where someone's eyes are, and which way they look. */
    protected fun eyesOf(p: ShownPlayer) = Camera(p.at + Vec(0.0, 0.0, Shooting.EYE_HEIGHT * rules.height), p.yaw, p.pitch)

    /** How fast someone else moves now, in metres a second. */
    fun speedOf(p: ShownPlayer): Vec {
        val gap = view?.let { it.after.time - it.before.time } ?: 0.0
        return if (gap > 1e-3) p.going * (1.0 / gap) else Vec.ZERO
    }

    abstract fun update(now: Double, dt: Double)
    abstract fun hud(now: Double): HudState

    /** Takes the updates that have arrived. Returns the newest of them. */
    protected fun takeUpdates(): Snapshot? {
        var latest: Snapshot? = null
        while (true) {
            val update = session.inbox.poll() ?: break
            if (latest == null) updateGap = 0.0
            count(update.arrived)
            val s = update.snapshot
            timeline.add(s, update.arrived)
            latest = s
            // Each shot is in a few updates, so take it once.
            val new = s.beams.filter { it.time > newestBeam }.sortedBy { it.time }
            if (new.isNotEmpty()) newestBeam = new.last().time
            beams.addAll(new)
        }
        return latest
    }

    // ---------- How the connection does ----------
    private val steadiness = Steadiness()
    private var arrivedAt = session.joinedAt
    /** Seconds between the last two updates, or the longest wait if several came at once, as they do after the link stood still. */
    protected var updateGap = 0.0
        private set
    private var countedAt = session.joinedAt
    private var counted = 0
    private var perSecond = 0
    private var notedAt = session.joinedAt
    private var updates = 0
    private val answers = ArrayList<Double>()
    private var longestGap = 0.0

    private fun count(arrived: Double) {
        val gap = arrived - arrivedAt
        updateGap = maxOf(updateGap, gap)
        arrivedAt = arrived
        counted++
        updates++
        longestGap = maxOf(longestGap, gap)
        if (gap > 0.5) session.note("No updates for ${ms(gap)}")
    }

    /** Takes how long the server's answers take now, in seconds. */
    protected fun watchConnection(now: Double, dt: Double, answer: Double) {
        if (now - countedAt >= 1.0) {
            perSecond = Math.round(counted / (now - countedAt)).toInt()
            countedAt = now; counted = 0
        }
        steadiness.update(now, dt, now - arrivedAt, answer)
        answers.add(answer)
        val span = now - notedAt
        if (span < NOTE_EVERY) return
        answers.sort()
        session.note(
            "%.0f updates/s, %s, at worst %s; longest without updates %s; shown %s late".format(
                java.util.Locale.ROOT, updates / span, ms(answers[answers.size / 2]) + (if (pid == NOBODY) " behind the quickest" else " for answers"),
                ms(answers.last()), ms(longestGap), ms(timeline.delay),
            ),
        )
        notedAt = now; updates = 0; longestGap = 0.0
        answers.clear()
    }

    protected fun ms(seconds: Double) = "${(1000 * seconds).toInt()} ms"

    /** Goes on with the show, if there is one. Call it once the updates to be shown are known. */
    protected fun film() {
        filming.update(view?.after?.show, timeline.time).mapTo(noises) { Noise(it) }
    }

    protected fun showEvents() {
        while (beams.isNotEmpty() && beams.first().time <= timeline.time) {
            val b = beams.removeFirst()
            val age = timeline.time - b.time
            if (age > 0.5 || b.owner == pid) continue  // from before a long pause, or drawn when you fired
            shots.add(Shot(b.team, b.owner, b.from, b.to, b.hit, age, b.blaster, b.pellet))
        }
        for (s in timeline.passed()) {
            newExplosions.of(s.explosions).mapTo(explosions) { it.at }
            effects.addAll(s.effects)
            noises.addAll(finder.hear(s))
        }
    }

    protected fun readFeeds(now: Double) {
        val shown = view!!.after
        val teamOf = { who: Int? -> shown.player(who)?.team }
        for (t in shown.tags) tagFeed.add(now, listOf(t.time, t.attacker, t.victim)) {
            tagged(t)
            Words.tag(t, teamOf)
        }
        for (n in shown.news) newsFeed.add(now, listOf(n.time, n.actor, n.event)) { Words.news(n, arena.capturePoints.size, teamOf) }
    }

    /** Shows the [hint] for someone who appears [at] a place, for as long as they are in the round. */
    protected fun follow(hint: Hint?, who: Int?, at: Vec?, now: Double, dt: Double) {
        val newest = timeline.latest
        if (!hints || at == null || newest == null || newest.matchOver || newest.player(who)?.alive != true) { guide.stop(); return }
        guide.hear(hint, newest.time - timeline.serverTime(0.0), now)
        guide.update(dt, at, 0.5 * rules.height)
    }

    /** The same for someone you watch. */
    protected fun followOther(who: Int?, now: Double, dt: Double) =
        follow(timeline.latest?.hints?.get(who), who, players.firstOrNull { it.state.pid == who }?.at, now, dt)

    /** Called once for everyone who is tagged out. */
    protected open fun tagged(t: Tag) {}

    private val plan by lazy { FloorPlan.of(arena) }  // for the mini map
    /** Returns the mini map for [team], or for those who only watch if that is null. [at] is where you are, if you are playing. */
    protected fun map(s: Snapshot, team: Int?, you: Int?, at: Vec? = null): MiniMapView? {
        val camera = camera ?: return null
        val middle = at ?: players.firstOrNull { it.state.pid == you }?.at ?: camera.eye
        val view = MapView(middle.x, middle.y, camera.yaw)
        return MiniMapView(plan, arena.capturePoints, MiniMap.marks(s, players, team, you, view, at != null), view, MiniMap.discs(s, team))
    }

    /** Returns what to write about the match itself, in the colour of [team]. */
    protected fun matchHud(now: Double, s: Snapshot, team: Int): HudState {
        val (banner, bannerTeam) = Words.banner(s, arena.capturePoints.size, if (this is Game) Words.task(arena, team) else null)
        val (timer, below, hurry) = Words.clock(s)
        return HudState(
            team = team, score = s.rounds?.wins ?: s.captures, commanders = s.commanders, timer = timer, hurry = hurry, below = below,
            banner = banner, bannerTeam = bannerTeam,
            capturing = s.rounds?.capture?.let { (1.0 - it.seconds / maxOf(0.1, it.of)).coerceIn(0.0, 1.0).toFloat() },
            tags = tagFeed.shown(now), news = newsFeed.shown(now),
            trouble = steadiness.trouble, updates = perSecond, show = filming.hud() ?: if (flying) ShowHud(flying = true) else null,
        )
    }

    companion object {
        const val NOBODY = -1
        private const val NOTE_EVERY = 30.0  // seconds
    }
}
