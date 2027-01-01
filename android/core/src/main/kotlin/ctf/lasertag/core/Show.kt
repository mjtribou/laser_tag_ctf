package ctf.lasertag.core

import kotlin.math.atan2

/**
 * The show at the start and the end of a match, as the server directs it (game/show.py): it moves the
 * robots, and says where the camera flies, what to write and what to play. Here it is only filmed.
 */
class Show(
    val kind: Kind,
    /** When it began, by the server's clock, and how many seconds it takes. */
    val began: Double, val of: Double,
    /** Whether it is the one for those who have not seen it before. */
    val long: Boolean = false,
    /** Who is in it, by number. */
    val cast: Set<Int> = emptySet(),
    val shots: List<Move> = emptyList(), val cards: List<Card> = emptyList(), val cues: List<Cue> = emptyList(),
    /** How many want to skip it, and how many could. */
    val skips: Int = 0, val audience: Int = 1,
) {
    /** The introduction, the winners' pose, and the flight round your own robot into its eyes. */
    enum class Kind { INTRO, OUTRO, YOU }

    /** One move of the camera, from one place to another, while it looks from one thing to another. */
    class Move(val from: Double, val until: Double, val eye: kotlin.Pair<Vec, Vec>, val look: kotlin.Pair<Vec, Vec>)
    data class Card(val from: Double, val until: Double, val over: String, val title: String, val line: String, val team: Int?, val icon: String?)
    class Cue(val at: Double, val sound: String)

    /** Whether to film it, rather than to go on with the game. */
    val filmed get() = kind != Kind.YOU && shots.isNotEmpty()

    /** Returns where the camera is so many seconds into the show. */
    fun camera(t: Double): Camera? {
        val move = shots.lastOrNull { it.from <= t } ?: shots.firstOrNull() ?: return null
        val share = smooth((t - move.from) / maxOf(1e-3, move.until - move.from))
        val eye = move.eye.first.mix(move.eye.second, share)
        val way = move.look.first.mix(move.look.second, share) - eye
        return Camera(eye, Math.toDegrees(atan2(-way.x, way.y)).mod(360.0), Math.toDegrees(atan2(way.z, way.flat())))
    }

    fun card(t: Double): Card? = cards.lastOrNull { t >= it.from && t < it.until }

    /** Returns the sounds whose time has come between two moments, but none that would be much too late. */
    fun due(after: Double, until: Double): List<String> = cues.filter { it.at > after && it.at <= until && until - it.at <= LATE }.map { it.sound }

    companion object {
        private const val LATE = 0.5  // seconds
        const val FLIGHT = 3.2  // metres from your robot that the camera begins
        /** Closer than this to its eyes, you would see your robot from the inside. */
        const val TOO_CLOSE = 1.2
        private const val WALL = 0.25  // metres to stay clear of walls

        fun smooth(share: Double): Double = share.coerceIn(0.0, 1.0).let { it * it * (3.0 - 2.0 * it) }

        /** Returns the camera on its way round a robot into its eyes, and how far it still is from them. */
        fun flight(share: Double, eyes: Camera, blocks: Blocks): kotlin.Pair<Camera, Double> {
            val e = smooth(share)
            val yaw = (eyes.yaw + 180.0 * (1.0 - e)).mod(360.0); val pitch = eyes.pitch * e
            val back = Watching.back(yaw, pitch); val far = FLIGHT * (1.0 - e * e)
            val wall = Shooting.distanceToWall(blocks, eyes.eye, back, far + WALL)
            val room = if (wall == null) far else maxOf(0.0, minOf(far, wall - WALL))
            return Camera(eyes.eye + back * room, yaw, pitch) to room
        }

        fun parse(m: Map<String, Any?>): Show? {
            val kind = when (m["kind"]) { "intro" -> Kind.INTRO; "outro" -> Kind.OUTRO; "you" -> Kind.YOU; else -> return null }
            fun ends(value: Any?) = value.asList().mapNotNull { it as? Double }.takeIf { it.size == 2 }
            fun places(value: Any?) = value.asList().mapNotNull { it.asPoint() }.takeIf { it.size == 2 }?.let { it[0] to it[1] }
            return Show(
                kind, m.num("began"), m.num("of"), m.bool("long"),
                m["cast"].asList().mapNotNull { (it as? Double)?.toInt() }.toSet(),
                m["shots"].asList().map { it.asMap() }.mapNotNull {
                    val t = ends(it["t"]) ?: return@mapNotNull null
                    Move(t[0], t[1], places(it["eye"]) ?: return@mapNotNull null, places(it["look"]) ?: return@mapNotNull null)
                },
                m["cards"].asList().map { it.asMap() }.mapNotNull {
                    val t = ends(it["t"]) ?: return@mapNotNull null
                    Card(t[0], t[1], it.text("over").take(60), it.text("title").take(40), it.text("line").take(120), it.intOrNull("team"), it["icon"] as? String)
                },
                m["cues"].asList().map { it.asList() }.mapNotNull { Cue(it.getOrNull(0) as? Double ?: return@mapNotNull null, it.getOrNull(1) as? String ?: return@mapNotNull null) },
                skips = (m["skip"].asList().getOrNull(0) as? Double)?.toInt() ?: 0, audience = (m["skip"].asList().getOrNull(1) as? Double)?.toInt() ?: 1,
            )
        }
    }
}

/** What to write during the show, when nothing else is. */
data class ShowHud(
    /** While the camera is on its way into your eyes, when there is nothing to write at all. */
    val flying: Boolean = false,
    val card: Show.Card? = null,
    /** Whether the card is about to go. */
    val leaving: Boolean = false,
    /** Whether there is a button to skip the show, whether you have pressed it, and how many have, of how many. */
    val maySkip: Boolean = false, val skipped: Boolean = false, val skips: Int = 0, val audience: Int = 1,
)

/** Follows the show of a match from frame to frame. */
class Filming(private val send: (Map<String, Any?>) -> Unit, private val seenAll: () -> Unit) {
    /** What there is now, and how many seconds of it are over. */
    var show: Show? = null
        private set
    var time = 0.0
        private set
    private var heardUntil = 0.0
    private var skipped = false
    private var watched = 0.0  // seconds of it that were on the screen, without what was missed by coming late or by a pause

    /** The camera's place, while the show is being filmed. */
    val camera get() = show?.takeIf { it.filmed }?.camera(time)
    val on get() = show?.filmed == true

    /** Takes what the updates say at a [moment] by the server's clock. Returns the sounds to begin now. */
    fun update(now: Show?, moment: Double): List<String> {
        val before = show
        if (before?.kind != now?.kind || before?.began != now?.began) {
            // The server ends it early if everyone has had enough.
            if (before?.kind == Show.Kind.INTRO && before.long && !skipped && time >= before.of - 0.4 && watched >= MOST * before.of) seenAll()
            skipped = false
            watched = 0.0
            time = 0.0
            heardUntil = Double.NEGATIVE_INFINITY
        }
        show = now
        val last = time
        time = if (now == null) 0.0 else (moment - now.began).coerceIn(0.0, maxOf(0.0, now.of))
        if (time - last in 0.0..PAUSE) watched += time - last
        if (now == null) return emptyList()
        return now.due(heardUntil, time).also { heardUntil = time }
    }

    /** Asks to go on. It ends once everyone has. */
    fun skip() {
        if (!on || skipped || time < BEFORE_SKIP) return
        skipped = true
        send(mapOf("type" to "skip"))
    }

    fun hud(): ShowHud? {
        val s = show?.takeIf { it.filmed } ?: return null
        val card = s.card(time)
        return ShowHud(false, card, card != null && card.until - time < LEAVE, time >= BEFORE_SKIP, skipped, s.skips, s.audience)
    }

    private companion object {
        const val BEFORE_SKIP = 1.0  // seconds, for whoever was still pressing something
        const val PAUSE = 1.0  // seconds between two pictures, after which something was missed
        const val MOST = 0.8  // how much of it you must have seen for a shorter one to do the next time
        const val LEAVE = 0.25  // seconds that a card takes to go
    }
}
