package ctf.lasertag.core

import kotlin.math.roundToInt

// What the server says about the game, 30 times a second. Fields this app does not know are
// ignored, and missing ones get a default, so that the server can move ahead of the app.

class PlayerState(
    val pid: Int, val name: String, val team: Int, val at: Vec,
    val yaw: Double, val pitch: Double, val alive: Boolean,
    val shots: Int, val reload: Double,
    val tags: Int, val outs: Int, val captures: Int, val defences: Int, val ping: Int,
    val outfit: Outfit,
    /** How many grenades they have, or null if the server does not limit them, and seconds until the next. */
    val grenades: Int?, val grenadeIn: Double,
    /** Only for how much noise they make. */
    val crouching: Boolean = false,
    /** How many more hits they can take, and how many at first. Older servers do not say: one is enough there. */
    val health: Double = 1.0, val mostHealth: Int = 1,
    /** How many of their shots have hit someone, or null if the server does not say. */
    val landed: Int? = null,
    val blaster: Blaster = Blaster.PULSE,
    val gadget: Gadget = Gadget.BLAST,
    /** How strong they are, or null if the server does not know. */
    val rating: Rating? = null,
    /** Whether this is a person, and not a robot. Older servers do not say. */
    val human: Boolean = false,
)

/** How strong someone is, as a number. While it is a [guess], much about them is not known yet. */
data class Rating(val value: Int, val guess: Boolean = false) {
    override fun toString() = if (guess) "$value?" else "$value"

    companion object {
        fun parse(m: Map<String, Any?>): Rating? = m.intOrNull("rating")?.let { Rating(it, m.bool("guess")) }

        /** How strong a team is: the average of those whose rating is known, or null if none is. */
        fun of(team: List<PlayerState>): Int? = team.mapNotNull { it.rating?.value }.ifEmpty { null }?.average()?.roundToInt()
    }
}

/** [key] tells the flags apart. [backIn] is how many seconds a flag stays away, or 0. */
class FlagState(val key: Int, val atBase: Boolean, val carriedBy: Int?, val at: Vec, val backIn: Double)

/** One shot, or one [pellet] of it. The first is number 0, and makes the noise for all. */
class Beam(val time: Double, val team: Int, val owner: Int?, val from: Vec, val to: Vec, val hit: Boolean, val blaster: Blaster, val pellet: Int)
class Grenade(val id: Int, val team: Int, val at: Vec, val gadget: Gadget = Gadget.BLAST)
/** A grenade that went off. Each is in many updates, so that none is missed; older servers send it once, without an id. */
data class Explosion(val id: Int?, val at: Vec)

/** Lets each explosion through once. */
class NewExplosions {
    private val seen = LinkedHashSet<Int>()

    fun of(all: List<Explosion>): List<Explosion> {
        val fresh = all.filter { it.id == null || seen.add(it.id) }
        while (seen.size > 60) seen.remove(seen.first())
        return fresh
    }
}

class Effect(val kind: String, val at: Vec)

/** Someone was tagged out. */
class Tag(val time: Double, val attacker: Int?, val attackerName: String, val victim: Int?, val victimName: String, val cause: String)
class News(val time: Double, val event: String, val actor: Int?, val actorName: String, val round: Int?, val point: Int?, val team: Int? = null)

class Capture(val team: Int, val seconds: Double, val of: Double, val point: Int?)
class Result(val team: Int?, val why: String)

/** The state of a round. Rounds are only played in some arenas. */
class Rounds(
    val round: Int, val phase: String, val seconds: Double, val capture: Capture?,
    val alive: List<Int>, val wins: List<Int>, val toWin: Int, val result: Result?,
)

/** Where the server has you, to check your own prediction against. */
class OwnState(val done: Int, val at: MoverState, val lastShot: Int, val ammo: Int)

class Snapshot(
    val time: Double,
    val players: List<PlayerState>,
    val flags: List<FlagState>,
    val grenades: List<Grenade>,
    val explosions: List<Explosion>,
    val effects: List<Effect>,
    val beams: List<Beam>,
    val tags: List<Tag>,
    val news: List<News>,
    val captures: List<Int>,
    val matchOver: Boolean,
    val winner: Int?,
    val restartIn: Double?,
    val rounds: Rounds?,
    /** Null while you cannot move: when you are out, or a round is about to start. */
    val you: OwnState?,
    /** What the commander would have you do, if there is one. */
    val hint: Hint? = null,
    /** The same for those whom you may watch, by their number. */
    val hints: Map<Int, Hint> = emptyMap(),
    /** Who commands each team, or null if nobody does. */
    val commanders: List<String?> = listOf(null, null),
    /** The enemies your team sees, or just did. */
    val seen: List<Sighting> = emptyList(),
    val smoke: List<Cloud> = emptyList(),
    val sensors: List<Sensor> = emptyList(),
    /** The show before or after a match, while there is one. */
    val show: Show? = null,
) {
    private val byPid = players.associateBy { it.pid }
    fun player(pid: Int?): PlayerState? = byPid[pid]

    companion object {
        fun parse(m: Map<String, Any?>): Snapshot = Snapshot(
            time = m.num("time"),
            players = m["players"].asList().map { player(it.asMap()) },
            flags = m["flags"].asList().map { it.asMap() }.map {
                FlagState(it.int("team", NEUTRAL), it.bool("at_base", true), it.intOrNull("carried_by"), it.xyz(), it.num("back_in"))
            },
            grenades = m["grenades"].asList().map { it.asMap() }.map { Grenade(it.int("id"), it.int("team"), it.xyz(), Gadget.of(it["kind"] as? String)) },
            explosions = m["explosions"].asList().map { it.asMap() }.map { Explosion((it["id"] as? Number)?.toInt(), it.xyz()) },
            effects = m["effects"].asList().map { it.asMap() }.map { Effect(it.text("kind"), it.xyz()) },
            beams = m["beams"].asList().map { it.asMap() }.map {
                Beam(
                    it.num("t"), it.int("team", -1), it.intOrNull("owner"),
                    Vec(it.num("sx"), it.num("sy"), it.num("sz")), Vec(it.num("ex"), it.num("ey"), it.num("ez")), it.bool("hit", true),
                    Blaster.of(it["kind"] as? String), it.int("pellet"),
                )
            },
            tags = m["killfeed"].asList().map { it.asMap() }.map {
                Tag(it.num("t"), it.intOrNull("attacker"), it.text("attacker_name", "?"), it.intOrNull("victim"), it.text("victim_name", "?"), it.text("cause"))
            },
            news = m["messages"].asList().map { it.asMap() }.map {
                News(it.num("t"), it.text("event"), it.intOrNull("actor"), it.text("actor_name", "?"), it.intOrNull("round"), it.intOrNull("point"), it.intOrNull("team"))
            },
            captures = m["teams"].asMap().let { teams -> listOf(RED, BLUE).map { teams[it.toString()].asMap().int("captures") } },
            matchOver = m.bool("match_over"),
            winner = m.intOrNull("winner"),
            restartIn = m["match_restart_in"] as? Double,
            rounds = m["rounds"].asMap().takeIf { it.isNotEmpty() }?.let(::rounds),
            you = m["you"].asMap().takeIf { it.isNotEmpty() }?.let(::own),
            hint = m["hint"].asMap().takeIf { it.isNotEmpty() }?.let(Hint::parse),
            hints = m["hints"].asMap().entries.mapNotNull { (who, hint) ->
                Hint.parse(hint.asMap())?.let { (who.toIntOrNull() ?: return@mapNotNull null) to it }
            }.toMap(),
            commanders = m["commanders"].asMap().let { c -> listOf(RED, BLUE).map { (c[it.toString()] as? String)?.trim()?.take(20)?.ifEmpty { null } } },
            seen = m["seen_z"].asList().let { heights ->
                m["seen"].asList().mapIndexedNotNull { i, one ->
                    val (pid, x, y, age) = one.asList().mapNotNull { it as? Double }.takeIf { it.size == 4 } ?: return@mapIndexedNotNull null
                    Sighting(pid.toInt(), x, y, age, heights.getOrNull(i) as? Double)
                }
            },
            smoke = m["smoke"].asList().map { it.asMap() }.map { Cloud(it.int("id"), it.xyz(), it.num("r", 4.5), it.num("age"), it.num("of", 8.0)) },
            sensors = m["sensors"].asList().map { it.asMap() }.map { Sensor(it.int("id"), it.int("team"), it.xyz(), it.num("reach", 9.0), it.bool("sees")) },
            show = m["show"].asMap().takeIf { it.isNotEmpty() }?.let(Show::parse),
        )

        private fun Map<String, Any?>.xyz() = Vec(num("x"), num("y"), num("z"))

        private fun player(m: Map<String, Any?>): PlayerState {
            return PlayerState(
                pid = m.int("pid", -1), name = m.text("name", "?"), team = m.int("team"), at = m.xyz(),
                yaw = m.num("yaw"), pitch = m.num("pitch"), alive = m.bool("alive", true),
                shots = m.int("shots"), reload = m.num("reload"),
                tags = m.int("tags"), outs = m.int("outs"), captures = m.int("captures"), defences = m.int("defences"),
                ping = m.int("ping"), outfit = Outfit.of(m["hat"].asMap()),
                grenades = m.intOrNull("grenades"), grenadeIn = m.num("grenade_in"),
                crouching = m.bool("crouching"),
                health = m.num("hp", 1.0), mostHealth = m.int("max_hp", 1), landed = m.intOrNull("landed"),
                blaster = Blaster.of(m["blaster"] as? String), gadget = Gadget.of(m["gadget"] as? String), rating = Rating.parse(m), human = m.bool("human"),
            )
        }

        private fun byTeam(value: Any?) = value.asMap().let { m -> listOf(RED, BLUE).map { m.int(it.toString()) } }

        private fun rounds(m: Map<String, Any?>) = Rounds(
            round = m.int("round"), phase = m.text("phase"), seconds = m.num("seconds"),
            capture = m["capture"].asMap().takeIf { it.isNotEmpty() }?.let {
                Capture(it.int("team"), it.num("seconds"), it.num("of", 5.0), it.intOrNull("point"))
            },
            alive = byTeam(m["alive"]), wins = byTeam(m["wins"]), toWin = m.int("to_win"),
            result = m["result"].asMap().takeIf { it.isNotEmpty() }?.let { Result(it.intOrNull("team"), it.text("why")) },
        )

        private fun own(m: Map<String, Any?>): OwnState? {
            val at = m["at"].asList().mapNotNull { it as? Double }
            if (at.size != 6) return null
            return OwnState(
                m.int("done", -1),
                MoverState(at[0], at[1], at[2], at[3], at[4], at[5], m.bool("on_ground"), m.bool("warped")),
                m.int("shot", -1), m.int("ammo"),
            )
        }
    }
}
