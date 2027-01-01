package ctf.lasertag.core

import kotlin.math.ceil

/** A piece of text in a team's colour, or in white. */
data class Bit(val text: String, val team: Int? = null)

/** Everything to write on the screen. */
data class HudState(
    val team: Int = RED,
    val score: List<Int> = listOf(0, 0),
    /** Who commands each team, or null if nobody does. */
    val commanders: List<String?> = listOf(null, null),
    val timer: String = "",
    val hurry: Boolean = false,
    val below: List<Bit> = emptyList(),
    val banner: List<String> = emptyList(),
    val bannerTeam: Int? = null,
    /** How much of a capture is done, from 0 to 1. */
    val capturing: Float? = null,
    val hint: String = "",
    /** What the commander would have you do. */
    val orders: HintLine? = null,
    val alive: Boolean = true,
    /** How many more hits you can take, and how many at first. */
    val health: Double = 1.0,
    val mostHealth: Int = 1,
    val ammo: Int = 0,
    val magazine: Int = 1,
    /** What you have, what you will have in the next round, and whether to choose now. Null if there is no choice. */
    val blaster: Blaster? = null,
    val wanted: Blaster? = null,
    /** Whether you cannot have it because enough of your team do. */
    val taken: Boolean = false,
    /** The same for gadgets. */
    val gadget: Gadget? = null,
    val wantedGadget: Gadget? = null,
    val choosing: Boolean = false,
    /** False while you are playing, when a button for it would only be in the way. */
    val mayChoose: Boolean = false,
    /** While you watch a teammate: whether you do so through their eyes. */
    val throughEyes: Boolean? = null,
    /** How much of a reload is done, from 0 to 1. */
    val reloading: Float? = null,
    /** How far a grenade will go, from 0 to 1. */
    val grenade: Float? = null,
    /** False while there is no grenade to throw, and then the seconds until there is one, if that is known. */
    val hasGrenade: Boolean = true,
    val grenadeIn: Int? = null,
    val tags: List<List<Bit>> = emptyList(),
    val news: List<List<Bit>> = emptyList(),
    val ping: Int = 0,
    /** How long the server takes to answer, in milliseconds, while that is too long to play well. */
    val trouble: Int? = null,
    /** Updates that arrived in the last second. */
    val updates: Int = 0,
    /** The mini map, or null while there is none. */
    val map: MiniMapView? = null,
    /** Set while you only watch the match. */
    val watching: WatchHud? = null,
    /** Set during the show before and after a match. Then nothing else is to be written. */
    val show: ShowHud? = null,
)

/** What the messages from the server mean, in words. */
object Words {
    private val SIDE = listOf("RED", "BLUE")
    fun side(team: Int) = SIDE.getOrElse(team) { "?" }
    fun point(index: Int?): String? = index?.let { ('A' + it).toString() }

    fun timer(seconds: Double): String = when {
        seconds >= 60.0 -> "%d:%02d".format((seconds / 60).toInt(), (seconds % 60).toInt())
        seconds >= 10.0 -> seconds.toInt().toString()
        else -> "%.1f".format(java.util.Locale.ROOT, Math.floor(seconds.coerceAtLeast(0.0) * 10) / 10)
    }

    fun tag(t: Tag, teamOf: (Int?) -> Int?): List<Bit> {
        val victim = Bit(t.victimName, teamOf(t.victim))
        val attacker = Bit(t.attackerName, teamOf(t.attacker))
        return when (t.cause) {
            "grenade" -> listOf(attacker, Bit(" [grenade] "), victim)
            "fall" -> listOf(victim, Bit(" fell off the arena"))
            else -> listOf(attacker, Bit(" tagged "), victim)
        }
    }

    /** Returns null for news that is shown elsewhere. */
    fun news(n: News, points: Int, teamOf: (Int?) -> Int?): List<Bit>? {
        val who = Bit(n.actorName, teamOf(n.actor))
        return when (n.event) {
            "pickup" -> listOf(who, Bit(" picked up the flag"))
            "drop" -> listOf(who, Bit(" dropped the flag"))
            "capture" -> listOf(who, Bit(" captured the flag!"))
            "flag_back" -> listOf(Bit("The flag is back"))
            "match_start" -> listOf(Bit("New match started"))
            "round_start" -> listOf(Bit("Round ${n.round}: go!"))
            "capturing" -> listOf(who, Bit(if (points > 1 && n.point != null) " is on point ${point(n.point)}!" else " is on the capture point!"))
            "round_win", "round_draw" -> null  // the banner says so
            else -> if (n.actor == null) null else listOf(who, Bit(" ${n.event}"))
        }
    }

    /** Says what a team has to do where one attacks and the other defends. */
    fun task(arena: Arena, team: Int?): String? = when {
        !arena.assault || team !in 0..1 -> null
        team == RED -> "You attack: hold the flag at A or B"
        else -> "You defend: keep them off A and B"
    }

    /** Returns the lines in the middle of the screen, and the team whose colour they take. [task] is shown before a round. */
    fun banner(s: Snapshot, points: Int, task: String? = null): kotlin.Pair<List<String>, Int?> {
        if (s.matchOver) {
            val lines = listOf(if (s.winner in 0..1) "${side(s.winner!!)} TEAM WINS" else "MATCH OVER")
            return lines + listOfNotNull(s.restartIn?.let { "Next match in ${ceil(it).toInt()}" }) to s.winner
        }
        val rounds = s.rounds ?: return emptyList<String>() to null
        if (rounds.phase == "ready") return listOfNotNull("Round ${rounds.round}", ceil(rounds.seconds).toInt().toString(), task) to null
        rounds.result?.let {
            val how = when (it.why) {
                "capture" -> "Flag captured"
                "elimination" -> "Last team standing"
                "time" -> "Time ran out"
                else -> ""
            }
            val title = if (it.team in 0..1) "${side(it.team!!)} WINS THE ROUND" else "DRAW"
            return listOf(title, "$how   ${rounds.wins[RED]} : ${rounds.wins[BLUE]}") to it.team
        }
        rounds.capture?.let {
            val where = if (points > 1 && it.point != null) " AT ${point(it.point)}" else ""
            return listOf("${side(it.team)} IS CAPTURING$where", "%.1f".format(java.util.Locale.ROOT, it.seconds)) to it.team
        }
        return emptyList<String>() to null
    }

    /** Returns the time left, what to say below it, and whether to hurry. */
    fun clock(s: Snapshot): Triple<String, List<Bit>, Boolean> {
        val rounds = s.rounds
        if (rounds != null) {
            if (rounds.phase != "live") return Triple("", emptyList(), false)
            val left = listOf(Bit("${rounds.alive[RED]} left", RED), Bit("   "), Bit("${rounds.alive[BLUE]} left", BLUE))
            return Triple(timer(rounds.seconds), left, rounds.seconds <= 10.0)
        }
        val backIn = s.flags.maxOfOrNull { it.backIn } ?: 0.0
        if (backIn <= 0.0 || s.matchOver) return Triple("", emptyList(), false)
        return Triple(ceil(backIn).toInt().toString(), listOf(Bit("Flag returns in")), backIn <= 3.0)
    }
}

/** Lines that go away after a while, newest first. */
internal class Feed(private val keep: Int, private val seconds: Double) {
    private class Line(val bits: List<Bit>, val until: Double)

    private val lines = ArrayDeque<Line>()
    private val seen = HashSet<Any>()

    fun add(now: Double, key: Any, bits: () -> List<Bit>?) {
        if (!seen.add(key)) return
        lines.addFirst(Line(bits() ?: return, now + seconds))
        while (lines.size > keep) lines.removeLast()
    }

    fun shown(now: Double): List<List<Bit>> {
        while (lines.isNotEmpty() && lines.last().until < now) lines.removeLast()
        return lines.map { it.bits }
    }
}
