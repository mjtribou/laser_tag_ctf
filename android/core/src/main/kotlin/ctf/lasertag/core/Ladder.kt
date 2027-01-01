package ctf.lasertag.core

import java.io.BufferedReader
import java.io.IOException
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.concurrent.LinkedBlockingQueue
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

// Playing on the ladder: against robots that are as good as you are. game/ladder has the server's side.

/** The secret that an account belongs to. It stays on the device, unless its owner writes it down as a code. Matches game/ladder/accounts.py. */
class Secret private constructor(private val bytes: ByteArray) {
    /** Four groups of four letters. */
    val code: String get() {
        var bits = 0L; var n = 0; val out = StringBuilder()
        for (b in bytes) {
            bits = (bits shl 8) or (b.toLong() and 0xff); n += 8
            while (n >= 5) { n -= 5; out.append(ALPHABET[((bits shr n) and 31).toInt()]) }
        }
        return out.chunked(4).joinToString("-")
    }

    /** What to say to tell whose account you mean, which is no use to anyone else. */
    val label get() = hash("laser tag player").take(32)
    /** What the server keeps to check answers with. It is told once, when an account is made. */
    val digest get() = hash("laser tag ladder")

    /** Shows that you know the secret, without saying it. */
    fun answer(question: String): String {
        val key = digest.chunked(2).map { it.toInt(16).toByte() }.toByteArray()
        return hex(Mac.getInstance("HmacSHA256").apply { init(SecretKeySpec(key, "HmacSHA256")) }.doFinal(question.toByteArray()))
    }

    private fun hash(what: String) = hex(MessageDigest.getInstance("SHA-256").digest(what.toByteArray() + bytes))
    private fun hex(b: ByteArray) = b.joinToString("") { "%02x".format(it) }

    companion object {
        private const val BYTES = 10
        private const val ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  // without those that look alike

        fun new() = Secret(ByteArray(BYTES).also { SecureRandom().nextBytes(it) })

        /** Reads a code, however it was typed, or returns null if it is not one. */
        fun of(code: String?): Secret? {
            val text = code.orEmpty().uppercase().filter { it.isLetterOrDigit() }.map { when (it) { '0', 'O' -> 'Q'; '1', 'I' -> 'L'; else -> it } }
            if (text.size != BYTES * 8 / 5 || text.any { it !in ALPHABET }) return null
            var bits = 0L; var n = 0; val out = ArrayList<Byte>()
            for (c in text) {
                bits = (bits shl 5) or ALPHABET.indexOf(c).toLong(); n += 5
                if (n >= 8) { n -= 8; out.add((bits shr n).toByte()) }
            }
            return Secret(out.toByteArray())
        }
    }
}

/** How a player stands: a [league], and [stars] in it out of [of]. [progress] is how far the next one is, from 0 to 1. */
data class Standing(
    val name: String, val young: Boolean, val rounds: Int, val won: Int,
    val league: String, val number: Int, val stars: Int, val of: Int, val progress: Double,
    val rating: Rating? = null,
) {
    /** All stars so far, to compare with. */
    val total get() = number * (of + 1) + stars

    companion object {
        fun parse(m: Map<String, Any?>) = Standing(
            m.text("name", "?"), m.bool("young"), m.int("rounds"), m.int("won"), m.text("league"), m.int("number"),
            m.int("stars").coerceIn(0, 9), m.int("of", 3).coerceIn(1, 9), m.num("progress").coerceIn(0.0, 1.0), Rating.parse(m),
        )
    }
}

/** How the last match changed that. */
class LastMatch(val won: Int, val lost: Int, val before: Standing, val after: Standing)

class Member(val name: String, val you: Boolean)

/** Those who play together. Others can join with the [code]. */
class Party(val code: String, val members: List<Member>, val busy: Boolean = false)

/** The words to make names of. Nobody can have any other. */
class NameWords(val first: List<String>, val last: List<String>) {
    fun some(n: Int, dice: java.util.Random = java.util.Random()) = List(n) { "${first[dice.nextInt(first.size)]} ${last[dice.nextInt(last.size)]}" }
}

/** Where to play the match that the lobby has started. */
class Go(val port: Int, val ticket: String, val arena: String, val attack: Boolean)

sealed class LobbyState {
    object Connecting : LobbyState()
    /** There is no account yet. Answer with [Lobby.begin]. */
    class New(val names: NameWords) : LobbyState()
    /** [notice] says why something did not work, in words for the player. */
    class Home(val you: Standing, val last: LastMatch?, val party: Party?, val waiting: Boolean = false, val notice: String? = null) : LobbyState()
    class Ready(val go: Go) : LobbyState()
    class Lost(val why: String) : LobbyState()
    object Forgotten : LobbyState()
}

/** Talks to the lobby of a ladder, on threads of its own. [changed] is called there, with every new state. */
class Lobby(private val host: String, private val port: Int, private val secret: Secret, private val changed: (LobbyState) -> Unit) {
    @Volatile var state: LobbyState = LobbyState.Connecting
        private set
    @Volatile private var closed = false
    /** What names can be made of, once the lobby has said so. */
    @Volatile var names: NameWords? = null
        private set
    @Volatile private var home: LobbyState.Home? = null  // as last heard
    @Volatile private var socket: java.net.Socket? = null
    private val outbox = LinkedBlockingQueue<String>(50)

    fun start() { Thread({ stay() }, "lobby").apply { isDaemon = true }.start() }

    fun close() {
        closed = true
        // Not on the thread that draws the screen, where Android allows no networking.
        Thread { try { socket?.close() } catch (_: IOException) {} }.apply { isDaemon = true }.start()
    }

    private fun say(vararg message: kotlin.Pair<String, Any?>) { outbox.offer(Json.write(mapOf(*message))) }
    fun begin(name: String, young: Boolean) = say("type" to "new", "digest" to secret.digest, "name" to name, "young" to young)
    fun play() = say("type" to "play")
    fun makeParty() = say("type" to "group")
    fun joinParty(code: String) = say("type" to "join", "code" to code)
    fun leaveParty() = say("type" to "leave")
    fun rename(name: String) = say("type" to "rename", "name" to name)
    fun setYoung(on: Boolean) = say("type" to "young", "on" to on)
    fun forget() = say("type" to "forget")

    private fun show(now: LobbyState) { state = now; if (now is LobbyState.Home) home = now; if (!closed) changed(now) }

    private fun stay() {
        var writer: Thread? = null
        try {
            val s = connect(host, port).also { socket = it }
            if (closed) { s.close(); return }
            s.soTimeout = 0
            s.keepAlive = true
            val out = s.getOutputStream()
            writer = Thread({
                try { while (!closed) out.write((outbox.take() + "\n").toByteArray()) } catch (_: Exception) {}
            }, "lobby send").apply { isDaemon = true; start() }
            say("type" to "ladder", "who" to secret.label)
            val lines = s.getInputStream().bufferedReader()
            while (true) if (!hear(Json.parseObject(readLine(lines) ?: throw IOException("The connection was lost")))) return
        } catch (e: Exception) {
            show(LobbyState.Lost(explain(e)))
        } finally {
            writer?.interrupt()
            try { socket?.close() } catch (_: IOException) {}
        }
    }

    private fun readLine(from: BufferedReader): String? {
        val text = StringBuilder()
        while (true) {
            val c = from.read()
            if (c < 0) return null
            if (c == '\n'.code) return text.toString()
            if (text.length > 1_000_000) throw IOException("This is not a ladder")
            text.append(c.toChar())
        }
    }

    /** Takes in what the lobby says. Returns false when there will be no more. */
    private fun hear(m: Map<String, Any?>): Boolean {
        val home = home
        when (m["type"]) {
            "question" ->
                if (m.bool("known")) { say("type" to "answer", "answer" to secret.answer(m.text("question"))); say("type" to "names") }
                else show(LobbyState.New(words(m)))
            "names" -> words(m)
            "home" -> show(LobbyState.Home(Standing.parse(m["you"].asMap()), last(m["last"].asMap()), party(m["group"].asMap())))
            "wait" -> home?.let { show(LobbyState.Home(it.you, it.last, it.party, waiting = true)) }
            "go" -> {
                val port = m.int("port"); val arena = m.text("map")
                if (port !in 1..65535 || !Regex("[\\w-]+").matches(arena)) throw IOException("This is not a ladder")
                show(LobbyState.Ready(Go(port, m.text("ticket"), arena, m.bool("attack"))))
            }
            "sorry" -> {
                val why = WHY[m.text("why")] ?: "That did not work"
                if (home == null) { show(LobbyState.Lost(why)); return false }
                show(LobbyState.Home(home.you, home.last, home.party, notice = why))
            }
            "forgotten" -> { show(LobbyState.Forgotten); return false }
            "refused" -> throw IOException("There is no ladder here")
        }
        return true
    }

    private fun words(value: Any?) = value.asList().filterIsInstance<String>().filter { it.isNotEmpty() && it.length < 20 }
    private fun words(m: Map<String, Any?>) = m["names"].asMap().let { NameWords(words(it["first"]).ifEmpty { listOf("Brave") }, words(it["last"]).ifEmpty { listOf("Badger") }) }.also { names = it }
    private fun last(m: Map<String, Any?>) = if (m.isEmpty()) null else LastMatch(m.int("won"), m.int("lost"), Standing.parse(m["before"].asMap()), Standing.parse(m["after"].asMap()))
    private fun party(m: Map<String, Any?>) = if (m.isEmpty()) null else Party(m.text("code"), m["members"].asList().map { it.asMap() }.map { Member(it.text("name", "?"), it.bool("you")) }, m.bool("busy"))

    private fun explain(e: Exception) = when (e) {
        is java.net.UnknownHostException, is java.net.SocketTimeoutException, is java.net.ConnectException, is java.net.NoRouteToHostException -> "The ladder does not answer"
        is Json.Bad -> "This is not a ladder"
        is java.net.SocketException -> "The connection was lost"
        else -> e.message ?: "The connection was lost"
    }

    companion object {
        const val PORT = 50008
        private val WHY = mapOf(
            "account" to "This code does not fit the account", "full" to "All places are taken. Try again in a minute", "busy" to "Your last match is not over yet",
            "group" to "There is no group with this code", "start" to "The match did not start. Try again",
        )
    }
}
