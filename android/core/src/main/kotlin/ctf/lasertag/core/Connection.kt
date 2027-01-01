package ctf.lasertag.core

import java.io.IOException
import java.net.InetSocketAddress
import java.net.Socket
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.LinkedBlockingQueue

/**
 * The server that an app starts with, given as an address that may have a port after it. [former]
 * has the addresses it had before, with commas between them.
 */
class UsualServer(now: String, former: String) {
    private val before = former.split(',').filter { it.isNotEmpty() }
    val host = now.substringBefore(':')
    val port = portOf(now)

    /** Returns whether to go to the usual server, for someone who last went to this one, if to any. */
    fun isMeant(host: String?, port: Int) = host == null || same(host, port, this.host, this.port) ||
        before.any { same(host, port, it.substringBefore(':'), portOf(it)) }

    private fun same(host: String, port: Int, other: String, otherPort: Int) = host.equals(other, ignoreCase = true) && port == otherPort
    private fun portOf(address: String) = address.substringAfter(':', "").toIntOrNull() ?: DEFAULT_PORT

    companion object { const val DEFAULT_PORT = 50007 }
}

fun seconds(): Double = System.nanoTime() / 1e9

private const val CONNECT_TIMEOUT = 5000  // milliseconds
private const val ANSWER_TIMEOUT = 5000  // milliseconds for the server to let us in
private const val SILENCE = 10000  // and without an update before giving up on it

internal fun connect(host: String, port: Int, patience: Int = CONNECT_TIMEOUT): Socket = Socket().apply {
    tcpNoDelay = true  // every move matters, so do not wait to fill a packet
    soTimeout = ANSWER_TIMEOUT
    try {
        connect(InetSocketAddress(host, port), patience)
    } catch (e: Exception) {
        close()
        throw e
    }
}

/** What a server is playing: the arena, and the name of its lighting, which older servers do not give. */
data class Playing(val arena: String, val light: String? = null)

/** Asks a server what it is playing. */
fun askForArena(host: String, port: Int): Playing? = connect(host, port).use { socket ->
    socket.getOutputStream().write("{\"type\": \"info\"}\n".toByteArray())
    val about = Json.parseObject(PackedLines(socket.getInputStream()).readLine() ?: "{}")
    // The names come from another computer, so only accept plain ones.
    fun name(key: String) = (about[key] as? String)?.takeIf { Regex("[\\w-]+").matches(it) }
    name("map")?.let { Playing(it, name("theme")) }
}

/** How to join a server: under which name, and whether to [watch] only, which takes no place in a team. */
class Visit(
    val name: String, val watch: Boolean = false,
    /** The rules to go by when the server does not say. */
    val usualRules: Map<String, Any?> = emptyMap(),
    /** Takes notes on how the connection does. They never say where the server is. */
    val note: (String) -> Unit = {},
    /** The join code, for a server that asks for one. */
    val code: String = "",
    /** For a match on the ladder, which nobody else can join, and after which there is no other. */
    val ticket: String = "",
    /** How your robot looks. */
    val outfit: Outfit = Outfit(),
    /** Whether you have seen the long show before a match lately, and what to do when you have. */
    val showSeen: () -> Boolean = { false }, val onShowSeen: () -> Unit = {},
)

/** One stay on a server, from joining to leaving. */
class Session private constructor(
    private val socket: Socket, val arena: Arena, welcome: Map<String, Any?>, private val reader: PackedLines, visit: Visit,
) {
    class Update(val snapshot: Snapshot, val arrived: Double)

    val pid: Int = if (visit.watch) Match.NOBODY else requireNotNull(welcome.intOrNull("pid")) { "the server gave no player number" }
    val team: Int = if (visit.watch) NEUTRAL else welcome.int("team")
    // Those who watch are not told the rules, and only need them for things like how big a blast looks.
    val rules = Rules(welcome["gameplay"].asMap().ifEmpty { visit.usualRules })
    val friendlyFire = welcome.bool("friendly_fire")

    /** Updates that have arrived, for the game to take. */
    val inbox = ConcurrentLinkedQueue<Update>()
    val note = visit.note
    private val watching = visit.watch
    internal val showSeen = visit.onShowSeen
    val joinedAt = seconds()

    /** The time of the newest update, by the server's clock. Telling the server lets it send fewer if the connection is slow. */
    @Volatile var seen: Double? = null
        private set
    @Volatile var closed = false
        private set
    /** Whether the match had a winner when last heard of. */
    @Volatile var sawEnd = false
        private set
    private val outbox = LinkedBlockingQueue<String>(600)

    fun send(message: Map<String, Any?>) {
        if (!closed) outbox.offer(Json.write(message))
    }

    /** Receives updates until the connection ends, and then says why. */
    internal fun receive() {
        val sender = Thread({ sendAll() }, "send").apply { isDaemon = true; start() }
        try {
            while (true) {
                val line = reader.readLine() ?: throw IOException("The server closed the connection")
                val message = Json.parseObject(line)
                if (message["type"] != "state") continue
                val update = Update(Snapshot.parse(message), seconds())
                seen = update.snapshot.time
                sawEnd = update.snapshot.matchOver
                inbox.add(update)
                if (watching) send(mapOf("type" to "seen", "seen" to seen))
                while (inbox.size > 300) inbox.poll()  // nobody is playing just now
            }
        } finally {
            close()
            sender.interrupt()
            reader.close()
        }
    }

    private fun sendAll() {
        try {
            val out = socket.getOutputStream()
            while (!closed) {
                val text = StringBuilder(outbox.take()).append('\n')
                while (true) text.append(outbox.poll() ?: break).append('\n')
                out.write(text.toString().toByteArray())
            }
        } catch (_: IOException) {
            close()
        } catch (_: InterruptedException) {
        }
    }

    fun close() {
        closed = true
        try { socket.close() } catch (_: IOException) {}
    }

    companion object {
        fun join(host: String, port: Int, arena: Arena, visit: Visit): Session {
            val socket = connect(host, port)
            try {
                val hello = mapOf("type" to "hello", "name" to visit.name, "team_preference" to "auto", "hat" to visit.outfit.said, "spectator" to visit.watch, "packed" to true, "show_seen" to visit.showSeen()) +
                    (if (visit.code.isEmpty()) emptyMap() else mapOf("code" to visit.code)) + (if (visit.ticket.isEmpty()) emptyMap() else mapOf("ticket" to visit.ticket))
                socket.getOutputStream().write((Json.write(hello) + "\n").toByteArray())
                val reader = PackedLines(socket.getInputStream())
                val welcome = Json.parseObject(reader.readLine() ?: throw IOException("The server closed the connection"))
                if (welcome["type"] == "refused") throw when (welcome["why"]) {
                    "full" -> IOException("The server is full")  // but somebody may leave
                    "code" -> Hopeless(if (visit.ticket.isNotEmpty()) "This match is over" else if (visit.code.isEmpty()) "This server asks for a join code. Go back and fill it in" else "The server does not accept this join code")
                    else -> Hopeless("The server refused")
                }
                if (welcome["type"] != "welcome") throw IOException("This is not a laser tag server")
                socket.soTimeout = SILENCE
                visit.note("Joined ${arena.name} to ${if (visit.watch) "watch" else "play"}${if (reader.isPacked) "" else ", and the server does not pack"}")
                return Session(socket, arena, welcome, reader, visit)
            } catch (e: Exception) {
                socket.close()
                throw e
            }
        }
    }
}

/** Something that trying again will not help with. */
internal class Hopeless(why: String) : Exception(why)

sealed class Status {
    data class Connecting(val attempt: Int) : Status()
    data class Loading(val arena: String) : Status()
    object Playing : Status()
    /** The connection failed. It is tried again after a while, unless [final]. */
    data class Lost(val why: String, val retryAt: Double, val final: Boolean = false) : Status()
    object Left : Status()
    /** The match on the ladder has been played. */
    object Over : Status()
}

/**
 * Joins a server and stays on it, joining again if the connection is lost.
 *
 * [loadArena] returns an arena to play in, or null if this app does not have it. It is called on
 * the network's own thread, before joining, so it may take its time.
 */
class GameClient(
    private val host: String, private val port: Int, private val visit: Visit,
    private val loadArena: (Playing) -> Arena?,
) {
    @Volatile var status: Status = Status.Connecting(1)
        private set
    @Volatile var session: Session? = null
        private set
    @Volatile private var leaving = false
    /** Called on the network's own thread when a match on the ladder has been played. */
    @Volatile var onOver: () -> Unit = {}
    private var arena: kotlin.Pair<Playing, Arena>? = null
    private val thread = Thread({ stay() }, "network").apply { isDaemon = true }

    fun start() = thread.start()

    fun leave() {
        leaving = true
        session?.close()
        thread.interrupt()
    }

    private fun stay() {
        var failures = 0
        while (!leaving) {
            status = Status.Connecting(failures + 1)
            var final = false
            val why = try {
                val arena = arena()
                val joined = Session.join(host, port, arena, visit)
                session = joined
                if (leaving) joined.close()
                failures = 0
                status = Status.Playing
                joined.receive()
                ""
            } catch (e: Hopeless) {
                final = true
                e.message!!
            } catch (e: Exception) {
                explain(e)
            }
            session?.close()
            if (leaving) break
            if (visit.ticket.isNotEmpty() && session?.let { it.sawEnd || final || failures >= 4 } == true) {
                visit.note("The match is over")
                status = Status.Over
                onOver()
                return
            }
            failures++
            if (failures <= 3 || failures % 20 == 0) visit.note("Not connected (try $failures): ${withoutAddress(why)}")
            val wait = minOf(8.0, 0.5 * (1 shl minOf(failures, 5)))
            status = Status.Lost(why, seconds() + wait, final)
            if (final) return
            try { Thread.sleep((wait * 1000).toLong()) } catch (_: InterruptedException) {}
        }
        status = Status.Left
        visit.note("Left")
    }

    private fun withoutAddress(why: String) =
        why.replace(host, "the server", ignoreCase = true).replace(Regex("[0-9a-fA-F]*[.:][0-9a-fA-F]+[.:][0-9a-fA-F.:]+"), "(address)")

    /** Returns the arena the server is playing now, which may have changed since last time. */
    private fun arena(): Arena {
        val playing = askForArena(host, port) ?: throw Hopeless("The server did not say which arena it is playing")
        arena?.let { if (it.first == playing) return it.second }
        status = Status.Loading(playing.arena)
        val loaded = loadArena(playing) ?: throw Hopeless("The server is playing \"${playing.arena}\", which this version of the app does not have")
        return loaded.also { arena = playing to it }
    }

    private fun explain(e: Exception): String = when (e) {
        is UnknownHostException -> "Cannot find \"$host\""
        is SocketTimeoutException -> "The server does not answer"
        is java.net.ConnectException, is java.net.NoRouteToHostException -> "Cannot reach the server"
        is Json.Bad -> "This is not a laser tag server"
        is java.net.SocketException -> "The connection was lost"
        else -> e.message ?: e.javaClass.simpleName
    }
}
