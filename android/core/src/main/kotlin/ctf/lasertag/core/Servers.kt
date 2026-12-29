package ctf.lasertag.core

import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.SocketException
import java.net.SocketTimeoutException

/** A server to choose from a list. */
data class FoundServer(
    /** Tells servers apart, whatever address they were found at. */
    val id: String, val name: String, val host: String, val port: Int, val arena: String,
    val people: Int, val places: Int, val asksForCode: Boolean,
) {
    val about: String get() = listOfNotNull(
        arena.ifEmpty { null }, if (people >= places) "full" else if (people == 1) "1 player" else "$people players", if (asksForCode) "join code" else null,
    ).joinToString(" · ")

    companion object {
        /** Makes sense of what a server at [host] says about itself, or returns null if it is not one of ours. */
        fun read(message: Map<String, Any?>, host: String, port: Int): FoundServer? {
            val stats = message["stats"].asMap(); val players = stats["players"].asMap()
            val name = plain(message.text("name")).ifEmpty { return null }
            if (port !in 1..65535) return null
            val arena = plain(stats["map"].asMap().text("name")).replace('_', ' ').replaceFirstChar { it.uppercase() }
            return FoundServer(plain(stats.text("id")).ifEmpty { "$host:$port" }, name, host, port, arena, players.int("humans"), players.int("max", 10), stats.bool("code"))
        }

        /** What another computer says goes on the screen, so keep it short and harmless. */
        private fun plain(text: String) = text.filter { !it.isISOControl() && it.category != CharCategory.FORMAT && it.category != CharCategory.SURROGATE }.trim().take(32)
    }
}

/**
 * Keeps looking for servers until stopped: asks around on the local network, and asks those at
 * [known] addresses directly, as the question does not get to them otherwise.
 *
 * [tell] gets the list whenever it has changed, on another thread. A server that is both near and
 * known is listed under its known address, which stays the same when the network changes.
 */
class ServerFinder(
    private val known: List<Pair<String, Int>>, private val tell: (List<FoundServer>) -> Unit,
    private val ask: () -> List<InetSocketAddress> = ::everyoneNear, private val every: Long = 3000,
) {
    private class Seen(val server: FoundServer, val at: Double, val isKnown: Boolean)

    private val seen = HashMap<Pair<String, Int>, Seen>()
    private var told: List<FoundServer>? = null
    @Volatile private var stopped = false
    private val threads = ArrayList<Thread>()

    fun start() {
        run("near") { askAround() }
        for ((host, port) in known.distinct()) run("known") { askKnown(host, port) }
    }

    fun stop() {
        stopped = true
        threads.forEach { it.interrupt() }
    }

    private fun run(name: String, once: () -> Unit) {
        threads += Thread({
            while (!stopped) {
                val begun = seconds()
                try { once() } catch (_: Exception) {}  // no network, perhaps, so try again later
                forget()
                try { Thread.sleep(maxOf(200L, every - ((seconds() - begun) * 1000).toLong())) } catch (_: InterruptedException) {}
            }
        }, "find-$name").apply { isDaemon = true; start() }
    }

    private fun askAround() = DatagramSocket().use { socket ->
        socket.broadcast = true
        val question = Json.write(mapOf("magic" to MAGIC, "reply_port" to socket.localPort)).toByteArray()
        for (to in ask()) try { socket.send(DatagramPacket(question, question.size, to)) } catch (_: IOException) {}
        val end = seconds() + LISTEN
        val answer = DatagramPacket(ByteArray(4096), 4096)
        while (!stopped) {
            socket.soTimeout = maxOf(1, ((end - seconds()) * 1000).toInt())
            if (seconds() >= end) break
            answer.length = 4096
            try { socket.receive(answer) } catch (_: SocketTimeoutException) { break }
            try {
                val message = Json.parseObject(String(answer.data, 0, answer.length, Charsets.UTF_8))
                if (message["magic"] == MAGIC) FoundServer.read(message, answer.address.hostAddress!!, message.int("tcp_port"))?.let { add(it, false) }
            } catch (_: Json.Bad) {}
        }
    }

    private fun askKnown(host: String, port: Int) = connect(host, port, 2500).use { socket ->
        socket.soTimeout = 2500
        socket.getOutputStream().write("{\"type\": \"info\"}\n".toByteArray())
        val answer = Json.parseObject(PackedLines(socket.getInputStream()).readLine() ?: return)
        if (answer["type"] == "info") FoundServer.read(answer, host, port)?.let { add(it, true) }
    }

    private fun add(server: FoundServer, isKnown: Boolean) {
        synchronized(seen) {
            if (seen.size >= 50 && server.host to server.port !in seen) return
            seen[server.host to server.port] = Seen(server, seconds(), isKnown)
        }
        update()
    }

    private fun forget() {
        synchronized(seen) { seen.values.removeAll { seconds() - it.at > 3.5 * maxOf(every / 1000.0, LISTEN) } }
        update()
    }

    private fun update() {
        val list = synchronized(seen) {
            // In the order of the known addresses first, so that the usual one is always on top.
            seen.values.sortedWith(compareBy({ !it.isKnown }, { known.indexOf(it.server.host to it.server.port) }, { it.server.host }))
                .distinctBy { it.server.id }.sortedWith(compareBy({ !it.isKnown }, { it.server.name.lowercase() })).map { it.server }
                .also { if (it == told || stopped) return; told = it }
        }
        tell(list)
    }

    companion object {
        const val PORT = 50000
        private const val MAGIC = "LASERTAG_DISCOVER_V1"
        private const val LISTEN = 1.0  // seconds

        /** Returns where to send a question that all computers on our networks are to get. */
        fun everyoneNear(): List<InetSocketAddress> {
            val networks = try {
                NetworkInterface.getNetworkInterfaces().toList().filter { it.isUp && !it.isLoopback }.flatMap { it.interfaceAddresses }
                    .filter { it.address is Inet4Address }.mapNotNull { it.broadcast }
            } catch (_: SocketException) { emptyList() }
            return (networks + InetAddress.getByName("255.255.255.255")).distinct().map { InetSocketAddress(it, PORT) }
        }
    }
}
