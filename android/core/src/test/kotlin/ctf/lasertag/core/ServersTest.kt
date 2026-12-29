package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Test
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetSocketAddress
import java.net.ServerSocket
import kotlin.concurrent.thread

class ServersTest {
    private fun about(name: String, id: String = "", people: Int = 0, code: Boolean = false) = mapOf(
        "name" to name, "stats" to mapOf("id" to id, "code" to code, "map" to mapOf("name" to "warp_works"), "players" to mapOf("humans" to people, "max" to 10)),
    )

    /** Answers on UDP as a server on the local network does. */
    private fun near(vararg answers: String) = DatagramSocket(0).also { s ->
        thread(isDaemon = true) {
            val got = DatagramPacket(ByteArray(2000), 2000)
            try {
                while (true) {
                    s.receive(got)
                    val question = Json.parseObject(String(got.data, 0, got.length))
                    assertEquals("LASERTAG_DISCOVER_V1", question["magic"])
                    for (a in answers) a.toByteArray().let { s.send(DatagramPacket(it, it.size, got.address, question.int("reply_port"))) }
                }
            } catch (_: Exception) {}
        }
    }

    private fun known(answer: String) = ServerSocket(0).also { s ->
        thread(isDaemon = true) {
            try { while (true) s.accept().use { it.getInputStream().bufferedReader().readLine(); it.getOutputStream().write((answer + "\n").toByteArray()) } } catch (_: Exception) {}
        }
    }

    private fun answer(about: Map<String, Any?>, port: Int) = Json.write(about + mapOf("magic" to "LASERTAG_DISCOVER_V1", "tcp_port" to port))

    @Test fun listsServersNearbyAndKnownOnes() {
        val talon = known(Json.write(about("talon", "t1", 3, true) + ("type" to "info")))
        val udp = near(answer(about("grizzly", "g1", 1), 50008), "nonsense", "[]", answer(about("talon", "t1", 3, true), 50007), answer(about("", "x"), 5), answer(about("bad", "y"), 0), "{\"magic\": \"other\"}")
        var list = emptyList<FoundServer>()
        val finder = ServerFinder(listOf("127.0.0.1" to talon.localPort, "127.0.0.1" to 1), { list = it }, { listOf(InetSocketAddress("127.0.0.1", udp.localPort)) }, 400)
        finder.start()
        fun wait(what: String, test: () -> Boolean) { val end = seconds() + 20; while (!test()) { assertTrue("$what: $list", seconds() < end); Thread.sleep(20) } }
        wait("both") { list.size == 2 && list[0].port == talon.localPort }
        assertEquals("the known one first, and only once", listOf("talon", "grizzly"), list.map { it.name })
        assertEquals("Warp works · 3 players · join code", list[0].about)
        assertEquals("Warp works · 1 player", list[1].about)
        assertEquals("127.0.0.1" to 50008, list[1].host to list[1].port)
        talon.close()
        wait("found nearby once it is gone from its known address") { list.map { it.name to it.port } == listOf("grizzly" to 50008, "talon" to 50007) }
        udp.close()
        wait("those who are gone are forgotten") { list.isEmpty() }
        finder.stop()
    }

    @Test fun showsNothingStrange() {
        val s = FoundServer.read(Json.parseObject(Json.write(about("  Evil\u0000\n\u202e" + "x".repeat(99), people = 10))), "10.0.0.5", 50007)!!
        assertEquals("Evil" + "x".repeat(28), s.name); assertEquals("10.0.0.5:50007", s.id); assertEquals("Warp works · full", s.about)
        assertNull(FoundServer.read(emptyMap(), "10.0.0.5", 50007))
        assertNotNull("one that says little", FoundServer.read(mapOf("name" to "a", "stats" to 5.0), "10.0.0.5", 50007))
    }

    /** Looks for real servers for a while: LASER_TAG_LOOK=8 ./gradlew :core:test --tests '*looksAround' -i */
    @Test fun looksAround() {
        val time = System.getenv("LASER_TAG_LOOK")?.toLongOrNull() ?: return
        val finder = ServerFinder(emptyList(), { println("FOUND " + it.joinToString { s -> "${s.name} (${s.about}) at ${s.host}:${s.port}" }) })
        finder.start(); Thread.sleep(time * 1000); finder.stop()
    }

    @Test fun asksEveryNetwork() {
        val to = ServerFinder.everyoneNear()
        assertTrue(to.isNotEmpty() && to.all { it.port == 50000 } && to.any { it.address.hostAddress == "255.255.255.255" })
    }
}
