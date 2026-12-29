package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.CopyOnWriteArrayList
import java.util.zip.Deflater
import kotlin.concurrent.thread
import kotlin.math.abs

/** How the app copes with connections that are packed, slow or uneven. */
class LinkTest {
    private val game = File(System.getProperty("game"))

    /** Packs lines as the server does: one stream, flushed after each. */
    private class Packer {
        private val zip = Deflater(6)
        fun line(text: String): ByteArray {
            val out = ByteArrayOutputStream(); val part = ByteArray(1000)
            zip.setInput((text + "\n").toByteArray())
            while (true) { val n = zip.deflate(part, 0, part.size, Deflater.SYNC_FLUSH); if (n == 0) break; out.write(part, 0, n) }
            return out.toByteArray()
        }
    }

    /** Fails instead of waiting when it is asked for bytes that have not been sent yet. */
    private class Arrived(private val bytes: ArrayDeque<ByteArray>) : InputStream() {
        override fun read(): Int = throw UnsupportedOperationException()
        override fun read(into: ByteArray, at: Int, most: Int): Int {
            val next = bytes.removeFirstOrNull() ?: throw AssertionError("would wait for more")
            val n = minOf(most, next.size)
            next.copyInto(into, at, 0, n)
            if (n < next.size) bytes.addFirst(next.copyOfRange(n, next.size))
            return n
        }
    }

    @Test fun handsOverEachLineAsSoonAsItIsThere() {
        val random = java.util.Random(5)
        val lines = List(300) { i -> "{\"n\": $i, \"é\": \"" + String(CharArray(random.nextInt(if (i % 50 == 0) 300_000 else 3000)) { 'a' + random.nextInt(26) }) + "\"}" }
        val packer = Packer(); val bytes = ArrayDeque<ByteArray>()
        val packed = PackedLines(Arrived(bytes))
        for (line in lines) { bytes.addLast(packer.line(line)); assertEquals(line, packed.readLine()) }
        assertTrue(packed.isPacked)
        // Several at once, and cut anywhere.
        val all = lines.take(40).map { packer.line(it) }.reduce { a, b -> a + b }
        var at = 0
        while (at < all.size) { val n = minOf(all.size - at, 1 + random.nextInt(900)); bytes.addLast(all.copyOfRange(at, at + n)); at += n }
        for (line in lines.take(40)) assertEquals(line, packed.readLine())
    }

    @Test fun readsServersThatDoNotPack() {
        val plain = PackedLines(ByteArrayInputStream("{\"a\": 1}\n{\"b\": \"é\"}\nrest".toByteArray()))
        assertEquals("{\"a\": 1}", plain.readLine()); assertEquals("{\"b\": \"é\"}", plain.readLine()); assertNull(plain.readLine())
        assertFalse(plain.isPacked)
        assertThrows(java.io.IOException::class.java) { PackedLines(ByteArrayInputStream(byteArrayOf(0x78, 0x11, 5, 5, 5, 5, 5))).readLine() }
    }

    @Test fun saysWhenTheConnectionIsUnsteady() {
        val s = Steadiness(); var now = 0.0
        fun run(seconds: Double, silent: (Double) -> Double = { 0.03 }, answer: Double = 0.1): Int? {
            var t = 0.0
            while (t < seconds) { t += 0.01; now += 0.01; s.update(now, 0.01, silent(t), answer) }
            return s.trouble
        }
        assertNull(run(5.0))
        assertNull("a short gap", run(0.65, { it }))
        assertNull(run(3.0))
        assertNotNull("a long one", run(1.2, { it }))
        assertNotNull("stays a while", run(1.5))
        assertNull(run(1.0))
        assertNull("one slow answer", run(0.5, answer = 0.6))
        assertNull(run(3.0))
        assertEquals("slow for some time", 600, run(6.0, answer = 0.62)!!)
        assertNull(run(5.0, answer = 0.3))
    }

    @Test fun keepsShowingMovementWithFewUpdates() {
        for ((spacing, most) in listOf(0.2 to 0.25, 0.4 to 1.5)) {
            val line = Timeline(most); var now = 0.0; var next = 0; var still = 0; var frames = 0; var last = 0.0
            while (now < 20.0) {
                now += 1 / 90.0
                while (next * spacing + 0.1 <= now) line.add(Snapshot.parse(mapOf("time" to 50.0 + next++ * spacing)), next * spacing + 0.1 - spacing)
                line.advance(now, 1 / 90.0)
                if (now > 8.0) { frames++; if (line.time - last < 0.3 / 90) still++ }
                last = line.time
            }
            assertTrue("$spacing: still for $still of $frames frames, ${line.delay} s late", still < 0.03 * frames)
        }
    }

    @Test fun notesPulls() {
        val arena = Arena.parse(game.resolve("configs/maps/reactor.json").readText())
        val rules = Rules(emptyMap()); val mover = PlayerMover(arena.blocks, rules)
        val p = Predictor(mover, ArenaFeatures(arena, mover.height))
        val start = arena.redBase + Vec(0.0, 0.0, 1.0)
        fun state(done: Int, x: Double) = OwnState(done, MoverState(x, start.y, start.z, 0.0, 0.0, 0.0, true, false), -1, 20)
        p.check(state(-1, start.x)); assertEquals(0, p.takePulls().size)
        repeat(60) { p.advance(1 / 60.0, 0.0, 1.0, 0.0, 0) }
        assertEquals(1.0, p.waitingFor, 0.03)
        p.check(state(10, start.x + 1.5))
        val pull = p.takePulls().single()
        assertTrue("${pull.metres}", pull.metres > 1.4); assertTrue(pull.moves in 47..51)
        assertEquals("only once", 0, p.takePulls().size)
        // Giving up on an answer, and then hearing where the server has you.
        repeat(130) { p.advance(1 / 60.0, 0.0, 1.0, 0.0, 0) }
        assertFalse(p.active); assertEquals(2.0, p.waitingFor, 1e-9)
        p.check(state(11, start.x))
        p.takePulls().single().let { assertEquals(120, it.moves); assertTrue(it.metres > 0.2) }
        // But not when it stopped because you were out.
        repeat(130) { p.advance(1 / 60.0, 0.0, 1.0, 0.0, 0) }
        p.stop(); p.check(state(12, start.x + 9.0))
        assertEquals(0, p.takePulls().size)
    }

    @Test fun keepsOnlyTheNewestNotes() {
        val file = File.createTempFile("notes", ".txt")
        val notes = Notes(file, 5000)
        for (i in 1..400) notes.add("note $i\nstill the same one")
        val text = notes.read()
        assertTrue(file.length() <= 5000)
        assertTrue(text.endsWith("note 400 still the same one\n")); assertFalse(text.contains("note 1 "))
        assertTrue(text.lines().dropLast(1).all { it.matches(Regex("\\d{4}-.* note \\d+ still the same one")) })
        assertTrue(notes.read(300).length <= 300)
        file.delete()
    }

    /** A packed server whose link can stand still, as one through a relay does now and then. */
    private class Server(val stall: (Double) -> Double) {
        val heard = CopyOnWriteArrayList<Map<String, Any?>>()
        val times = CopyOnWriteArrayList<Double>()
        val socket = ServerSocket(0)
        init {
            thread(isDaemon = true) { try { while (true) { val s = socket.accept(); thread(isDaemon = true) { try { serve(s) } catch (_: Exception) {} } } } catch (_: Exception) {} }
        }

        private fun serve(s: Socket) = s.use {
            val lines = s.getInputStream().bufferedReader(); val out = s.getOutputStream()
            val hello = Json.parseObject(lines.readLine()); heard.add(hello)
            if (hello["type"] == "info") { out.write("{\"type\": \"info\", \"map\": \"reactor\"}\n".toByteArray()); return@use }
            assertEquals(true, hello["packed"])
            val packer = Packer(); var done = -1
            out.write(packer.line("""{"type": "welcome", "pid": ${if (hello["spectator"] == true) null else 7}, "team": 0, "gameplay": {}}"""))
            thread(isDaemon = true) {
                try { while (true) { val m = Json.parseObject(lines.readLine() ?: break); heard.add(m)
                    m["data"].asMap()["moves"].asList().lastOrNull()?.let { done = (it.asList()[0] as Double).toInt() } } } catch (_: Exception) {}
            }
            val begun = seconds()
            for (i in 0 until 100_000) {
                val time = 1.7985e9 + i / 30.0 + 0.0123456789
                stall(seconds() - begun).let { if (it > 0) Thread.sleep((1000 * it).toLong()) }
                times.add(time)
                out.write(packer.line("""{"type": "state", "time": $time, "players": [{"pid": 7, "name": "me", "team": 0, "x": 0, "y": 0, "z": 50, "alive": true}],
                    "you": {"done": $done, "at": [${i % 90}, 0, 50, 0, 0, 0], "on_ground": false, "warped": false, "shot": -1, "ammo": 20}}""".replace("\n", " ")))
                Thread.sleep(33)
            }
        }
    }

    private fun play(server: Server, watch: Boolean, length: Double, each: (Match, Double) -> Unit): List<String> {
        val notes = CopyOnWriteArrayList<String>()
        val client = GameClient("127.0.0.1", server.socket.localPort, Visit("me", watch, note = { notes.add(it) })) { Arena.parse(game.resolve("configs/maps/${it.arena}.json").readText(), it.arena) }
        client.start()
        var match: Match? = null; val begun = seconds()
        while (seconds() < begun + length) {
            Thread.sleep(10)
            val s = client.session ?: continue
            val m = match ?: (if (watch) Spectator(s, Controls(), WatchControls()) else Game(s, Controls())).also { match = it }
            m.update(seconds(), 0.01)
            each(m, seconds() - s.joinedAt)
        }
        client.leave()
        assertNotNull("${client.status}", match)
        return notes
    }

    @Test fun playsOnWhenTheLinkStandsStill() {
        var stalled = false
        val server = Server { t -> if (t > 2.0 && !stalled) { stalled = true; 1.3 } else 0.0 }
        var before = 0; var during = 0; var after: Int? = 0
        val notes = play(server, watch = false, length = 8.0) { m, t ->
            val trouble = m.hud(seconds()).trouble
            if (t < 1.9 && trouble != null) before++
            if (t in 2.8..3.2 && trouble != null) during++
            if (t > 7.0) after = trouble
        }
        assertEquals(0, before); assertTrue("shown while it lasts", during > 5); assertNull("and gone afterwards", after)
        assertTrue("$notes", notes.any { it.matches(Regex("No updates for 1[34]\\d\\d ms")) })
        assertFalse("nowhere says where the server is", notes.any { "127.0.0.1" in it })
        val inputs = server.heard.filter { it["type"] == "input" }
        assertTrue("sends back the very same times", inputs.mapNotNull { it["seen"] as? Double }.let { it.size > 100 && it.all { t -> t in server.times } })
        // The server moved us about by itself, so there were pulls. Each is told once.
        val pulls = inputs.flatMap { it["pulled"].asList() }.map { it.asList().map { v -> v as Double } }
        assertTrue(pulls.isNotEmpty() && pulls.all { it.size == 3 && it[0] >= 0.2 })
        assertTrue(abs(pulls.size - notes.count { it.startsWith("Pulled back") }) <= 2)
        assertTrue("with how long it was quiet", pulls.any { it[2] > 1.2 })
    }

    @Test fun thoseWhoWatchSayWhatTheyHaveSeen() {
        val server = Server { 0.0 }
        play(server, watch = true, length = 2.0) { _, _ -> }
        val seen = server.heard.filter { it["type"] == "seen" }.map { it["seen"] as Double }
        assertTrue("${seen.size}", seen.size > 30)
        assertEquals("one for each update, in order", server.times.take(seen.size), seen)
        assertEquals(0, server.heard.count { it["type"] == "input" })
    }
}
