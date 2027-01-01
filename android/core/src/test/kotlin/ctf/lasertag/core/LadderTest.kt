package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Test
import java.net.ServerSocket
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

class LadderTest {
    @Test fun secretsAreTheSameAsOnTheServer() {
        val s = Secret.of("abcd efgh jklm np23")!!  // worked out with game/ladder/accounts.py
        assertEquals("ABCD-EFGH-JKLM-NP23", s.code)
        assertEquals("dac59540494dc5162d1b20f3c4c47f24", s.label)
        assertEquals("85a5e12aa6cd8c88b762dfeda53cf284c83896568f5d59e92f47a85256c509d0", s.digest)
        assertEquals("4798d716cce10175727e0c022f61eb4f3919573baf5f15ea740de2039036fc95", s.answer("why?"))
        repeat(50) { val n = Secret.new(); assertEquals(n.digest, Secret.of(n.code.lowercase())!!.digest) }
        for (bad in listOf(null, "", "ABCD", "ABCD-EFGH-JKLM-NP2ß", "ABCD-EFGH-JKLM-NP234")) assertNull(Secret.of(bad))
    }

    private val you = """{"name": "Brave Badger", "young": false, "rounds": 3, "won": 1, "league": "Silver", "number": 1, "stars": 2, "of": 3, "progress": 0.4, "rating": 1210, "guess": true}"""

    /** A lobby that says [lines], each after hearing something, and keeps what it hears. */
    private fun talk(vararg lines: String, story: (Lobby, (Class<*>) -> LobbyState, LinkedBlockingQueue<Map<String, Any?>>) -> Unit) = ServerSocket(0).use { server ->
        val heard = LinkedBlockingQueue<Map<String, Any?>>(); val states = LinkedBlockingQueue<LobbyState>()
        thread(isDaemon = true) {
            try { server.accept().use { s ->
                val lines2 = s.getInputStream().bufferedReader(); val out = s.getOutputStream()
                for (l in lines) { heard.add(Json.parseObject(lines2.readLine())); out.write((l + "\n").toByteArray()) }
                while (true) heard.add(Json.parseObject(lines2.readLine() ?: break))
            } } catch (_: Exception) {}
        }
        val lobby = Lobby("127.0.0.1", server.localPort, Secret.of("ABCD-EFGH-JKLM-NP23")!!) { states.add(it) }
        lobby.start()
        story(lobby, { kind ->
            var s: LobbyState
            do { s = states.poll(10, TimeUnit.SECONDS) ?: throw AssertionError("no $kind, but ${lobby.state}") } while (!kind.isInstance(s))
            s
        }, heard)
        lobby.close()
    }

    @Test fun newPlayersChooseANameAndPlay() = talk(
        """{"type": "question", "question": "q", "known": false, "names": {"first": ["Tiny"], "last": ["Yeti"]}}""", """{"type": "home", "you": $you, "last": null, "group": null}""",
        """{"type": "wait"}""", """{"type": "go", "port": 50009, "ticket": "t", "map": "saltmarket", "attack": true}""",
    ) { lobby, next, heard ->
        val new = next(LobbyState.New::class.java) as LobbyState.New
        assertEquals(listOf("Tiny Yeti"), new.names.some(3).distinct())
        lobby.begin("Tiny Yeti", true)
        val home = next(LobbyState.Home::class.java) as LobbyState.Home
        assertEquals("Silver", home.you.league); assertEquals(6, home.you.total); assertEquals("1210?", home.you.rating.toString()); assertNull(home.last); assertNull(home.party)
        lobby.play()
        assertTrue((next(LobbyState.Home::class.java) as LobbyState.Home).waiting)
        lobby.play()
        val go = (next(LobbyState.Ready::class.java) as LobbyState.Ready).go
        assertEquals(50009, go.port); assertEquals("t", go.ticket); assertTrue(go.attack)
        val said = heard.toList()
        assertEquals(mapOf("type" to "ladder", "who" to "dac59540494dc5162d1b20f3c4c47f24"), said[0])
        assertEquals("new", said[1]["type"]); assertEquals(true, said[1]["young"]); assertEquals(64, (said[1]["digest"] as String).length)
    }

    @Test fun knownPlayersAnswerAndHearHowItWent() = talk(
        """{"type": "question", "question": "why?", "known": true}""",
        """{"type": "home", "you": $you, "last": {"won": 4, "lost": 2, "before": ${you.replace("\"stars\": 2", "\"stars\": 1")}, "after": $you}, "group": {"code": "WXYZ", "busy": true, "members": [{"name": "Brave Badger", "you": true}, {"name": "Tiny Yeti", "you": false}]}}""",
        """{"type": "names", "names": {"first": ["Tiny"], "last": ["Yeti"]}}""", """{"type": "sorry", "why": "busy"}""",
    ) { lobby, next, heard ->
        val home = next(LobbyState.Home::class.java) as LobbyState.Home
        assertEquals(1, home.last!!.after.total - home.last!!.before.total)
        assertEquals("WXYZ", home.party!!.code); assertTrue(home.party!!.busy); assertEquals(listOf(true, false), home.party!!.members.map { it.you })
        lobby.play()
        lobby.play()
        assertEquals("Your last match is not over yet", (next(LobbyState.Home::class.java) as LobbyState.Home).notice)
        assertEquals("Tiny Yeti", lobby.names!!.some(1).single())
        heard.take()
        assertEquals("4798d716cce10175727e0c022f61eb4f3919573baf5f15ea740de2039036fc95", heard.take()["answer"])
    }

    @Test fun aTeamIsAsStrongAsItsPlayersOnAverage() {
        fun team(vararg ratings: String) = Snapshot.parse(Json.parseObject("""{"players": [${ratings.joinToString { "{\"pid\": 1$it}" }}]}""")).players
        assertEquals(1101, Rating.of(team(""", "rating": 1000""", """, "rating": 1201, "guess": true""", "")))  // one is not known
        assertNull(Rating.of(team("", "")))
        assertNull(Rating.of(emptyList()))
    }

    @Test fun saysWhatIsWrong() {
        talk("""{"type": "question", "question": "q", "known": true}""", """{"type": "sorry", "why": "account"}""") { _, next, _ ->
            assertEquals("This code does not fit the account", (next(LobbyState.Lost::class.java) as LobbyState.Lost).why)
        }
        talk("""{"type": "refused", "why": "full"}""") { _, next, _ -> assertEquals("There is no ladder here", (next(LobbyState.Lost::class.java) as LobbyState.Lost).why) }
        talk("hello?") { _, next, _ -> assertEquals("This is not a ladder", (next(LobbyState.Lost::class.java) as LobbyState.Lost).why) }
    }

    @Test fun aMatchOnTheLadderIsPlayedOnce() = ServerSocket(0).use { server ->
        var hellos = 0; var ticket: Any? = null
        thread(isDaemon = true) {
            while (true) server.accept().use { s ->
                val hello = Json.parseObject(s.getInputStream().bufferedReader().readLine()); val out = s.getOutputStream()
                if (hello["type"] == "info") { out.write("{\"type\": \"info\", \"map\": \"flat\"}\n".toByteArray()); return@use }
                hellos++; ticket = hello["ticket"]
                out.write("{\"type\": \"welcome\", \"pid\": 1, \"team\": 1, \"gameplay\": {\"player_height\": 1.8}}\n".toByteArray())
                // The first time the connection breaks in the middle, and the second time the match has a winner.
                out.write("{\"type\": \"state\", \"time\": 5, \"players\": [], \"match_over\": ${hellos == 2}}\n".toByteArray())
                Thread.sleep(200)
            }
        }
        val text = java.io.File(System.getProperty("game")).resolve("configs/maps/reactor.json").readText()
        val client = GameClient("127.0.0.1", server.localPort, Visit("me", ticket = "abc")) { Arena.parse(text) }
        val over = LinkedBlockingQueue<Boolean>()
        client.onOver = { over.add(true) }
        client.start()
        assertEquals(true, over.poll(15, TimeUnit.SECONDS))
        assertEquals(Status.Over, client.status); assertEquals(2, hellos); assertEquals("abc", ticket)
    }
}
