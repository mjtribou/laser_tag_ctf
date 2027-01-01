package ctf.lasertag.core

import java.util.Random
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/** The sounds that tools/make_sounds.py has made, ready to play. */
class Sounds(read: (String) -> ByteArray) {
    private val list = Json.parseObject(read("sounds.json").toString(Charsets.UTF_8))
    val rate = list.int("rate")
    val effects: Map<String, List<FloatArray>> = list["effects"].asMap().mapValues { (name, takes) ->
        List((takes as Double).toInt()) { wav(read("${name}_${it + 1}.wav")) }
    }
    /** How many samples a piece of music has before it starts again. */
    val music: Map<String, Int> = list["music"].asMap().mapValues { (_, n) -> (n as Double).toInt() }

    /** Cuts one round of a loop out of a decoded piece of music, which goes on for a while on both sides of it. */
    fun song(name: String, decoded: ShortArray): Song {
        val length = 2 * music.getValue(name); val lead = 2 * list.int("lead")
        // Any part of this length will do, so it does not matter if a decoder left out some of the beginning.
        val from = min(lead, max(0, decoded.size - length))
        require(decoded.size >= length) { "the music '$name' is too short" }
        return Song(decoded.copyOfRange(from, from + length), rate)
    }

    companion object {
        /** Reads a WAV file with one channel of 16-bit samples. */
        fun wav(b: ByteArray): FloatArray {
            fun int(at: Int) = (b[at].toInt() and 255) or (b[at + 1].toInt() and 255 shl 8) or (b[at + 2].toInt() and 255 shl 16) or (b[at + 3].toInt() shl 24)
            var at = 12
            while (String(b, at, 4, Charsets.US_ASCII) != "data") at += 8 + int(at + 4)
            return FloatArray(int(at + 4) / 2) { ((b[at + 8 + 2 * it].toInt() and 255) or (b[at + 9 + 2 * it].toInt() shl 8)) / 32768f }
        }

        /** Returns which music fits what is going on, if any. There is none while there is something to listen for. */
        fun musicFor(s: Snapshot?): String? {
            val r = s?.rounds
            return when {
                s == null -> "menu"
                s.matchOver -> "break"
                r == null -> null
                r.phase != "live" -> "break"
                r.seconds <= HURRY -> "hurry"
                else -> null
            }
        }

        private const val HURRY = 10.0  // seconds
    }
}

/** Plays a match: puts every noise where it was, as heard from where you are. Call [update] once a frame. */
class Listening(private val sounds: Sounds, private val noises: Noises, private val mixer: Mixer) {
    private class Motor { var voice = -1; var wall = 0.0; var checked = 0.0; var seen = 0.0 }
    private val motors = HashMap<Int, Motor>()
    private var ownVoice = -1
    private val random = Random()
    private val takes = HashMap<String, Int>()
    private val reach = Reach()
    /** Sounds that go on while you turn: what is playing under each number. */
    private class Placed(val kind: String, val at: Vec, val wall: Double, val much: Double, val pitch: Double)
    private val placed = arrayOfNulls<Placed>(Mixer.VOICES)
    private val hum = sounds.effects.getValue("motor")[0]

    /** Silences all that goes on. */
    fun stop() {
        for (m in motors.values) mixer.stop(m.voice)
        motors.clear()
        mixer.stop(ownVoice)
        ownVoice = -1
    }

    fun update(now: Double, m: Match) {
        val from = m.listener ?: return
        for ((voice, p) in placed.withIndex()) {
            if (p == null) continue
            if (!mixer.plays(voice)) { placed[voice] = null; continue }
            place(p.kind, p.at, from, p.wall, p.much)
            mixer.move(voice, reach, p.pitch)
        }
        for (n in m.noises) play(n, from, m)
        roll(now, from, m)
    }

    private fun play(n: Noise, from: Camera, m: Match) {
        val clips = sounds.effects[n.kind] ?: return
        val own = n.pid != null && (n.pid == m.pid || n.pid == m.inside) && n.kind in OWN
        val at = n.at
        var wall = 0.0
        if (at == null || own) {
            val loud = if (n.kind in noises.kinds) noises.heard(n.kind, 0.0, 0.0, n.much).strength else TUNE  // as in the show
            mixer.ears.centre(loud * (if (own) OWN.getValue(n.kind) else 1.0), reach)
        } else {
            wall = wall(m, from, at)
            place(n.kind, at, from, wall, n.much)
        }
        if (reach.loud <= 0f) return
        val take = ((takes[n.kind] ?: -1) + 1) % clips.size
        takes[n.kind] = take
        val pitch = when (n.kind) {
            "capturing" -> 2.0.pow(2 * n.much - 1.5)  // goes up as time runs out
            in SHOTS, "wall_hit", "robot_hit", "bounce", "landing" -> 0.96 + 0.08 * random.nextDouble()
            else -> 1.0
        }
        val voice = mixer.play(clips[take], reach, pitch)
        if (voice >= 0) placed[voice] = if (at == null || own) null else Placed(n.kind, at, wall, n.much, pitch)
    }

    /** Works out how a noise gets to you, into [reach]. */
    private fun place(kind: String, at: Vec, from: Camera, wall: Double, much: Double) {
        val d = at - from.eye
        val far = d.length()
        val heard = noises.heard(kind, far, wall, much)
        if (far < 0.05) return mixer.ears.centre(heard.strength, reach)
        val yaw = Math.toRadians(from.yaw)
        val ahead = Vec.forward(yaw, Math.toRadians(from.pitch))
        // Within arm's length there is no telling which side it is on.
        val sure = min(1.0, far / 0.7) / far
        mixer.ears.hear(
            (d.x * Math.cos(yaw) + d.y * Math.sin(yaw)) * sure, (d.x * ahead.x + d.y * ahead.y + d.z * ahead.z) * sure,
            heard.strength, heard.dull, reach,
        )
    }

    private fun wall(m: Match, from: Camera, at: Vec) = if (m is Spectator && m.fromAbove) 0.0 else Noises.wallBetween(m.arena.blocks, from.eye, at)

    // ---------- Motors ----------
    private fun roll(now: Double, from: Camera, m: Match) {
        for (p in m.players) {
            if (p.state.pid == m.inside) continue  // below, as your own
            val motor = m.motors[p.state.pid] ?: continue
            val mine = motors.getOrPut(p.state.pid) { Motor() }
            mine.seen = now
            val fresh = mine.voice < 0
            // Its head is the last to go behind a wall. Look a few times a second, not all at the same moment.
            val at = p.at + Vec(0.0, 0.0, 0.5)
            if (motor.much > 0.0 && now - mine.checked > 0.08 && (at - from.eye).length() < MOTOR_REACH) { mine.wall = wall(m, from, at); mine.checked = now }
            place("motor", at, from, mine.wall, motor.much)
            val pitch = speedOf(motor.much) + 0.013 * (p.state.pid * 7 % 9 - 4)
            if (!fresh) mixer.move(mine.voice, reach, pitch)
            else if (reach.loud > 0f) mine.voice = begin(reach, pitch)
            if (reach.loud <= 0f && !fresh) { mixer.stop(mine.voice); mine.voice = -1 }
        }
        if (motors.values.any { it.seen != now }) motors.values.removeAll { (it.seen != now).also { gone -> if (gone) mixer.stop(it.voice) } }

        // Your own is felt more than heard, so that it does not cover the treble of others.
        mixer.ears.centre(noises.heard("motor", 0.0, 0.0, m.ownMotor).strength * OWN.getValue("motor"), reach, dull = 0.5)
        if (reach.loud <= 0f) { mixer.stop(ownVoice); ownVoice = -1 }
        else if (ownVoice < 0) ownVoice = begin(reach, speedOf(m.ownMotor))
        else mixer.move(ownVoice, reach, speedOf(m.ownMotor))
    }

    private fun begin(reach: Reach, pitch: Double): Int {
        val voice = mixer.play(hum, reach, pitch, loop = true, from = random.nextInt(hum.size))
        if (voice >= 0) placed[voice] = null
        return voice
    }

    private companion object {
        const val MOTOR_REACH = 32.0
        const val TUNE = 0.8  // how loud sounds are that only say something to the player
        /** How loud your own noises are to yourself, next to those of someone right beside you. */
        val SHOTS = Blaster.entries.map { it.noise }
        val OWN = SHOTS.associateWith { 0.5 } + mapOf("motor" to 0.15, "landing" to 0.6, "launch" to 0.8, "portal" to 0.8, "throw" to 0.8, "reload" to 0.7, "out" to 0.8)

        /** The faster it turns, the higher it sings. */
        fun speedOf(much: Double) = 0.72 + 0.38 * much.pow(0.37)
    }
}
