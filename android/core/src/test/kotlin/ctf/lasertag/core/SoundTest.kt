package ctf.lasertag.core

import org.junit.Assert.*
import org.junit.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.sin
import kotlin.math.sqrt

/** Mixes sounds into an array instead of a phone, and measures what reaches each ear. */
class SoundTest {
    private val game = File(System.getProperty("game"))
    private val sounds = Sounds { game.resolve("sounds/$it").readBytes() }
    private val noises = Noises(game.resolve("configs/noises.json").readText())
    private val rate = 48000

    private fun hiss(length: Int, seed: Long = 5) = java.util.Random(seed).let { r -> FloatArray(length) { 0.2f * r.nextGaussian().toFloat() } }

    private class Both(val left: DoubleArray, val right: DoubleArray)
    private fun Mixer.take(frames: Int): Both {
        val out = FloatArray(2 * (frames / Mixer.PIECE) * Mixer.PIECE)
        mix(out, out.size / 2)
        return Both(DoubleArray(out.size / 2) { out[2 * it].toDouble() }, DoubleArray(out.size / 2) { out[2 * it + 1].toDouble() })
    }

    /** Plays noise from some degrees to the right of straight ahead. */
    private fun from(degrees: Double, headphones: Boolean = true, strength: Double = 0.5, dull: Double = 0.0): Both {
        val m = Mixer(rate, sounds.rate); m.ears.headphones = headphones
        val r = Reach()
        m.ears.hear(sin(Math.toRadians(degrees)), cos(Math.toRadians(degrees)), strength, dull, r)
        m.play(hiss(sounds.rate), r, loop = true)
        m.take(4800)
        return m.take(24000)
    }

    private fun db(x: Double) = 10 * log10(x + 1e-15)
    private fun level(x: DoubleArray) = db(x.sumOf { it * it } / x.size)

    /** How loud a sound is around some frequency, in dB. */
    private fun around(x: DoubleArray, frequency: Double): Double {
        var sum = 0.0; val n = 1920
        for (start in 0..x.size - n step n) for (f in listOf(0.85, 0.95, 1.05, 1.15).map { it * frequency }) {
            var re = 0.0; var im = 0.0
            for (i in 0 until n) { val a = 2 * PI * f * i / rate; val w = 0.5 - 0.5 * cos(2 * PI * i / n); re += w * x[start + i] * cos(a); im += w * x[start + i] * sin(a) }
            sum += (re * re + im * im) / n
        }
        return db(sum / (x.size / n))
    }

    /** How much later the left ear hears it than the right one, in milliseconds. */
    private fun late(b: Both): Double {
        val best = (-60..60).maxBy { lag -> (100 until 12000).sumOf { b.left[it + lag] * b.right[it] } }
        return 1000.0 * best / rate
    }

    @Test fun leftAndRightWithHeadphones() {
        println("degrees   left dB  right dB  left later by ms   5 kHz left/right")
        for (a in listOf(-90, -45, -15, 0, 15, 45, 90, 135, 180)) from(a.toDouble()).let {
            println("%5d   %7.1f  %7.1f   %+6.2f   %7.1f %7.1f".format(a, level(it.left), level(it.right), late(it), around(it.left, 5000.0), around(it.right, 5000.0)))
        }
        val right = from(90.0); val left = from(-90.0); val front = from(0.0)
        assertEquals("round a head", 0.66, late(right), 0.03)
        assertEquals(-0.66, late(left), 0.03)
        assertEquals(0.0, late(front), 0.001)
        assertTrue("the near ear is louder", level(right.right) - level(right.left) > 8)
        assertTrue("above all in the treble", around(right.right, 5000.0) - around(right.left, 5000.0) > 14)
        assertEquals("the same the other way round", level(right.left), level(left.right), 0.2)
        assertEquals(level(front.left), level(front.right), 1e-6)
        assertTrue("a little to the side can be told", late(from(10.0)) >= 0.06)
    }

    @Test fun leftAndRightWithSpeakers() {
        val right = from(90.0, headphones = false); val some = from(20.0, headphones = false)
        println("speakers, 20 degrees: %.1f dB, 90 degrees: %.1f dB".format(level(some.right) - level(some.left), level(right.right) - level(right.left)))
        assertTrue(level(some.right) - level(some.left) > 4)
        assertTrue(level(right.right) - level(right.left) > 40)
        assertEquals(0.0, late(some), 0.001)
    }

    @Test fun frontAndBehind() {
        for (headphones in listOf(true, false)) {
            val front = from(0.0, headphones); val back = from(180.0, headphones)
            val low = around(front.left, 400.0) - around(back.left, 400.0); val high = around(front.left, 6000.0) - around(back.left, 6000.0)
            println("headphones $headphones: in front is louder by %.1f dB at 400 Hz, %.1f at 2 kHz, %.1f at 6 kHz".format(low, around(front.left, 2000.0) - around(back.left, 2000.0), high))
            assertTrue(low < 4); assertTrue(high > 12)
        }
    }

    @Test fun nearAndFarAndBehindAWall() {
        fun heard(metres: Double, wall: Double): Both { val h = noises.heard("shot", metres, wall); return from(0.0, true, h.strength, h.dull) }
        println("a shot at   level   6 kHz next to 400 Hz")
        for ((d, w) in listOf(1.0 to 0.0, 5.0 to 0.0, 10.0 to 0.0, 20.0 to 0.0, 50.0 to 0.0, 100.0 to 0.0, 10.0 to 1.0, 10.0 to 8.0)) heard(d, w).let {
            println("%4.0f m, %2.0f m of wall: %6.1f dB, %6.1f dB".format(d, w, level(it.left), around(it.left, 6000.0) - around(it.left, 400.0)))
        }
        val levels = listOf(1.0, 5.0, 10.0, 20.0, 50.0, 100.0).map { level(heard(it, 0.0).left) }
        assertEquals("further is quieter", levels.sortedDescending(), levels)
        val open = heard(10.0, 0.0); val shut = heard(10.0, 2.0)
        assertTrue(level(open.left) - level(shut.left) > 6)
        val lost = { b: Both -> around(b.left, 400.0) - around(b.left, 6000.0) }
        assertTrue("a wall takes the treble", lost(shut) - lost(open) > 20)
        assertTrue("and more of it than being behind you does", lost(shut) > lost(from(180.0)) + 8)
    }

    @Test fun everyNoiseHasASoundAndTheOtherWayRound() {
        assertEquals("but for the tunes of the show, which come from nowhere", noises.kinds.keys, sounds.effects.keys.filter { !it.startsWith("show_") }.toSet())
        for ((name, takes) in sounds.effects) for (x in takes) {
            val peak = x.maxOf { abs(it) }
            assertTrue("$name peaks at $peak", peak in 0.15f..0.95f)
            assertTrue("$name is not in the middle", abs(x.average()) < 0.01)
        }
    }

    @Test fun motorsRunOnWithoutAClick() {
        val m = Mixer(rate, sounds.rate); val r = Reach()
        m.ears.centre(0.5, r)
        m.play(sounds.effects.getValue("motor")[0], r, loop = true)
        m.take(9600)
        val x = m.take(6 * rate).left
        // The seam comes round every two seconds. Look at how sharply the wave bends there and anywhere else.
        fun bend(range: IntRange) = range.maxOf { abs(x[it - 1] - 2 * x[it] + x[it + 1]) }
        val seam = (2 * rate - 9600 + Mixer.PIECE - 200).let { bend(it..it + 400) }
        println("bends at the seam %.4f, elsewhere %.4f".format(seam, bend(1 until x.size - 1)))
        assertTrue(seam < bend(1..rate) * 1.05)
    }

    @Test fun nothingClicksWhenYouTurnOrItStops() {
        val m = Mixer(rate, sounds.rate); val r = Reach()
        val tone = FloatArray(sounds.rate) { 0.5f * sin(2 * PI * 200 * it / sounds.rate).toFloat() }
        fun at(a: Double) = m.ears.hear(sin(a), cos(a), 0.8, 0.0, r)
        at(0.0)
        val v = m.play(tone, r, loop = true)
        m.take(4800)
        val out = ArrayList<Double>()
        for (frame in 0 until 60) { at(frame * 0.4); m.move(v, r, 1.0); val b = m.take(384); out.addAll(b.left.toList()) }  // half a turn in 60 ms
        m.stop(v)
        out.addAll(m.take(960).left.toList())
        val steepest = 0.8 * 1.2 * 0.5 * 2 * PI * 200 / rate
        val worst = (1 until out.size).maxOf { abs(out[it] - out[it - 1]) }
        println("steepest step %.4f, that of the tone itself %.4f".format(worst, steepest))
        assertTrue(worst < 2.5 * steepest)
        assertEquals("silent at the end", 0.0, out.last(), 1e-6)
    }

    @Test fun manyLoudSoundsStayBelowTheLimit() {
        val m = Mixer(rate, sounds.rate); val r = Reach()
        val out = FloatArray(384 * 2); var peak = 0f
        for (frame in 0 until 1200) {
            for ((name, takes) in sounds.effects) if (name != "motor" && frame % 7 == name.length % 7) { m.ears.hear(sin(frame * 0.7), cos(frame * 0.7), 1.0, 0.0, r); m.play(takes[0], r) }
            m.mix(out, 384)
            peak = maxOf(peak, out.maxOf { abs(it) })
        }
        println("peak $peak, dropped ${m.dropped}")
        assertTrue(peak in 0.8f..0.9401f)
        repeat(1000) { m.mix(out, 384) }
        assertEquals("all is over", 0f, out.maxOf { abs(it) }, 0f)
        m.play(sounds.effects.getValue("shot")[0], r)
        m.mix(out, 384); m.mix(out, 384)
        assertTrue("and there is room again", out.maxOf { abs(it) } > 0.05f)
    }

    @Test fun musicMakesRoomAndHasNoSeam() {
        val n = sounds.music.getValue("hurry")
        val decoded = ShortArray(2 * (n + 12800)) { (12000 * sin(2 * PI * 125 * (it / 2) / sounds.rate)).toInt().toShort() }  // fits 1000 times
        for (missing in listOf(0, 1000)) {  // a decoder may leave out some of the beginning
            val m = Mixer(rate, sounds.rate); val r = Reach()
            m.song = sounds.song("hurry", decoded.copyOfRange(2 * missing, decoded.size))
            m.take(48000)
            val x = m.take(9 * rate).left
            val worst = (1 until x.size).maxOf { abs(x[it] - x[it - 1]) }
            val own = 12000 / 32768.0 * 2 * PI * 125 / rate
            assertEquals("no jump where it starts again", own, worst, 0.1 * own)
            val before = level(m.take(9600).left)
            m.ears.hear(1.0, 0.0, 1.0, 0.0, r)
            m.play(hiss(3 * sounds.rate), r, 1.0)
            m.take(24000)
            val under = around(m.take(24000).left, 125.0)
            m.take(4 * rate)
            val after = around(m.take(24000).left, 125.0)
            println("music alone at %.1f dB, %.1f dB lower under a loud noise".format(before, after - under))
            assertTrue(after - under > 4)
            m.song = null
            m.take(rate)
            assertEquals("faded out", 0.0, m.take(960).left.maxOf { abs(it) }, 0.0)
        }
    }

    @Test fun howLongItTakes() {
        val m = Mixer(rate, sounds.rate); val r = Reach(); val out = FloatArray(2 * 960)
        val long = hiss(40 * sounds.rate)
        for (i in 0 until 32) { m.ears.hear(sin(i.toDouble()), cos(i.toDouble()), 0.1, 0.2, r); m.play(long, r, 1.01, loop = true) }
        repeat(300) { m.mix(out, 960) }
        val begun = System.nanoTime()
        repeat(500) { m.mix(out, 960) }
        val share = (System.nanoTime() - begun) / 1e9 / 10.0
        println("32 sounds at once take %.1f %% of one processor core here".format(100 * share))
        assertTrue(share < 0.5)
    }

    @Test fun whichMusic() {
        fun phase(p: String, seconds: Double, over: Boolean = false) =
            Sounds.musicFor(Snapshot.parse(Json.parseObject("""{"time": 1, "match_over": $over, "rounds": {"phase": "$p", "seconds": $seconds}}""")))
        assertEquals("menu", Sounds.musicFor(null))
        assertEquals(listOf("break", null, "hurry", "break", "break"), listOf(phase("ready", 2.0), phase("live", 60.0), phase("live", 9.0), phase("over", 3.0), phase("complete", 0.0, true)))
        assertNull(Sounds.musicFor(Snapshot.parse(Json.parseObject("""{"time": 1}"""))))
    }

    @Test fun soundsAreEvenlyLoud() {
        // Nobody should have to guess whether a sound is quiet because it is far away or because it was made that way.
        for ((name, takes) in sounds.effects) {
            val x = takes[0]; val window = 1600
            val loudest = (0..maxOf(0, x.size - window) step 200).maxOf { s -> sqrt((s until minOf(x.size, s + window)).sumOf { x[it].toDouble() * x[it] } / window) }
            assertTrue("$name: %.1f dB".format(20 * log10(loudest)), 20 * log10(loudest) in -22.0..-5.0)
        }
    }
}
