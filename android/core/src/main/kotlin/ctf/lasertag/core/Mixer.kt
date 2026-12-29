package ctf.lasertag.core

import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicIntegerArray
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/** A piece of music: two channels in turn, from its start to where it starts again. */
class Song(val samples: ShortArray, val rate: Int)

/**
 * Adds up all sounds for both ears.
 *
 * The game starts and moves sounds from one thread, and the sound card's thread calls [mix]. They
 * only share a queue, so neither ever waits for the other, and mixing makes no new objects.
 */
class Mixer(private val rate: Int, private val soundRate: Int) {
    val ears = Ears(rate)
    @Volatile var effects = 1f
    @Volatile var music = 1f
    /** What to play in the background. A change fades over. */
    @Volatile var song: Song? = null

    // ---------- For the game ----------
    private class Order { var voice = 0; var what = 0; var sound: FloatArray? = null; var loop = false; var step = 0f; var from = 0; val reach = Reach() }
    private val orders = Array(256) { Order() }
    private val written = AtomicInteger()
    private val read = AtomicInteger()
    private val busy = AtomicIntegerArray(VOICES)
    private val strengths = FloatArray(VOICES)
    private val looping = BooleanArray(VOICES)
    /** Sounds that were left out, as there were too many louder ones. */
    var dropped = 0
        private set

    private inline fun tell(fill: (Order) -> Unit): Boolean {
        val at = written.get()
        if (at - read.get() >= orders.size) { dropped++; return false }
        fill(orders[at and (orders.size - 1)])
        written.set(at + 1)
        return true
    }

    /** Starts a sound, and returns its number, or -1 if there are too many louder ones. */
    fun play(sound: FloatArray, reach: Reach, pitch: Double = 1.0, loop: Boolean = false, from: Int = 0): Int {
        var voice = -1
        for (i in 0 until VOICES) if (busy.get(i) == 0) { voice = i; break }
        if (voice < 0) {
            if (loop) { dropped++; return -1 }  // only ever in a free place, so that nothing else can come in its place
            for (i in 0 until VOICES) if (!looping[i] && (voice < 0 || strengths[i] < strengths[voice])) voice = i
            if (voice < 0 || strengths[voice] >= reach.loud) { dropped++; return -1 }
        }
        busy.set(voice, 1)
        val told = tell {
            it.voice = voice; it.what = START; it.sound = sound; it.loop = loop; it.from = from
            it.step = (pitch * soundRate / rate).toFloat(); it.reach.copy(reach)
        }
        if (!told) { busy.set(voice, 0); return -1 }
        strengths[voice] = reach.loud; looping[voice] = loop
        return voice
    }

    /** Returns whether a sound is still going on. */
    fun plays(voice: Int) = busy.get(voice) != 0

    /** Moves a sound that goes on, or changes its pitch. */
    fun move(voice: Int, reach: Reach, pitch: Double) {
        if (voice < 0) return
        strengths[voice] = reach.loud
        tell { it.voice = voice; it.what = MOVE; it.step = (pitch * soundRate / rate).toFloat(); it.reach.copy(reach) }
    }

    /** Lets a sound fade away. */
    fun stop(voice: Int) {
        if (voice < 0) return
        looping[voice] = false
        tell { it.voice = voice; it.what = STOP }
    }

    // ---------- For the sound card ----------
    private class Voice(lateLength: Int) {
        var sound: FloatArray? = null
        var loop = false
        var at = 0.0
        var step = 0f; var wantedStep = 0f
        val now = Reach(); val wanted = Reach()
        var leaving = false  // fade out within this piece
        // What starts here once the old sound has gone.
        var next: FloatArray? = null; var nextLoop = false; var nextStep = 0f; var nextFrom = 0; val nextReach = Reach()
        // What the filters remember.
        var wall1 = 0f; var wall2 = 0f; var front1 = 0f; var front2 = 0f; var shadeL = 0f; var shadeR = 0f
        val late = FloatArray(lateLength); var write = 0

        fun begin(s: FloatArray, l: Boolean, st: Float, from: Int, r: Reach) {
            sound = s; loop = l; at = (from % s.size).toDouble(); step = st; wantedStep = st
            now.copy(r); wanted.copy(r)
            leaving = false; next = null
            wall1 = 0f; wall2 = 0f; front1 = 0f; front2 = 0f; shadeL = 0f; shadeR = 0f
            late.fill(0f)
        }
    }

    private val lateLength = Integer.highestOneBit(ears.mostLate + 2) * 2
    private val voices = Array(VOICES) { Voice(lateLength) }
    private val glide = (1.0 - exp(-PIECE / (0.012 * rate))).toFloat()
    private val quieter = exp(-PIECE / (0.35 * rate)).toFloat()
    private val fade = (PIECE / (0.5 * rate)).toFloat()  // of the music, for each piece
    private val sum = FloatArray(2 * PIECE)
    private val held = FloatArray(2 * PIECE)  // the piece before, to see loud ones coming
    private var heldNeeds = 1f
    private var gain = 1f
    private var effectsNow = 1f
    private var crowd = 0f  // how loud the effects are, to make room for them

    private class Deck { var song: Song? = null; var at = 0.0; var loud = 0f; var wanted = 0f }
    private var deck = Deck()
    private var oldDeck = Deck()
    private var musicNow = 1f

    /** Fills [out] with the next [frames] for left and right in turn. That has to be a multiple of [PIECE]. */
    fun mix(out: FloatArray, frames: Int) {
        require(frames % PIECE == 0) { "mix whole pieces" }
        for (start in 0 until frames step PIECE) {
            takeOrders()
            sum.fill(0f)
            for (i in 0 until VOICES) if (voices[i].sound != null) add(i, voices[i])
            finish(out, 2 * start)
        }
    }

    private fun takeOrders() {
        val end = written.get()
        var at = read.get()
        while (at != end) {
            val o = orders[at and (orders.size - 1)]
            val v = voices[o.voice]
            when (o.what) {
                START -> if (v.sound == null) v.begin(o.sound!!, o.loop, o.step, o.from, o.reach) else {
                    v.leaving = true
                    v.next = o.sound; v.nextLoop = o.loop; v.nextStep = o.step; v.nextFrom = o.from; v.nextReach.copy(o.reach)
                }
                MOVE -> if (v.next != null) v.nextReach.copy(o.reach) else { v.wanted.copy(o.reach); v.wantedStep = o.step }
                STOP -> if (v.next != null) v.next = null else v.leaving = true
            }
            o.sound = null
            at++
        }
        read.set(at)
    }

    /** Adds one sound to this piece. */
    private fun add(index: Int, v: Voice) {
        val sound = v.sound!!; val size = sound.size
        val n = v.now
        val loud0 = n.loud; val left0 = n.left * loud0; val right0 = n.right * loud0
        val open0 = n.open; val ahead0 = n.ahead; val shadeL0 = n.leftShade; val shadeR0 = n.rightShade
        val lateL0 = n.leftLate; val lateR0 = n.rightLate; val step0 = v.step
        if (v.leaving) n.loud = 0f else { n.near(v.wanted, glide); v.step += (v.wantedStep - v.step) * glide }
        // Everything changes evenly over the piece, so that nothing clicks.
        val by = 1f / PIECE
        val leftBy = (n.left * n.loud - left0) * by; val rightBy = (n.right * n.loud - right0) * by
        val openBy = (n.open - open0) * by; val aheadBy = (n.ahead - ahead0) * by
        val shadeLBy = (n.leftShade - shadeL0) * by; val shadeRBy = (n.rightShade - shadeR0) * by
        val lateLBy = (n.leftLate - lateL0) * by; val lateRBy = (n.rightLate - lateR0) * by; val stepBy = (v.step - step0) * by

        val late = v.late; val mask = late.size - 1
        val aheadShare = ears.aheadShare; val shadeShare = ears.shadeShare
        var at = v.at; var write = v.write
        var wall1 = v.wall1; var wall2 = v.wall2; var front1 = v.front1; var front2 = v.front2; var sL = v.shadeL; var sR = v.shadeR
        var over = false
        for (k in 0 until PIECE) {
            val i = at.toInt()
            if (i >= size) {
                over = true
                // The far ear still has a little to hear, but that is next to nothing by now.
                break
            }
            val f = (at - i).toFloat()
            // A smooth curve through the samples around it.
            val b = sound[i]
            val a: Float; val c: Float; val d: Float
            if (v.loop) {
                a = sound[if (i == 0) size - 1 else i - 1]; c = sound[if (i + 1 < size) i + 1 else i + 1 - size]; d = sound[if (i + 2 < size) i + 2 else i + 2 - size]
            } else {
                a = if (i == 0) 0f else sound[i - 1]; c = if (i + 1 < size) sound[i + 1] else 0f; d = if (i + 2 < size) sound[i + 2] else 0f
            }
            var x = b + 0.5f * f * (c - a + f * (2f * a - 5f * b + 4f * c - d + f * (3f * (b - c) + d - a)))
            at += step0 + stepBy * k
            if (v.loop && at >= size) at -= size

            val open = open0 + openBy * k; val ahead = ahead0 + aheadBy * k
            wall1 += (x - wall1) * open; wall2 += (wall1 - wall2) * open; x = wall2
            front1 += (x - front1) * aheadShare; x = front1 + (x - front1) * ahead
            front2 += (x - front2) * aheadShare; x = front2 + (x - front2) * ahead
            late[write] = x
            val lateL = lateL0 + lateLBy * k; val lateR = lateR0 + lateRBy * k
            val iL = lateL.toInt(); val iR = lateR.toInt(); val fL = lateL - iL; val fR = lateR - iR
            var l = late[(write - iL) and mask]; l += (late[(write - iL - 1) and mask] - l) * fL
            var r = late[(write - iR) and mask]; r += (late[(write - iR - 1) and mask] - r) * fR
            write = (write + 1) and mask
            sL += (l - sL) * shadeShare; sR += (r - sR) * shadeShare
            sum[2 * k] += (sL + (l - sL) * (shadeL0 + shadeLBy * k)) * (left0 + leftBy * k)
            sum[2 * k + 1] += (sR + (r - sR) * (shadeR0 + shadeRBy * k)) * (right0 + rightBy * k)
        }
        v.at = at; v.write = write
        v.wall1 = wall1; v.wall2 = wall2; v.front1 = front1; v.front2 = front2; v.shadeL = sL; v.shadeR = sR
        if (!over && !v.leaving) return
        val next = v.next
        if (next != null) v.begin(next, v.nextLoop, v.nextStep, v.nextFrom, v.nextReach)
        else { v.sound = null; v.leaving = false; busy.set(index, 0) }
    }

    /** Puts the music under the effects, and keeps the whole below what the sound card can do. */
    private fun finish(out: FloatArray, start: Int) {
        val effects0 = effectsNow
        effectsNow += (effects - effectsNow) * glide
        var peak = 0f
        for (k in 0 until PIECE) {
            val e = effects0 + (effectsNow - effects0) * k / PIECE
            sum[2 * k] *= e; sum[2 * k + 1] *= e
            peak = max(peak, max(abs(sum[2 * k]), abs(sum[2 * k + 1])))
        }
        crowd = max(peak, crowd * quieter)
        val wanted = song
        if (wanted !== deck.song) {
            val free = oldDeck
            oldDeck = deck; oldDeck.wanted = 0f
            deck = free
            deck.song = wanted; deck.at = 0.0; deck.loud = 0f; deck.wanted = 1f
        }
        val music0 = musicNow
        musicNow += (music * (1f - 0.65f * min(1f, crowd / 0.35f)) - musicNow) * glide * 0.4f
        play(deck, music0); play(oldDeck, music0)

        var most = 0f
        for (v in sum) most = max(most, abs(v))
        val needs = if (most > CEILING) CEILING / most else 1f
        // The piece before goes out now. Be quiet enough by its end for the one that follows.
        val gain0 = gain
        gain = min(min(heldNeeds, needs), gain0 + (1f - gain0) * 0.02f)
        for (k in 0 until PIECE) {
            val g = gain0 + (gain - gain0) * k / PIECE
            out[start + 2 * k] = held[2 * k] * g; out[start + 2 * k + 1] = held[2 * k + 1] * g
        }
        sum.copyInto(held)
        heldNeeds = needs
    }

    private fun play(d: Deck, loud0: Float) {
        val s = d.song ?: return
        val size = s.samples.size / 2
        val before = d.loud
        d.loud += (d.wanted - d.loud).coerceIn(-fade, fade)
        val step = s.rate.toDouble() / rate
        if (before > 0f || d.loud > 0f) for (k in 0 until PIECE) {
            val i = d.at.toInt(); val f = (d.at - i).toFloat(); val j = if (i + 1 < size) i + 1 else 0
            val g = (loud0 + (musicNow - loud0) * k / PIECE) * (before + (d.loud - before) * k / PIECE) / 32768f
            sum[2 * k] += (s.samples[2 * i] + (s.samples[2 * j] - s.samples[2 * i]) * f) * g
            sum[2 * k + 1] += (s.samples[2 * i + 1] + (s.samples[2 * j + 1] - s.samples[2 * i + 1]) * f) * g
            d.at += step
            if (d.at >= size) d.at -= size
        }
        if (d.loud <= 0f && d.wanted <= 0f) d.song = null
    }

    companion object {
        const val PIECE = 96  // frames
        const val VOICES = 48
        private const val CEILING = 0.94f
        private const val START = 0
        private const val MOVE = 1
        private const val STOP = 2
    }
}
