package ctf.lasertag.app

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.Handler
import android.os.Looper
import android.os.Process
import ctf.lasertag.core.Listening
import ctf.lasertag.core.Mixer
import ctf.lasertag.core.Noises
import ctf.lasertag.core.Song
import ctf.lasertag.core.Sounds
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap

/**
 * Plays all sounds of the app. There is one for the menu and the game together, so that the music
 * goes on from one to the other.
 *
 * It mixes everything itself (see [Mixer]) and hands Android the finished sound for both ears.
 * Android's own SoundPool can only make a sound louder on one side, which does not tell front from
 * behind, and its Spatializer is for films.
 */
class Speaker private constructor(private val context: Context, private val note: (String) -> Unit) {
    private val manager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val rate = manager.getProperty(AudioManager.PROPERTY_OUTPUT_SAMPLE_RATE)?.toIntOrNull() ?: 48000
    private val songs = ConcurrentHashMap<String, Song>()
    @Volatile private var mixer: Mixer? = null
    /** What plays a match, or null while the sounds are still being read. Only for the thread that draws. */
    @Volatile var listening: Listening? = null
        private set

    init { Thread({ load() }, "sounds").apply { priority = Thread.MIN_PRIORITY + 1; start() } }

    private fun load() {
        try {
            val sounds = Sounds { name -> context.assets.open("sounds/$name").use { it.readBytes() } }
            val noises = Noises(context.assets.open("configs/noises.json").use { it.readBytes().toString(Charsets.UTF_8) })
            val m = Mixer(rate, sounds.rate)
            mixer = m
            listening = Listening(sounds, noises, m)
            Handler(Looper.getMainLooper()).post { settingsChanged(); if (wanted) start() }
            for (name in sounds.music.keys) {
                songs[name] = sounds.song(name, decode("sounds/music_$name.ogg"))
                playMusic(playing)
            }
        } catch (e: Exception) {
            note("No sound: $e")
        }
    }

    /** Turns a compressed piece of music into samples. */
    private fun decode(name: String): ShortArray {
        val extractor = MediaExtractor()
        context.assets.openFd(name).use { extractor.setDataSource(it.fileDescriptor, it.startOffset, it.length) }
        val format = extractor.getTrackFormat(0)
        extractor.selectTrack(0)
        val codec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
        var out = ShortArray(1 shl 20); var size = 0
        try {
            codec.configure(format, null, null, 0)
            codec.start()
            val info = MediaCodec.BufferInfo(); var fed = false
            while (true) {
                if (!fed) codec.dequeueInputBuffer(5000).let { i ->
                    if (i < 0) return@let
                    val n = extractor.readSampleData(codec.getInputBuffer(i)!!, 0)
                    if (n < 0) { codec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); fed = true }
                    else { codec.queueInputBuffer(i, 0, n, extractor.sampleTime, 0); extractor.advance() }
                }
                val i = codec.dequeueOutputBuffer(info, 5000)
                if (i < 0) continue
                val from = codec.getOutputBuffer(i)!!.apply { position(info.offset); limit(info.offset + info.size) }.order(ByteOrder.nativeOrder()).asShortBuffer()
                val n = from.remaining()
                if (size + n > out.size) out = out.copyOf(maxOf(2 * out.size, size + n))
                from.get(out, size, n)
                size += n
                codec.releaseOutputBuffer(i, false)
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return out.copyOf(size)
            }
        } finally {
            codec.release()
            extractor.release()
        }
    }

    // ---------- Music and settings ----------
    @Volatile private var playing: String? = null
    @Volatile private var othersPlay = false

    /** Sets which music to play, or none. Leaves it out if you are listening to your own. */
    fun playMusic(name: String?) {
        playing = name
        mixer?.song = if (name == null || othersPlay) null else songs[name]
    }

    /** Call when the player has changed how loud things should be. */
    fun settingsChanged() {
        val m = mixer ?: return
        val settings = Settings(context)
        // An ear hears a tenth of the power as half as loud, so do not let the sliders do their work in the last bit.
        fun loud(percent: Int) = if (settings.sound) (percent / 100f).let { it * it } else 0f
        m.effects = loud(settings.effectsVolume) * 1.3f
        m.music = loud(settings.musicVolume)
        m.ears.headphones = when (settings.listenWith) { 1 -> true; 2 -> false; else -> onHead }
    }

    // ---------- Coming and going ----------
    private var wanted = false
    private var player: Player? = null

    /** Call when something of the app comes to the front. */
    fun resume() {
        wanted = true
        if (player == null) othersPlay = manager.isMusicActive
        settingsChanged()
        playMusic(playing)
        start()
    }

    /** Ends all sounds of a match. Only once nothing draws it any more. */
    fun silence() { listening?.stop() }

    /** Call when it goes away. Another screen of the app may take over, so this does not end at once. */
    fun pause() {
        wanted = false
        later.postDelayed({ if (!wanted) stop() }, 400)
    }
    private val later = Handler(Looper.getMainLooper())

    private fun start() {
        val m = mixer ?: return
        if (player == null) player = Player(m).also { it.start() }
    }

    private fun stop() {
        player?.running = false
        player = null
    }

    /** Whether the sound goes to something on your head rather than to the phone's speakers. */
    @Volatile private var onHead = false

    private fun lookWhere(track: AudioTrack) {
        val now = track.routedDevice?.type in ON_HEAD
        if (now != onHead) { onHead = now; settingsChanged() }
    }

    /** Keeps the sound card fed. */
    private inner class Player(private val mixer: Mixer) : Thread("sound") {
        @Volatile var running = true

        override fun run() {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            var tries = 0
            while (running && tries++ < 20) {
                // Plugging something in may take the sound card away for a moment.
                try { play() } catch (e: Exception) { note("The sound stopped: $e"); sleep(500) }
            }
        }

        private fun play() {
            val format = AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_OUT_STEREO).build()
            val attributes = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME).setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build()
            val track = AudioTrack.Builder().setAudioFormat(format).setAudioAttributes(attributes)
                .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
                .setBufferSizeInBytes(maxOf(AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_STEREO, AudioFormat.ENCODING_PCM_FLOAT), 2 * 4 * 4 * Mixer.PIECE))
                .build()
            val burst = manager.getProperty(AudioManager.PROPERTY_OUTPUT_FRAMES_PER_BUFFER)?.toIntOrNull() ?: 192
            // Start with little waiting, as shots should be heard at once, and wait more only if it stutters.
            var waiting = track.setBufferSizeInFrames(maxOf(2 * burst, 2 * Mixer.PIECE))
            val out = FloatArray(2 * Mixer.PIECE)
            var stutters = 0; var pieces = 0
            try {
                track.play()
                while (running) {
                    mixer.mix(out, Mixer.PIECE)
                    if (track.write(out, 0, out.size, AudioTrack.WRITE_BLOCKING) < 0) throw IllegalStateException("the sound card is gone")
                    if (++pieces % 64 != 0) continue
                    if (track.underrunCount > stutters) {
                        stutters = track.underrunCount
                        if (pieces > 512) waiting = track.setBufferSizeInFrames(waiting + burst)
                    }
                    lookWhere(track)
                    if (pieces == 512) note("Sound: $rate Hz, $burst frames at a time, $waiting waiting, ${if (track.performanceMode == AudioTrack.PERFORMANCE_MODE_LOW_LATENCY) "quick" else "slow"}, ${if (mixer.ears.headphones) "headphones" else "speakers"}")
                }
                if (stutters > 0) note("The sound stuttered $stutters times, $waiting frames waiting")
            } finally {
                track.release()
            }
        }
    }

    companion object {
        private var one: Speaker? = null
        @Synchronized fun of(context: Context): Speaker = one ?: Speaker(context.applicationContext, notes(context)::add).also { one = it }

        private val ON_HEAD = setOf(
            AudioDeviceInfo.TYPE_WIRED_HEADSET, AudioDeviceInfo.TYPE_WIRED_HEADPHONES, AudioDeviceInfo.TYPE_USB_HEADSET,
            AudioDeviceInfo.TYPE_BLUETOOTH_A2DP, AudioDeviceInfo.TYPE_HEARING_AID, 26,  // Bluetooth LE headphones, which Android 8 does not know yet
        )
    }
}
