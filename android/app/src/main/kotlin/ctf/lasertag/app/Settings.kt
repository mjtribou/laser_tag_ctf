package ctf.lasertag.app

import android.content.Context
import android.os.Build
import ctf.lasertag.core.Blaster
import ctf.lasertag.core.Gadget
import ctf.lasertag.core.Lobby
import ctf.lasertag.core.Notes
import ctf.lasertag.core.Outfit
import ctf.lasertag.core.UsualServer
import java.io.File
import kotlin.math.atan
import kotlin.math.tan

private var kept: Notes? = null

/** Returns the app's notes on how things went. */
@Synchronized fun notes(context: Context): Notes = kept ?: Notes(File(context.filesDir, "notes.txt")).also {
    kept = it
    it.add("App ${BuildConfig.VERSION_NAME} on Android ${Build.VERSION.RELEASE}, ${Build.MANUFACTURER} ${Build.MODEL}")
}

/** What the player has chosen. Kept on the phone. */
class Settings(context: Context) {
    private val kept = context.getSharedPreferences("settings", Context.MODE_PRIVATE)

    private val usual = UsualServer(BuildConfig.SERVER, BuildConfig.FORMER_SERVER)
    private val atUsual get() = usual.isMeant(kept.getString("host", null), kept.getInt("port", UsualServer.DEFAULT_PORT))

    var host: String
        get() = if (atUsual) usual.host else kept.getString("host", null)!!
        set(v) = kept.edit().putString("host", v).apply()
    var port: Int
        get() = if (atUsual) usual.port else kept.getInt("port", UsualServer.DEFAULT_PORT)
        set(v) = kept.edit().putInt("port", v).apply()
    /** Where to look for servers besides on the local network: the usual one and one beside it, this one and those joined lately. */
    val servers: List<Pair<String, Int>>
        get() = (listOf(usual.host to usual.port, usual.host to usual.port + 1, host to port) + recent).filter { it.first.isNotEmpty() }.distinct()
    private val recent get() = kept.getString("recent", "")!!.lines().filter { it.isNotEmpty() }.map { split(it, UsualServer.DEFAULT_PORT) }

    /** Remembers the present server among the last few. */
    fun joining() {
        val all = (listOf(host to port) + recent).distinct().take(5)
        kept.edit().putString("recent", all.joinToString("\n") { (h, p) -> if (':' in h) h else "$h:$p" }).apply()
    }

    /** What this server asks for at the door, if anything. One that came with the app is not kept, so that a newer app can bring a new one. */
    var code: String
        get() = kept.getString("code", null) ?: codeInApp
        set(v) = kept.edit().run { if (v == codeInApp) remove("code") else putString("code", v) }.apply()
    private val codeInApp get() = if (atUsual) BuildConfig.CODE else ""
    /** Where the ladder is, on the same computer as the usual server. */
    val ladder: Pair<String, Int> get() = usual.host.ifEmpty { host } to Lobby.PORT
    /** What the player's account on the ladder belongs to. Whoever has it can play as them. */
    var ladderCode: String?
        get() = kept.getString("ladder_code", null)
        set(v) = kept.edit().run { if (v == null) remove("ladder_code") else putString("ladder_code", v) }.apply()
    var name: String
        get() = kept.getString("name", null) ?: "Player"
        set(v) = kept.edit().putString("name", v).apply()

    /** How the player's robot looks. */
    var outfit: Outfit
        get() = Outfit.of(Outfit.KEYS.associateWith { kept.getString("look_$it", null) })
        set(v) = kept.edit().run { for (key in Outfit.KEYS) v.said?.get(key).let { if (it == null) remove("look_$key") else putString("look_$key", it) }; this }.apply()

    /** Whether the long show before a match has been seen in the last few hours. It is shorter then. */
    var showSeen: Boolean
        get() = System.currentTimeMillis() - kept.getLong("show_seen", 0L) in 0..6 * 3600_000L
        set(v) = kept.edit().putLong("show_seen", if (v) System.currentTimeMillis() else 0L).apply()

    // Read many times a second, so these are kept at hand.
    @Volatile var sensitivity = kept.getInt("sensitivity", 50)
        set(v) { field = v; kept.edit().putInt("sensitivity", v).apply() }
    @Volatile var fieldOfView = kept.getInt("field_of_view", 90)
        set(v) { field = v; kept.edit().putInt("field_of_view", v).apply() }
    @Volatile var invertPitch = kept.getBoolean("invert_pitch", false)
        set(v) { field = v; kept.edit().putBoolean("invert_pitch", v).apply() }
    @Volatile var tapFire = kept.getBoolean("tap_fire", true)
        set(v) { field = v; kept.edit().putBoolean("tap_fire", v).apply() }
    @Volatile var showFire = kept.getBoolean("show_fire", true)
        set(v) { field = v; kept.edit().putBoolean("show_fire", v).apply() }
    @Volatile var leftFire = kept.getBoolean("left_fire", true)
        set(v) { field = v; kept.edit().putBoolean("left_fire", v).apply() }
    /** Whether you watch teammates through their eyes while you are out. */
    @Volatile var eyes = kept.getBoolean("eyes", false)
        set(v) { field = v; kept.edit().putBoolean("eyes", v).apply() }
    /** The blaster you chose last. */
    @Volatile var blaster = Blaster.of(kept.getString("blaster", null))
        set(v) { field = v; kept.edit().putString("blaster", v.key).apply() }
    @Volatile var gadget = Gadget.of(kept.getString("gadget", null))
        set(v) { field = v; kept.edit().putString("gadget", v.key).apply() }
    @Volatile var vibrate = kept.getBoolean("vibrate", true)
        set(v) { field = v; kept.edit().putBoolean("vibrate", v).apply() }
    @Volatile var showRate = kept.getBoolean("show_rate", false)
        set(v) { field = v; kept.edit().putBoolean("show_rate", v).apply() }

    /** Whether to show how strong everyone is, as a number. Off at first: for children, leagues and stars are enough. */
    @Volatile var showRatings = kept.getBoolean("show_ratings", false)
        set(v) { field = v; kept.edit().putBoolean("show_ratings", v).apply() }

    /** 0 shows the whole arena on the mini map, and 1 what is around you, with ahead at the top. */
    @Volatile var miniMap = kept.getInt("mini_map", 0)
        set(v) { field = v; kept.edit().putInt("mini_map", v).apply() }
    /** How many metres the mini map around you shows to each side. */
    @Volatile var mapReach = kept.getInt("map_reach", 25)
        set(v) { field = v; kept.edit().putInt("map_reach", v).apply() }

    /** 0 is fast, 1 is balanced and 2 is sharp. */
    @Volatile var quality = kept.getInt("quality", 1)
        set(v) { field = v; kept.edit().putInt("quality", v).apply() }

    /** Whether to show what the commander would have you do. */
    @Volatile var hints = kept.getBoolean("commander_hints", true)
        set(v) { field = v; kept.edit().putBoolean("commander_hints", v).apply() }

    /** Whether to mark enemies on the screen whom teammates see and you do not. */
    @Volatile var enemyMarks = kept.getBoolean("enemy_marks", false)
        set(v) { field = v; kept.edit().putBoolean("enemy_marks", v).apply() }

    @Volatile var sound = kept.getBoolean("sound", true)
        set(v) { field = v; kept.edit().putBoolean("sound", v).apply() }
    /** How loud, from 0 to 100. */
    @Volatile var effectsVolume = kept.getInt("effects_volume", 80)
        set(v) { field = v; kept.edit().putInt("effects_volume", v).apply() }
    @Volatile var musicVolume = kept.getInt("music_volume", 60)
        set(v) { field = v; kept.edit().putInt("music_volume", v).apply() }
    /** Whether to make sounds for headphones: 0 finds out, 1 does and 2 does not. */
    @Volatile var listenWith = kept.getInt("listen_with", 0)
        set(v) { field = v; kept.edit().putInt("listen_with", v).apply() }

    /** There has to be some way to fire. */
    val fireButtons get() = showFire || !tapFire

    /** Degrees that the view turns for each dp that a finger moves. */
    val turning: Double get() = 0.08 * Math.pow(12.0, sensitivity / 100.0)

    /** The field of view is given as on a 16:9 screen from side to side. Wider screens then show more. */
    val verticalFov: Double get() = 2 * Math.toDegrees(atan(tan(Math.toRadians(fieldOfView / 2.0)) * 9 / 16))

    companion object {
        val QUALITIES = listOf("Fast", "Balanced", "Sharp")
        val MINI_MAPS = listOf("Whole arena", "Around you")
        val LISTEN_WITH = listOf("Automatic", "Headphones", "Speakers")

        /** Splits an address that may have a port in it, such as "10.0.0.5:50007". */
        fun split(address: String, port: Int): Pair<String, Int> {
            val text = address.trim().removePrefix("tcp://").removePrefix("http://").trimEnd('/')
            val colon = text.lastIndexOf(':')
            // More than one colon means an IPv6 address.
            val given = if (colon > 0 && text.indexOf(':') == colon) text.substring(colon + 1).toIntOrNull() else null
            return if (given != null) text.substring(0, colon) to given else text.trim('[', ']') to port
        }
    }
}
