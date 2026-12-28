package ctf.lasertag.core

import java.util.zip.CRC32

/** Which hat a player wears. Matches choose_hat() in game/hats.py, so everyone sees the same one. */
object Hats {
    val HATS = listOf("ballcap", "top_hat", "headband", "helmet", "crown")
    val SKINS = listOf("classic", "stripes", "camo", "circuit")

    /** Returns the name of the hat's model. */
    fun choose(name: String, hat: String?, skin: String?): String {
        val pick = CRC32().apply { update(name.toByteArray(Charsets.UTF_8)) }.value
        val a = hat?.takeIf { it in HATS } ?: HATS[(pick % HATS.size).toInt()]
        val b = skin?.takeIf { it in SKINS } ?: SKINS[((pick / HATS.size) % SKINS.size).toInt()]
        return "$a-$b"
    }
}
