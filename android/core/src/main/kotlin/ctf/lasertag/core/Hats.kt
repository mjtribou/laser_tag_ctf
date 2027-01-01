package ctf.lasertag.core

import java.util.zip.CRC32

/** Which hat a player wears. Matches choose_hat() in game/hats.py, so everyone sees the same one. */
object Hats {
    val HATS = listOf("ballcap", "top_hat", "headband", "helmet", "crown")
    val SKINS = listOf("classic", "stripes", "camo", "circuit")

    /** Returns the hat and its pattern. */
    fun pick(name: String, hat: String?, skin: String?): kotlin.Pair<String, String> {
        val pick = CRC32().apply { update(name.toByteArray(Charsets.UTF_8)) }.value
        return (hat?.takeIf { it in HATS } ?: HATS[(pick % HATS.size).toInt()]) to (skin?.takeIf { it in SKINS } ?: SKINS[((pick / HATS.size) % SKINS.size).toInt()])
    }

    /** Returns the name of the hat's model. */
    fun choose(name: String, hat: String?, skin: String?): String = pick(name, hat, skin).let { (a, b) -> "$a-$b" }
}

/** How a player would like their robot to look. What is null is left to the usual: the hat then goes by the name, and the rest has the team's colour. */
data class Outfit(
    val hat: String? = null, val skin: String? = null, val stripes: String? = null, val wheels: String? = null,
    val blaster: String? = null, val blasterSkin: String? = null,
) {
    /** As the server takes it, or null if there is nothing to say. */
    val said: Map<String, String>? get() =
        listOf("type" to hat, "skin" to skin, "stripes" to stripes, "wheels" to wheels, "blaster" to blaster, "blaster_skin" to blasterSkin).mapNotNull { (key, v) -> v?.let { key to it } }.toMap().ifEmpty { null }

    /** Which of the areas that are marked in a model's textures, or [SOLID], get which of the [PALETTES]. */
    val robotAreas get() = listOfNotNull(stripes?.let { 0 to it }, wheels?.let { 1 to it })
    val blasterAreas get() = if (blaster == null && blasterSkin == null) emptyList() else
        listOf((if (blasterSkin == null || blasterSkin == "solid") SOLID else BLASTER_SKINS.indexOf(blasterSkin) - 1) to (blaster ?: "white"))

    /** Six colours all the way round, which are [bands] or flow into each other. */
    class Palette(val bands: Boolean, val six: List<FloatArray>) {
        /** Returns the colour at [turn], from 0 to 1, as colours_along() in render/robot_skin.py does. */
        fun at(turn: Float): FloatArray {
            val at = turn.mod(1f) * 6; val first = at.toInt().coerceIn(0, 5)
            val share = if (bands) ((at - first) * 10 - 9).coerceIn(0f, 1f) else at - first
            return FloatArray(3) { six[first][it] * (1 - share) + six[(first + 1) % 6][it] * share }
        }
    }

    companion object {
        val KEYS = listOf("type", "skin", "stripes", "wheels", "blaster", "blaster_skin")
        val BLASTER_SKINS = listOf("solid", "stripes", "camo", "lightning")
        /** Everything that has the team's colour, except lights. */
        const val SOLID = 3

        /** For small areas of the robot, and for its blaster. The same as in game/hats.py. */
        val PALETTES: Map<String, Palette> = run {
            val plain = linkedMapOf(
                "white" to floatArrayOf(0.90f, 0.90f, 0.95f), "black" to floatArrayOf(0.02f, 0.02f, 0.03f), "gold" to floatArrayOf(1.0f, 0.55f, 0.04f), "lime" to floatArrayOf(0.45f, 1.0f, 0.05f),
                "green" to floatArrayOf(0.02f, 0.45f, 0.10f), "mint" to floatArrayOf(0.20f, 0.95f, 0.60f), "pink" to floatArrayOf(1.0f, 0.16f, 0.55f), "purple" to floatArrayOf(0.30f, 0.05f, 0.75f),
            )
            fun mix(bands: Boolean, vararg names: String) = Palette(bands, List(6) { plain.getValue(names[it % names.size]) })
            val out = LinkedHashMap<String, Palette>()
            for ((name, colour) in plain) out[name] = Palette(false, List(6) { colour })
            val o = 0.02f
            out["rainbow"] = Palette(false, listOf(floatArrayOf(1f, o, o), floatArrayOf(1f, 1f, o), floatArrayOf(o, 1f, o), floatArrayOf(o, 1f, 1f), floatArrayOf(o, o, 1f), floatArrayOf(1f, o, 1f)))
            out["sunset"] = mix(false, "gold", "gold", "pink", "purple", "purple", "pink")
            out["aurora"] = mix(false, "green", "mint", "mint", "purple", "purple", "mint")
            out["galaxy"] = mix(false, "black", "purple", "pink", "purple", "black", "purple")
            out["frost"] = mix(false, "white", "mint")
            out["candy"] = mix(true, "pink", "white")
            out["bee"] = mix(true, "gold", "black")
            out["zebra"] = mix(true, "white", "black")
            out["melon"] = mix(true, "green", "lime", "pink")
            out["confetti"] = mix(true, "pink", "gold", "mint", "purple", "lime", "white")
            out
        }

        /** Takes what it knows of what someone said. */
        fun of(m: Map<String, Any?>): Outfit {
            fun known(key: String, names: Collection<String>) = (m[key] as? String)?.takeIf { it in names }
            val colours = PALETTES.keys
            return Outfit(known("type", Hats.HATS), known("skin", Hats.SKINS), known("stripes", colours), known("wheels", colours), known("blaster", colours), known("blaster_skin", BLASTER_SKINS))
        }

        fun any() = PALETTES.keys.let { Outfit(Hats.HATS.random(), Hats.SKINS.random(), it.random(), it.random(), it.random(), BLASTER_SKINS.random()) }
    }
}
