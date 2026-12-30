package ctf.lasertag.core

/** The blasters to choose from, as in game/blasters.py. What each of them does is in the server's [Rules]. */
enum class Blaster(val key: String, val label: String, val about: List<String>, val noise: String) {
    PULSE("pulse", "Pulse", listOf("quick and steady,", "good anywhere"), "shot"),
    SCATTER("scatter", "Scatter", listOf("deadly up close,", "even on the run"), "shot_scatter"),
    LONGSHOT("longshot", "Longshot", listOf("two hits in one, far", "off and standing still"), "shot_longshot");

    companion object {
        /** Returns the blaster of that name, or else the usual one. */
        fun of(key: String?) = entries.firstOrNull { it.key == key } ?: PULSE
    }
}
