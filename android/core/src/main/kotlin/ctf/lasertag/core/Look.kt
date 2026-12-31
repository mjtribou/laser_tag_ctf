package ctf.lasertag.core

import kotlin.math.abs
import kotlin.math.min

class Light(val color: FloatArray, val from: Vec, val shadows: Boolean)

/** An arena's lights, fog, sky and trim, from configs/themes.json. */
class Theme(m: Map<String, Any?>) {
    val lights = m["lights"].asList().map { it.asMap() }.map { Light(color(it["color"]), it["from"].asPoint() ?: Vec(0.0, 0.0, 1.0), it.bool("shadows")) }
    val ambient = color(m["ambient"])
    val fog = color(m["fog"].asMap()["color"])
    val fogDensity = m["fog"].asMap().num("density", 0.01).toFloat()
    private val sky = m["sky"].asMap()
    val skyTop = color(sky["top"]); val skyMiddle = color(sky["middle"]); val skyHorizon = color(sky["horizon"]); val skyBelow = color(sky["below"])
    val stars = sky.int("stars")
    private val trim = m["trim"].asMap().mapValues { color(it.value) }
    fun hasTrim(name: String) = name in trim
    fun trim(name: String) = trim[name] ?: floatArrayOf(1f, 1f, 1f)

    companion object {
        fun load(themes: String, name: String): Theme {
            val all = Json.parseObject(themes)
            return Theme((all[name] ?: all["night"] ?: all.values.first()).asMap())
        }
    }
}

internal fun color(value: Any?): FloatArray =
    value.asList().mapNotNull { (it as? Double)?.toFloat() }.let { if (it.size >= 3) it.take(3).toFloatArray() else floatArrayOf(1f, 1f, 1f) }

/** What the app needs from configs/defaults.json: colours, and which texture goes on which block. */
class Look(defaults: String) {
    private val config = Json.parseObject(defaults)
    private val colors = config["colors"].asMap()
    val theme = config.text("theme", "night")
    val gameplay = config["gameplay"].asMap()
    val team = listOf(color(colors["team_red"]), color(colors["team_blue"]))
    val neutral = color(colors["neutral_flag"])
    private val looks = config["looks"].asMap()
    /** All the sets of textures for blocks: models/textures/<name>_base.jpg and so on. */
    val sheets = (listOf("") + looks.keys).map { sheet(it) }.distinct()

    private fun atlas(look: String) = config["cube_atlas"].asMap() + looks[look].asMap()
    fun blocks(look: String = "") = BlockPaint(atlas(look), team)
    fun sheet(look: String = "") = atlas(look).text("images", "models/textures/blocks").substringAfterLast('/')
    /** The name of the only colour for the edges of blocks, or empty if they show whose side it is. */
    fun trim(look: String = "") = atlas(look).text("trim")
}

/** Which texture each side of a block shows. Matches render/block_textures.py. */
class BlockPaint(atlas: Map<String, Any?>, private val team: List<FloatArray>) {
    private val types = atlas["types"].asMap()
    private val tint = atlas["team_tint"].asMap()
    private val intensity = if (tint.bool("enabled", true)) tint.num("intensity") else 0.0
    private val blend = 0.5 * tint.num("blend_width_m")
    private val options = HashMap<Int, List<Any?>>()

    private fun optionsFor(type: Int, face: Int): List<Any?> = options.getOrPut(type * 8 + face) {
        val spec = (types[(type.mod(types.size.coerceAtLeast(1))).toString()] ?: types["0"]).asMap()
        var value: Any? = spec["all"] ?: 0.0
        for (name in NAMES[face]) value = spec[name] ?: value
        (value as? List<*>) ?: listOf(value)
    }

    /** Returns the tile on side [face] of the block in a cell, numbered from the bottom left of the sheet. */
    fun tile(type: Int, face: Int, x: Int, y: Int, z: Int): Int {
        var from = optionsFor(type, face)
        // Blocks near each other share a group of tiles, so that surfaces form areas.
        if (from.firstOrNull() is List<*>) from = pick(from, Math.floorDiv(x, PATCH), Math.floorDiv(y, PATCH), Math.floorDiv(z, PATCH)) as List<Any?>
        return (pick(from, x, y, z) as? Double)?.toInt()?.coerceIn(0, 15) ?: 0
    }

    private fun pick(from: List<Any?>, x: Int, y: Int, z: Int): Any? {
        var h = (x * 73856093L) xor (y * 19349663L) xor (z * 83492791L)
        h = ((h and 0xffffffffL) * 2654435761L) and 0xffffffffL
        return from[((h ushr 16) % from.size).toInt()]
    }

    /** Returns the team tint, from 0 to 1 for each of red, green and blue, for a block centred at [x]. */
    fun tintAt(x: Double): FloatArray {
        val amount = (intensity * (if (blend > 0.0) min(1.0, abs(x) / blend) else 1.0)).toFloat()
        val color = team[if (x >= 0.0) BLUE else RED]
        return FloatArray(3) { 1f - amount + amount * color[it] }
    }

    private companion object {
        const val PATCH = 4
        // By face, in the order of Faces: +x, -x, +y, -y, +z, -z.
        val NAMES = listOf(
            listOf("sides", "+x", "right"), listOf("sides", "-x", "left"), listOf("sides", "+y", "front"),
            listOf("sides", "-y", "back"), listOf("+z", "top"), listOf("-z", "bottom"),
        )
    }
}
