package ctf.lasertag.core

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.round

class Pad(val pos: Vec, val speed: Double)
class Portal(val a: Vec, val b: Vec)

/** The blocks of an arena, as a grid of cells. Matches game/map_gen.py and world/map_adapter.py. */
class Blocks(cells: Map<Cell, Int>, val cube: Double) {
    data class Cell(val x: Int, val y: Int, val z: Int)

    val lowX: Int; val lowY: Int; val lowZ: Int
    val sizeX: Int; val sizeY: Int; val sizeZ: Int
    val count = cells.size
    private val types: ByteArray  // 0 is air, otherwise the block's type and one more

    init {
        require(cells.isNotEmpty()) { "the arena has no blocks" }
        lowX = cells.keys.minOf { it.x }; sizeX = cells.keys.maxOf { it.x } - lowX + 1
        lowY = cells.keys.minOf { it.y }; sizeY = cells.keys.maxOf { it.y } - lowY + 1
        lowZ = cells.keys.minOf { it.z }; sizeZ = cells.keys.maxOf { it.z } - lowZ + 1
        val volume = sizeX.toLong() * sizeY * sizeZ
        require(volume <= 64_000_000) { "the arena is too big" }
        types = ByteArray(volume.toInt())
        for ((c, type) in cells) types[index(c.x - lowX, c.y - lowY, c.z - lowZ)] = (type + 1).toByte()
    }

    private fun index(x: Int, y: Int, z: Int) = (z * sizeY + y) * sizeX + x

    /** Returns the type of the block in a cell, or -1 for air. */
    fun type(x: Int, y: Int, z: Int): Int {
        val i = x - lowX; val j = y - lowY; val k = z - lowZ
        if (i < 0 || j < 0 || k < 0 || i >= sizeX || j >= sizeY || k >= sizeZ) return -1
        return types[index(i, j, k)] - 1
    }

    fun solid(x: Int, y: Int, z: Int): Boolean = type(x, y, z) >= 0

    /** Calls [use] with the cell and type of every block. */
    inline fun forEach(use: (x: Int, y: Int, z: Int, type: Int) -> Unit) {
        for (z in lowZ until lowZ + sizeZ) for (y in lowY until lowY + sizeY) for (x in lowX until lowX + sizeX) {
            val type = type(x, y, z)
            if (type >= 0) use(x, y, z, type)
        }
    }
}

class Arena(
    val name: String,
    val blocks: Blocks,
    val sizeX: Double,
    val sizeY: Double,
    val redBase: Vec,
    val blueBase: Vec,
    /** Where the flags start: one in the middle, or several in arenas played in rounds. */
    val flagStands: List<Vec>,
    /** Where to bring them in arenas played in rounds. Empty in all others, where they go to the bases. */
    val capturePoints: List<Vec>,
    val pads: List<Pad>,
    val portals: List<Portal>,
    /** What its blocks look like, one of "looks" in configs/defaults.json, or as usual if empty. */
    val look: String = "",
) {
    /** Whether red attacks and blue defends. Then there is only one flag. */
    val assault get() = capturePoints.isNotEmpty() && flagStands.size == 1
    fun base(team: Int) = if (team == RED) redBase else blueBase

    companion object {
        fun parse(json: String, fallbackName: String = ""): Arena {
            val data = Json.parseObject(json)
            val bounds = data["bounds"].asList().map { it as Double }
            require(bounds.size == 2) { "the arena needs bounds" }
            val cube = data.num("cube_size", 1.0)
            val red = data["red_base"].asPoint() ?: Vec(-bounds[0] * 0.35, 0.0, 0.0)
            val blue = data["blue_base"].asPoint() ?: Vec(bounds[0] * 0.35, 0.0, 0.0)
            // One point, from before there could be several, or a list of them.
            val points = data["capture_points"].asList().mapNotNull { it.asPoint() }
                .ifEmpty { listOfNotNull(data["capture_point"].asPoint()) }
            val stands = data["flag_stands"].asList().mapNotNull { it.asPoint() }
                .ifEmpty { listOf(data["neutral_flag_stand"].asPoint() ?: Vec.ZERO) }
            return Arena(
                name = data.text("name").ifEmpty { fallbackName },
                blocks = Blocks(BlockReader(cube).read(data["blocks"].asList()), cube),
                sizeX = bounds[0], sizeY = bounds[1],
                redBase = red, blueBase = blue,
                flagStands = stands, capturePoints = points,
                pads = data["pads"].asList().map { it.asMap() }.mapNotNull { p -> p["pos"].asPoint()?.let { Pad(it, p.num("speed", 10.0)) } },
                portals = data["portals"].asList().map { it.asMap() }.mapNotNull { p ->
                    val a = p["a"].asPoint(); val b = p["b"].asPoint()
                    if (a != null && b != null) Portal(a, b) else null
                },
                look = data.text("look"),
            )
        }
    }
}

/** Turns a map's boxes, and combinations of them, into cells. */
private class BlockReader(private val cube: Double) {
    private class Voxel(val x: Double, val y: Double, val z: Double, val type: Int)

    fun read(nodes: List<Any?>): Map<Blocks.Cell, Int> {
        val all = LinkedHashMap<Blocks.Cell, Voxel>()
        for (node in nodes) for ((key, voxel) in parse(node.asMap(), null)) all.putIfAbsent(key, voxel)
        val cells = HashMap<Blocks.Cell, Int>(2 * all.size)
        for (v in all.values) cells[Blocks.Cell(cell(v.x), cell(v.y), cell(v.z))] = v.type
        return cells
    }

    /** Returns the cell that a block's centre is in. */
    private fun cell(centre: Double) = floor((centre - 0.5 * cube) / cube + 1e-6).toInt()

    private fun parse(node: Map<String, Any?>, inherited: Int?): Map<Blocks.Cell, Voxel> {
        val type = node.intOrNull("box_type") ?: inherited ?: 0
        if ("pos" in node || "size" in node) {
            return box(requireNotNull(node["pos"].asPoint()) { "a block has no place" }, node["size"].asPoint() ?: Vec(cube, cube, cube), type)
        }
        val op = (node["op"] ?: node["operation"] ?: node["type"]) as? String ?: throw IllegalArgumentException("a block has no size")
        val children = (node["children"] ?: node["shapes"]).asList().map { parse(it.asMap(), type) }
        require(children.isNotEmpty()) { "'$op' has nothing in it" }
        val out = LinkedHashMap(children[0])
        for (child in children.drop(1)) when (op.lowercase()) {
            "union", "add", "merge" -> for ((k, v) in child) out.putIfAbsent(k, v)
            "intersect", "intersection", "and" -> out.keys.retainAll(child.keys)
            "subtract", "difference", "minus", "without" -> out.keys.removeAll(child.keys)
            else -> throw IllegalArgumentException("cannot '$op' blocks")
        }
        return out
    }

    private fun box(centre: Vec, size: Vec, type: Int): Map<Blocks.Cell, Voxel> {
        fun count(length: Double): Int {
            val n = round(length / cube).toInt()
            require(n >= 1 && abs(length / cube - n) <= 1e-5) { "a block is not a whole number of cubes" }
            return n
        }
        val nx = count(size.x); val ny = count(size.y); val nz = count(size.z)
        require(nx.toLong() * ny * nz <= 4_000_000) { "a block is too big" }
        val ox = centre.x - size.x * 0.5; val oy = centre.y - size.y * 0.5; val oz = centre.z - size.z * 0.5
        val ix = round(ox / cube).toInt(); val iy = round(oy / cube).toInt(); val iz = round(oz / cube).toInt()
        val out = LinkedHashMap<Blocks.Cell, Voxel>()
        for (x in 0 until nx) for (y in 0 until ny) for (z in 0 until nz) {
            out[Blocks.Cell(ix + x, iy + y, iz + z)] =
                Voxel(ox + (x + 0.5) * cube, oy + (y + 0.5) * cube, oz + (z + 0.5) * cube, type)
        }
        return out
    }
}
