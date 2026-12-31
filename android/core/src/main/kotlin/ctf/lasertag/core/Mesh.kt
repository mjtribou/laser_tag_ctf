package ctf.lasertag.core

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.IntBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin

const val FLAG_PICKUP_RADIUS = 1.2
const val BASE_CAPTURE_RADIUS = 2.0
const val CAPTURE_POINT_RADIUS = 3.0

/** The six sides of a block: +x, -x, +y, -y, +z, -z. */
object Faces {
    val NORMALS = arrayOf(intArrayOf(1, 0, 0), intArrayOf(-1, 0, 0), intArrayOf(0, 1, 0), intArrayOf(0, -1, 0), intArrayOf(0, 0, 1), intArrayOf(0, 0, -1))
    // Which way is right and up on each side's texture. In all cases right x up is the normal.
    val RIGHT = arrayOf(intArrayOf(0, 1, 0), intArrayOf(0, -1, 0), intArrayOf(-1, 0, 0), intArrayOf(1, 0, 0), intArrayOf(1, 0, 0), intArrayOf(1, 0, 0))
    val UP = arrayOf(intArrayOf(0, 0, 1), intArrayOf(0, 0, 1), intArrayOf(0, 0, 1), intArrayOf(0, 0, 1), intArrayOf(0, 1, 0), intArrayOf(0, -1, 0))
}

/** Every side of a block that can be seen, in chunks that can be skipped when out of view. */
class BlockMesh(blocks: Blocks, paint: BlockPaint) {
    class Chunk(val firstIndex: Int, val indexCount: Int, val low: Vec, val high: Vec)

    /** 16 bytes a corner: x, y, z and side as shorts, then u, v, tile and a spare as bytes, then the tint. */
    val vertices: ByteBuffer
    val indices: IntBuffer
    val chunks: List<Chunk>
    val faceCount: Int

    init {
        class Part { val faces = ArrayList<IntArray>() }
        val parts = HashMap<Long, Part>()
        var total = 0
        blocks.forEach { x, y, z, type ->
            for (f in 0 until 6) {
                val n = Faces.NORMALS[f]
                if (blocks.solid(x + n[0], y + n[1], z + n[2])) continue
                val key = (Math.floorDiv(x, SIZE).toLong() shl 32) xor (Math.floorDiv(y, SIZE).toLong() and 0xffffffffL)
                parts.getOrPut(key) { Part() }.faces.add(intArrayOf(x, y, z, f, type))
                total++
            }
        }
        faceCount = total
        vertices = ByteBuffer.allocateDirect(total * 4 * STRIDE).order(ByteOrder.nativeOrder())
        indices = ByteBuffer.allocateDirect(total * 6 * 4).order(ByteOrder.nativeOrder()).asIntBuffer()
        val cube = blocks.cube
        var corner = 0
        chunks = parts.toSortedMap().values.map { part ->
            val first = indices.position()
            val low = IntArray(3) { Int.MAX_VALUE }; val high = IntArray(3) { Int.MIN_VALUE }
            for (face in part.faces) {
                val f = face[3]
                val right = Faces.RIGHT[f]; val up = Faces.UP[f]; val normal = Faces.NORMALS[f]
                val tile = paint.tile(face[4], f, face[0], face[1], face[2])
                val tint = paint.tintAt((face[0] + 0.5) * cube)
                for ((u, v) in CORNERS) {
                    for (axis in 0..2) {
                        // The corner of the cell on this side that is at (u, v) of the texture.
                        val a = 1 + normal[axis] + right[axis] * (2 * u - 1) + up[axis] * (2 * v - 1)
                        val at = face[axis] + a / 2
                        vertices.putShort(at.toShort())
                        low[axis] = minOf(low[axis], at); high[axis] = maxOf(high[axis], at)
                    }
                    vertices.putShort(f.toShort())
                    vertices.put(u.toByte()).put(v.toByte()).put(tile.toByte()).put(0)
                    for (c in tint) vertices.put((c * 255f + 0.5f).toInt().toByte())
                    vertices.put(-1)
                }
                indices.put(corner).put(corner + 1).put(corner + 2).put(corner).put(corner + 2).put(corner + 3)
                corner += 4
            }
            Chunk(first, indices.position() - first, Vec(low[0] * cube, low[1] * cube, low[2] * cube), Vec(high[0] * cube, high[1] * cube, high[2] * cube))
        }
        vertices.flip()
        indices.flip()
    }

    companion object {
        const val STRIDE = 16
        private const val SIZE = 16
        private val CORNERS = arrayOf(intArrayOf(0, 0), intArrayOf(1, 0), intArrayOf(1, 1), intArrayOf(0, 1))
    }
}

/** A mesh of coloured shapes that shine by themselves: 7 floats a corner, for place and colour. */
class GlowMesh {
    private var data = FloatArray(7 * 64)
    var corners = 0
        private set

    private fun corner(p: Vec, c: FloatArray, alpha: Float) {
        if (7 * (corners + 1) > data.size) data = data.copyOf(2 * data.size)
        val at = 7 * corners++
        data[at] = p.x.toFloat(); data[at + 1] = p.y.toFloat(); data[at + 2] = p.z.toFloat()
        data[at + 3] = c[0]; data[at + 4] = c[1]; data[at + 5] = c[2]; data[at + 6] = alpha
    }

    fun quad(points: List<Vec>, colors: List<FloatArray>) {
        for (i in intArrayOf(0, 1, 2, 0, 2, 3)) corner(points[i], colors[i], colors[i].getOrElse(3) { 1f })
    }

    fun quad(points: List<Vec>, color: FloatArray) = quad(points, listOf(color, color, color, color))

    fun point(p: Vec, color: FloatArray) = corner(p, color, 1f)

    fun ring(centre: Vec, inner: Double, outer: Double, color: FloatArray, steps: Int) {
        for (i in 0 until steps) {
            val a = 2 * PI * i / steps; val b = 2 * PI * (i + 1) / steps
            quad(listOf(inner to a, outer to a, outer to b, inner to b).map { (r, t) -> centre + Vec(r * cos(t), r * sin(t), 0.0) }, color)
        }
    }

    fun box(low: Vec, high: Vec, color: FloatArray) {
        fun at(x: Int, y: Int, z: Int) = Vec(if (x == 0) low.x else high.x, if (y == 0) low.y else high.y, if (z == 0) low.z else high.z)
        quad(listOf(at(0, 0, 0), at(1, 0, 0), at(1, 0, 1), at(0, 0, 1)), color)
        quad(listOf(at(1, 1, 0), at(0, 1, 0), at(0, 1, 1), at(1, 1, 1)), color)
        quad(listOf(at(0, 1, 0), at(0, 0, 0), at(0, 0, 1), at(0, 1, 1)), color)
        quad(listOf(at(1, 0, 0), at(1, 1, 0), at(1, 1, 1), at(1, 0, 1)), color)
        quad(listOf(at(0, 0, 1), at(1, 0, 1), at(1, 1, 1), at(0, 1, 1)), color)
        quad(listOf(at(0, 1, 0), at(1, 1, 0), at(1, 0, 0), at(0, 0, 0)), color)
    }

    fun copyTo(out: java.nio.FloatBuffer) { out.put(data, 0, 7 * corners) }

    fun clear() { corners = 0 }
}

/** Glowing strips along the edges of blocks, and rings around what matters. Matches render/arena_theme.py. */
object Trim {
    private const val NEUTRAL_HALF_WIDTH = 8.0
    private const val GAP = 0.015  // keeps strips clear of the surface so they do not flicker

    private fun side(x: Double) = if (abs(x) < NEUTRAL_HALF_WIDTH) "neutral" else if (x < 0) "red" else "blue"

    /** Edges show whose side it is, unless [only] names a colour. If the theme does not have that, there are none. */
    fun build(arena: Arena, theme: Theme, only: String = ""): GlowMesh {
        val mesh = GlowMesh()
        if (only.isEmpty() || theme.hasTrim(only)) edges(arena.blocks, theme, mesh, only)
        for (stand in arena.flagStands) rings(arena, stand, FLAG_PICKUP_RADIUS, theme.trim("neutral"), mesh)
        if (arena.capturePoints.isEmpty()) {
            rings(arena, arena.redBase, BASE_CAPTURE_RADIUS, theme.trim("red"), mesh)
            rings(arena, arena.blueBase, BASE_CAPTURE_RADIUS, theme.trim("blue"), mesh)
        }
        for (point in arena.capturePoints) rings(arena, point, CAPTURE_POINT_RADIUS, theme.trim("point"), mesh)
        return mesh
    }

    private class Run(val dx: Int, val dy: Int, val across: Int, val z: Int, val side: String)

    private fun edges(blocks: Blocks, theme: Theme, mesh: GlowMesh, only: String) {
        val runs = HashMap<List<Any>, kotlin.Pair<Run, ArrayList<Int>>>()
        blocks.forEach { x, y, z, _ ->
            if (!blocks.solid(x, y, z + 1)) for (f in 0 until 4) {
                val dx = Faces.NORMALS[f][0]; val dy = Faces.NORMALS[f][1]
                if (blocks.solid(x + dx, y + dy, z) || blocks.solid(x + dx, y + dy, z + 1)) continue
                val along = if (dx != 0) y else x; val across = if (dx != 0) x else y
                val side = side((x + 0.5) * blocks.cube)
                runs.getOrPut(listOf(dx, dy, across, z, side)) { Run(dx, dy, across, z, side) to ArrayList() }.second.add(along)
            }
        }
        val cube = blocks.cube
        for ((run, cells) in runs.values) {
            cells.sort()
            val face = (run.across + (if (run.dx + run.dy > 0) 1 else 0)) * cube
            val top = (run.z + 1) * cube
            var start = cells[0]
            for (i in cells.indices) {
                if (i + 1 < cells.size && cells[i + 1] == cells[i] + 1) continue
                val a = start * cube; val b = (cells[i] + 1) * cube
                fun at(along: Double, z: Double) =
                    if (run.dx != 0) Vec(face + run.dx * GAP, along, z) else Vec(along, face + run.dy * GAP, z)
                val low = top - 0.17; val high = top - 0.08
                mesh.quad(listOf(at(a, low), at(b, low), at(b, high), at(a, high)), theme.trim(only.ifEmpty { run.side }))
                if (i + 1 < cells.size) start = cells[i + 1]
            }
        }
    }

    private fun rings(arena: Arena, centre: Vec, radius: Double, color: FloatArray, mesh: GlowMesh) {
        val at = Vec(centre.x, centre.y, ground(arena.blocks, centre) + GAP)
        mesh.ring(at, radius - 0.12, radius, color, 48)
        mesh.ring(at, radius + 0.18, radius + 0.23, color, 48)
    }

    /** Returns the first floor at or above a place. */
    private fun ground(blocks: Blocks, at: Vec): Double {
        val x = floor(at.x / blocks.cube).toInt(); val y = floor(at.y / blocks.cube).toInt()
        val start = floor(at.z / blocks.cube).toInt() - 1
        for (z in start until start + 32) if (blocks.solid(x, y, z) && !blocks.solid(x, y, z + 1)) return (z + 1) * blocks.cube
        return at.z
    }
}
