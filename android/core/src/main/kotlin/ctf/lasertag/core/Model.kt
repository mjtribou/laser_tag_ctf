package ctf.lasertag.core

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * A model from a .glb file, turned so that Z is up. Reads only what the game's own models use:
 * triangles, with places, normals, tangents and texture coordinates.
 */
class Model(file: ByteArray) {
    class Node(val name: String, val parent: Int, val mesh: Int?, val move: Vec, val turn: FloatArray, val scale: FloatArray) {
        val local: FloatArray get() = Mat4.times(Mat4.move(move), Mat4.times(turn, scale))
    }

    /** 12 floats a corner: place 3, normal 3, texture 2, tangent 4. Three corners make a triangle. */
    class Mesh(val data: FloatArray) { val corners get() = data.size / FLOATS }

    val nodes: List<Node>  // parents come before their children
    val meshes: List<Mesh>

    init {
        val all = ByteBuffer.wrap(file).order(ByteOrder.LITTLE_ENDIAN)
        require(all.getInt(0) == 0x46546c67) { "not a .glb file" }
        val jsonLength = all.getInt(12)
        val json = Json.parseObject(String(file, 20, jsonLength, Charsets.UTF_8))
        val bin = 20 + jsonLength + 8
        val views = json["bufferViews"].asList().map { it.asMap() }
        val accessors = json["accessors"].asList().map { it.asMap() }

        fun start(accessor: Map<String, Any?>) = bin + views[accessor.int("bufferView")].int("byteOffset") + accessor.int("byteOffset")
        fun floats(index: Int?, width: Int): (Int, Int) -> Float {
            if (index == null) return { _, _ -> 0f }
            val a = accessors[index]
            require(a.int("componentType") == 5126) { "only plain numbers are supported" }
            val from = start(a); val stride = views[a.int("bufferView")].int("byteStride", 4 * width)
            return { i, c -> all.getFloat(from + i * stride + 4 * c) }
        }

        meshes = json["meshes"].asList().map { mesh ->
            val out = ArrayList<Float>()
            for (part in mesh.asMap()["primitives"].asList().map { it.asMap() }) {
                val at = part["attributes"].asMap()
                val place = floats(at.intOrNull("POSITION"), 3); val normal = floats(at.intOrNull("NORMAL"), 3)
                val texture = floats(at.intOrNull("TEXCOORD_0"), 2); val tangent = floats(at.intOrNull("TANGENT"), 4)
                val indices = part.intOrNull("indices")?.let { accessors[it] }
                val count = (indices ?: accessors[at.int("POSITION")]).int("count")
                for (n in 0 until count) {
                    val i = if (indices == null) n else start(indices).let {
                        when (indices.int("componentType")) {
                            5121 -> all.get(it + n).toInt() and 0xff
                            5123 -> all.getShort(it + 2 * n).toInt() and 0xffff
                            else -> all.getInt(it + 4 * n)
                        }
                    }
                    out += listOf(
                        place(i, 0), -place(i, 2), place(i, 1), normal(i, 0), -normal(i, 2), normal(i, 1),
                        texture(i, 0), texture(i, 1), tangent(i, 0), -tangent(i, 2), tangent(i, 1), tangent(i, 3),
                    )
                }
            }
            Mesh(out.toFloatArray())
        }

        val given = json["nodes"].asList().map { it.asMap() }
        val order = ArrayList<kotlin.Pair<Int, Int>>()  // each node, and where its parent is in the list
        fun visit(node: Int, parent: Int) {
            order.add(node to parent)
            val here = order.size - 1
            for (child in given[node]["children"].asList()) visit((child as Double).toInt(), here)
        }
        for (root in json["scenes"].asList().first().asMap()["nodes"].asList()) visit((root as Double).toInt(), -1)
        nodes = order.map { (i, parent) ->
            val n = given[i]
            fun numbers(key: String, default: List<Double>) = n[key].asList().map { it as Double }.ifEmpty { default }
            val t = numbers("translation", listOf(0.0, 0.0, 0.0)); val r = numbers("rotation", listOf(0.0, 0.0, 0.0, 1.0)); val s = numbers("scale", listOf(1.0, 1.0, 1.0))
            Node(
                n.text("name"), parent, n.intOrNull("mesh"), Vec(t[0], -t[2], t[1]),
                Mat4.quaternion(r[0].toFloat(), -r[2].toFloat(), r[1].toFloat(), r[3].toFloat()),
                Mat4.scale(s[0].toFloat(), s[2].toFloat(), s[1].toFloat()),
            )
        }
    }

    fun find(name: String): Int = nodes.indexOfFirst { it.name == name }

    /** Returns where every node ends up, with some of them turned another way than in the file. */
    fun pose(root: FloatArray, turns: Map<Int, FloatArray> = emptyMap()): List<FloatArray> {
        val out = ArrayList<FloatArray>(nodes.size)
        for ((i, node) in nodes.withIndex()) {
            val turn = turns[i]
            val local = if (turn == null) node.local else Mat4.times(Mat4.move(node.move), Mat4.times(turn, node.scale))
            out.add(Mat4.times(if (node.parent < 0) root else out[node.parent], local))
        }
        return out
    }

    /** Returns true if [node] is [top] or below it. */
    fun isUnder(node: Int, top: Int): Boolean {
        var at = node
        while (at >= 0) { if (at == top) return true; at = nodes[at].parent }
        return false
    }

    /** Returns the lowest and highest point of the whole model. */
    fun heights(): kotlin.Pair<Double, Double> {
        var low = Double.MAX_VALUE; var high = -Double.MAX_VALUE
        val places = pose(Mat4.identity())
        for ((i, node) in nodes.withIndex()) {
            val data = meshes[node.mesh ?: continue].data
            for (at in data.indices step FLOATS) {
                val z = Mat4.apply(places[i], Vec(data[at].toDouble(), data[at + 1].toDouble(), data[at + 2].toDouble())).z
                low = minOf(low, z); high = maxOf(high, z)
            }
        }
        return low to high
    }

    companion object { const val FLOATS = 12 }
}
