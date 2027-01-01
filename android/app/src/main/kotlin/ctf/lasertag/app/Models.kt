package ctf.lasertag.app

import android.opengl.GLES30.*
import ctf.lasertag.core.Mat4
import ctf.lasertag.core.Model
import ctf.lasertag.core.Outfit
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Three textures that paint a model. */
class Skin(val base: Int, val detail: Int, val glow: Int) {
    /** Paints what is drawn next in a team's colour, and the [areas] in a player's own. */
    fun wear(program: Program, team: FloatArray, areas: List<Pair<Int, String>> = emptyList(), turns: Float = ROBOT_TURNS, liftMarks: Boolean = true) {
        for ((unit, texture) in listOf(base, detail, glow).withIndex()) { glActiveTexture(GL_TEXTURE0 + unit); glBindTexture(GL_TEXTURE_2D, texture) }
        program.vectors("uTeam", team)
        weights.fill(0f); lift.fill(1f); rows.fill(0f)
        for ((area, name) in areas) {
            // The wheels are always second, as what glows there has their colour.
            val slot = if (area == 1 && liftMarks) 1 else 0
            weights[4 * slot + area] = 1f
            rows[slot] = (Outfit.PALETTES.keys.indexOf(name) + 0.5f) / Outfit.PALETTES.size
            if (area == 0 && liftMarks) lift[slot] = 1 / 0.65f  // how bright the robot's marks are in the texture
        }
        program.vectors4("uArea", weights)
        program.set("uRow", rows[0], rows[1]); program.set("uLift", lift[0], lift[1]); program.set("uTurns", turns)
    }

    /** The same for a robot and for a blaster. */
    fun wearRobot(program: Program, team: FloatArray, outfit: Outfit) = wear(program, team, outfit.robotAreas)
    fun wearBlaster(program: Program, team: FloatArray, outfit: Outfit) = wear(program, team, outfit.blasterAreas, liftMarks = false)

    private companion object {
        const val ROBOT_TURNS = 2048f / 448f
        val weights = FloatArray(8); val rows = FloatArray(2); val lift = FloatArray(2)  // only for the thread that draws
    }
}

/** A model on the graphics chip, with all its parts in one buffer. */
class ModelShapes(val model: Model) {
    private val array = newVertexArray()
    private val first = IntArray(model.meshes.size)

    init {
        var corners = 0
        for ((i, m) in model.meshes.withIndex()) { first[i] = corners; corners += m.corners }
        val data = floatBuffer(corners * Model.FLOATS)
        for (m in model.meshes) data.put(m.data)
        data.flip()
        glBindVertexArray(array)
        newBuffer(GL_ARRAY_BUFFER, 4 * data.limit(), data)
        floats(0, 3, Model.FLOATS, 0)
        floats(1, 3, Model.FLOATS, 3)
        floats(2, 2, Model.FLOATS, 6)
        floats(3, 4, Model.FLOATS, 8)
        // The edges of every triangle, to draw players who are out as wires.
        val edges = ByteBuffer.allocateDirect(corners * 2 * 4).order(ByteOrder.nativeOrder()).asIntBuffer()
        for (i in 0 until corners step 3) edges.put(i).put(i + 1).put(i + 1).put(i + 2).put(i + 2).put(i)
        edges.flip()
        newBuffer(GL_ELEMENT_ARRAY_BUFFER, 4 * edges.limit(), edges)
        glBindVertexArray(0)
    }

    /** Draws every part, each where [places] has it. */
    fun draw(program: Program, places: List<FloatArray>, wires: Boolean = false) {
        for (n in model.nodes.indices) draw(program, n, places[n], wires)
    }

    /** Draws one part. */
    fun draw(program: Program, node: Int, place: FloatArray, wires: Boolean = false) {
        val mesh = model.nodes[node].mesh ?: return
        program.matrix("uModel", place)
        program.matrix("uNormals", Mat4.normals(place))
        val count = model.meshes[mesh].corners
        glBindVertexArray(array)
        if (wires) glDrawElements(GL_LINES, 2 * count, GL_UNSIGNED_INT, 4 * 2 * first[mesh])
        else glDrawArrays(GL_TRIANGLES, first[mesh], count)
        glBindVertexArray(0)
    }
}
