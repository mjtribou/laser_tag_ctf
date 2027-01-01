package ctf.lasertag.app

import android.opengl.GLES30.*
import ctf.lasertag.core.GlowMesh
import java.nio.Buffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

fun floatBuffer(size: Int): FloatBuffer = ByteBuffer.allocateDirect(4 * size).order(ByteOrder.nativeOrder()).asFloatBuffer()
fun FloatArray.toBuffer(): FloatBuffer = floatBuffer(size).also { it.put(this); it.flip() }

fun newBuffer(target: Int, bytes: Int, data: Buffer?, usage: Int = GL_STATIC_DRAW): Int {
    val id = IntArray(1)
    glGenBuffers(1, id, 0)
    glBindBuffer(target, id[0])
    glBufferData(target, bytes, data, usage)
    return id[0]
}

fun newVertexArray(): Int = IntArray(1).also { glGenVertexArrays(1, it, 0) }[0]

fun floats(at: Int, count: Int, stride: Int, offset: Int) {
    glEnableVertexAttribArray(at)
    glVertexAttribPointer(at, count, GL_FLOAT, false, 4 * stride, 4 * offset)
}

class Program(vertex: String, fragment: String) {
    private val id = glCreateProgram()
    private val places = HashMap<String, Int>()

    init {
        for ((kind, text) in listOf(GL_VERTEX_SHADER to vertex, GL_FRAGMENT_SHADER to fragment)) {
            val shader = glCreateShader(kind)
            glShaderSource(shader, "#version 300 es\n$text")
            glCompileShader(shader)
            val ok = IntArray(1)
            glGetShaderiv(shader, GL_COMPILE_STATUS, ok, 0)
            check(ok[0] != 0) { "shader: ${glGetShaderInfoLog(shader)}" }
            glAttachShader(id, shader)
        }
        glLinkProgram(id)
        val ok = IntArray(1)
        glGetProgramiv(id, GL_LINK_STATUS, ok, 0)
        check(ok[0] != 0) { "shaders do not fit together: ${glGetProgramInfoLog(id)}" }
    }

    fun use() = glUseProgram(id)
    private fun at(name: String) = places.getOrPut(name) { glGetUniformLocation(id, name) }
    fun set(name: String, value: Int) = glUniform1i(at(name), value)
    fun set(name: String, value: Float) = glUniform1f(at(name), value)
    fun set(name: String, x: Float, y: Float) = glUniform2f(at(name), x, y)
    fun set(name: String, x: Float, y: Float, z: Float) = glUniform3f(at(name), x, y, z)
    fun set(name: String, x: Float, y: Float, z: Float, w: Float) = glUniform4f(at(name), x, y, z, w)
    fun vectors(name: String, value: FloatArray) = glUniform3fv(at(name), value.size / 3, value, 0)
    fun vectors4(name: String, value: FloatArray) = glUniform4fv(at(name), value.size / 4, value, 0)
    fun matrix(name: String, value: FloatArray) =
        if (value.size == 9) glUniformMatrix3fv(at(name), 1, false, value, 0) else glUniformMatrix4fv(at(name), 1, false, value, 0)
}

/** Shapes that shine by themselves. Either fixed, or filled again every frame. */
class GlowShapes(mesh: GlowMesh? = null) {
    private val array = newVertexArray()
    private val buffer: Int
    private var room = 0
    private var staging = floatBuffer(0)
    var corners = 0
        private set

    init {
        glBindVertexArray(array)
        buffer = newBuffer(GL_ARRAY_BUFFER, 4, null, GL_DYNAMIC_DRAW)
        floats(0, 3, 7, 0)
        floats(1, 4, 7, 3)
        glBindVertexArray(0)
        if (mesh != null) fill(mesh)
    }

    fun fill(mesh: GlowMesh) {
        corners = mesh.corners
        if (corners == 0) return
        val size = 7 * corners
        if (size > staging.capacity()) staging = floatBuffer(size * 3 / 2)
        staging.clear()
        mesh.copyTo(staging)
        staging.flip()
        glBindBuffer(GL_ARRAY_BUFFER, buffer)
        if (size > room) {
            room = staging.capacity()
            glBufferData(GL_ARRAY_BUFFER, 4 * room, null, GL_DYNAMIC_DRAW)
        }
        glBufferSubData(GL_ARRAY_BUFFER, 0, 4 * size, staging)
    }

    fun draw(kind: Int = GL_TRIANGLES, first: Int = 0, count: Int = corners - first) {
        if (count <= 0) return
        glBindVertexArray(array)
        glDrawArrays(kind, first, count)
        glBindVertexArray(0)
    }

    fun delete() {
        glDeleteBuffers(1, intArrayOf(buffer), 0)
        glDeleteVertexArrays(1, intArrayOf(array), 0)
    }
}
