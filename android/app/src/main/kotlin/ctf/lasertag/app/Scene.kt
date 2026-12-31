package ctf.lasertag.app

import android.opengl.GLES30.*
import ctf.lasertag.core.Arena
import ctf.lasertag.core.BlockMesh
import ctf.lasertag.core.GlowMesh
import ctf.lasertag.core.Look
import ctf.lasertag.core.Mat4
import ctf.lasertag.core.PAD_RADIUS
import ctf.lasertag.core.PORTAL_RADIUS
import ctf.lasertag.core.Smoke
import ctf.lasertag.core.Theme
import ctf.lasertag.core.Trim
import ctf.lasertag.core.Vec
import ctf.lasertag.core.Words
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/** Everything about an arena that can be worked out before joining, away from the graphics thread. */
class Scene(val arena: Arena, look: Look, val theme: Theme) {
    val blocks = BlockMesh(arena.blocks, look.blocks(arena.look))
    val trim = Trim.build(arena, theme, look.trim(arena.look))
    /** Which set of textures its blocks have. */
    val sheet = look.sheet(arena.look)
    val beacons = GlowMesh()
    val rings = GlowMesh()

    init {
        val columns = (if (arena.capturePoints.isEmpty()) emptyList() else arena.capturePoints.map { it to "point" }) +
            listOf(arena.redBase to "red", arena.blueBase to "blue")
        for ((at, side) in columns) {
            val color = theme.trim(side) + 0.25f
            beacons.box(at + Vec(-1.0, -1.0, 3.0), at + Vec(1.0, 1.0, 9.0), color)
        }
        for (pad in arena.pads) {
            val at = pad.pos + Vec(0.0, 0.0, 0.03)
            rings.ring(at, 0.78 * PAD_RADIUS, PAD_RADIUS, PAD, 24)
            rings.ring(at, 0.0, 0.3 * PAD_RADIUS, PAD + 0.8f, 24)
        }
        for ((i, portal) in arena.portals.withIndex()) for (end in listOf(portal.a, portal.b)) {
            val at = end + Vec(0.0, 0.0, 0.03)
            rings.ring(at, 0.82 * PORTAL_RADIUS, 1.1 * PORTAL_RADIUS, portalColor(i), 24)
            rings.ring(at, 0.0, 0.82 * PORTAL_RADIUS, portalColor(i) + 0.25f, 24)
        }
    }

    companion object {
        val PAD = floatArrayOf(0.45f, 1.0f, 0.08f)
        private val PORTALS = listOf(floatArrayOf(0.6f, 0.12f, 1f), floatArrayOf(0.05f, 1f, 0.5f), floatArrayOf(1f, 0.15f, 0.65f), floatArrayOf(0.85f, 0.85f, 1f))
        fun portalColor(i: Int) = PORTALS[i % PORTALS.size]
    }
}

/** An arena on the graphics chip. */
class SceneShapes(val scene: Scene, shadowProgram: Program, shadowSize: Int) {
    private val array = newVertexArray()
    private val buffers: IntArray
    private val theme = scene.theme
    val sky: GlowShapes
    val stars: GlowShapes
    val trim = GlowShapes(scene.trim)
    val beacons = GlowShapes(scene.beacons)
    val rings = GlowShapes(scene.rings)
    val letters = scene.arena.capturePoints.mapIndexed { i, at ->
        val c = theme.trim("point")
        at to Sign(Words.point(i)!!, android.graphics.Color.rgb((c[0] * 255).toInt(), (c[1] * 230).toInt(), (c[2] * 255).toInt()), 160f, false)
    }
    val shadowCamera: FloatArray
    val shadow: Int
    /** How far off a surface to look up its shadow, so that it does not shade itself: about two dots of the shadow map. */
    val shadowGap: Float

    init {
        glBindVertexArray(array)
        val mesh = scene.blocks
        val corners = newBuffer(GL_ARRAY_BUFFER, mesh.vertices.limit(), mesh.vertices)
        for (i in 0..2) glEnableVertexAttribArray(i)
        glVertexAttribPointer(0, 4, GL_SHORT, false, BlockMesh.STRIDE, 0)
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, false, BlockMesh.STRIDE, 8)
        glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, true, BlockMesh.STRIDE, 12)
        buffers = intArrayOf(corners, newBuffer(GL_ELEMENT_ARRAY_BUFFER, 4 * mesh.indices.limit(), mesh.indices))
        glBindVertexArray(0)

        fun overhead(around: Double, up: Double) = Vec(cos(up) * cos(around), cos(up) * sin(around), sin(up)) * 100.0
        val dome = GlowMesh(); val points = GlowMesh()
        val bands = listOf(Triple(-1.57 to 0.0, theme.skyBelow, theme.skyHorizon), Triple(0.0 to 0.3, theme.skyHorizon, theme.skyMiddle), Triple(0.3 to 1.57, theme.skyMiddle, theme.skyTop))
        for (i in 0 until 32) {
            val a = 2 * PI * i / 32; val b = 2 * PI * (i + 1) / 32
            for ((range, low, high) in bands) dome.quad(listOf(overhead(a, range.first), overhead(b, range.first), overhead(b, range.second), overhead(a, range.second)), listOf(low, low, high, high))
        }
        val random = java.util.Random(1)
        repeat(theme.stars) {
            val shine = (0.15 + 0.85 * random.nextDouble()).let { (it * it).toFloat() }
            points.point(overhead(2 * PI * random.nextDouble(), kotlin.math.asin(0.12 + 0.88 * random.nextDouble())), floatArrayOf(shine, shine, shine))
        }
        sky = GlowShapes(dome)
        stars = GlowShapes(points)

        // Nothing solid ever moves, so the shadows are only drawn once.
        val radius = 0.5 * hypot(scene.arena.sizeX, scene.arena.sizeY) + 5.0
        val from = theme.lights.first().from.let { it * (1.0 / it.length()) }
        val forward = from * -1.0
        val right = Vec(forward.y, -forward.x, 0.0).let { it * (1.0 / it.length()) }
        shadowCamera = Mat4.times(Mat4.orthographic(radius, 1.0, 3.0 * radius), Mat4.look(from * (1.5 * radius), right, forward))
        shadowGap = (2 * 2 * radius / shadowSize).toFloat()
        shadow = drawShadows(shadowProgram, shadowSize)
    }

    private fun drawShadows(program: Program, size: Int): Int {
        val texture = newTexture(GL_TEXTURE_2D)
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT16, size, size)
        for ((key, value) in listOf(
            GL_TEXTURE_MIN_FILTER to GL_LINEAR, GL_TEXTURE_MAG_FILTER to GL_LINEAR, GL_TEXTURE_WRAP_S to GL_CLAMP_TO_EDGE,
            GL_TEXTURE_WRAP_T to GL_CLAMP_TO_EDGE, GL_TEXTURE_COMPARE_MODE to GL_COMPARE_REF_TO_TEXTURE, GL_TEXTURE_COMPARE_FUNC to GL_LEQUAL,
        )) glTexParameteri(GL_TEXTURE_2D, key, value)
        val frame = IntArray(1)
        glGenFramebuffers(1, frame, 0)
        glBindFramebuffer(GL_FRAMEBUFFER, frame[0])
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, texture, 0)
        glDrawBuffers(1, intArrayOf(GL_NONE), 0)
        glReadBuffer(GL_NONE)
        glViewport(0, 0, size, size)
        glEnable(GL_DEPTH_TEST)
        glDepthMask(true)
        glClear(GL_DEPTH_BUFFER_BIT)
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(2f, 4f)
        program.use()
        program.matrix("uShadowCamera", shadowCamera)
        program.set("uCube", scene.arena.blocks.cube.toFloat())
        draw(scene.blocks.chunks)
        glDisable(GL_POLYGON_OFFSET_FILL)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glDeleteFramebuffers(1, frame, 0)
        return texture
    }

    fun draw(chunks: List<BlockMesh.Chunk>) {
        glBindVertexArray(array)
        for (c in chunks) glDrawElements(GL_TRIANGLES, c.indexCount, GL_UNSIGNED_INT, 4 * c.firstIndex)
        glBindVertexArray(0)
    }

    fun delete() {
        glDeleteVertexArrays(1, intArrayOf(array), 0)
        glDeleteBuffers(2, buffers, 0)
        glDeleteTextures(1, intArrayOf(shadow), 0)
        sky.delete(); stars.delete(); trim.delete(); beacons.delete(); rings.delete()
        letters.forEach { it.second.delete() }
    }
}

/** Shapes that are used again and again: a ring, a column of light, a ball, a soft light and a dark spot. */
class Stencils {
    val ring = GlowShapes(GlowMesh().apply { ring(Vec.ZERO, 0.7, 1.0, WHITE, 24) })
    /** A flat round light that fades towards its edge. */
    val light = GlowShapes(GlowMesh().apply {
        fun at(ring: Int, i: Int) = Vec(ring / 8.0 * cos(2 * PI * i / 24), ring / 8.0 * sin(2 * PI * i / 24), 0.0)
        fun shine(ring: Int) = (ring / 8f).let { WHITE + (1 - it) * (1 - it) * (1 + 0.6f * it) }
        for (ring in 0 until 8) for (i in 0 until 24) quad(
            listOf(at(ring, i), at(ring + 1, i), at(ring + 1, i + 1), at(ring, i + 1)), listOf(shine(ring), shine(ring + 1), shine(ring + 1), shine(ring)),
        )
    })
    val swirl = GlowShapes(GlowMesh().apply {
        val layers = 10; val sides = 24
        for (i in 0 until sides) for (j in 0 until layers) {
            val points = ArrayList<Vec>(); val colors = ArrayList<FloatArray>()
            for ((di, dj) in listOf(0 to 0, 1 to 0, 1 to 1, 0 to 1)) {
                val angle = 2 * PI * (i + di) / sides; val up = (j + dj) / layers.toDouble()
                val band = sin(3 * angle - 5 * up).coerceAtLeast(0.0).let { it * it }
                points.add(Vec(PORTAL_RADIUS * cos(angle), PORTAL_RADIUS * sin(angle), 2.6 * up))
                colors.add(WHITE + ((0.08 + 0.6 * band) * (1 - up)).toFloat())
            }
            quad(points, colors)
        }
    })
    /** A finer ball, as its edge is what one looks at. */
    val hole = GlowShapes(GlowMesh().apply {
        fun at(i: Int, j: Int) = Vec(sin(PI * j / 32) * cos(2 * PI * i / 64), sin(PI * j / 32) * sin(2 * PI * i / 64), cos(PI * j / 32))
        for (j in 0 until 32) for (i in 0 until 64) quad(listOf(at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)), WHITE)
    })
    val ball = GlowShapes(GlowMesh().apply {
        fun at(i: Int, j: Int) = Vec(sin(PI * j / 12) * cos(2 * PI * i / 24), sin(PI * j / 12) * sin(2 * PI * i / 24), cos(PI * j / 12))
        for (j in 0 until 12) for (i in 0 until 24) quad(listOf(at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)), WHITE)
    })
    /** The light around a black ball with a radius of 1. */
    val rim = around(doubleArrayOf(0.97, 0.985, 1.0, 1.01, 1.025, 1.05, 1.09, 1.15, 1.25, 1.4), 64) { out, _ -> Smoke.rim(out) }
    val spill = around(doubleArrayOf(0.95, 1.0, 1.03, 1.07, 1.13, 1.25, 1.4), 64) { out, _ -> Smoke.spill(out) }
    val wisps = around(DoubleArray(11) { 1.0 + 0.04 * it }, 96, Smoke::wisp)

    private fun around(rings: DoubleArray, sides: Int, bright: (Double, Double) -> Double) = GlowShapes(GlowMesh().apply {
        fun at(ring: Int, i: Int) = (2 * PI * i / sides).let { Vec(rings[ring] * cos(it), rings[ring] * sin(it), 0.0) }
        fun look(ring: Int, i: Int) = floatArrayOf(1f, 1f, 1f, bright(rings[ring], 2 * PI * i / sides).toFloat())
        for (ring in 0 until rings.size - 1) for (i in 0 until sides) quad(
            listOf(at(ring, i), at(ring + 1, i), at(ring + 1, i + 1), at(ring, i + 1)), listOf(look(ring, i), look(ring + 1, i), look(ring + 1, i + 1), look(ring, i + 1)),
        )
    })
    /** All of the screen, as nothing moves it. */
    val veil = GlowShapes(GlowMesh().apply { quad(listOf(Vec(-1.0, -1.0, 0.0), Vec(1.0, -1.0, 0.0), Vec(1.0, 1.0, 0.0), Vec(-1.0, 1.0, 0.0)), WHITE) })
    val spot = GlowShapes(GlowMesh().apply {
        val dark = floatArrayOf(0f, 0f, 0f, 0.5f); val none = floatArrayOf(0f, 0f, 0f, 0f)
        for (i in 0 until 16 step 2) {
            fun at(k: Int) = Vec(cos(2 * PI * k / 16), sin(2 * PI * k / 16), 0.0)
            quad(listOf(Vec.ZERO, at(i), at(i + 1), at(i + 2)), listOf(dark, none, none, none))
        }
    })
    private companion object { val WHITE = floatArrayOf(1f, 1f, 1f) }
}
