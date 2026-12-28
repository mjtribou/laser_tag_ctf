package ctf.lasertag.core

import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

/** 4x4 matrices in the layout that OpenGL takes: column by column. */
object Mat4 {
    fun identity() = FloatArray(16).also { it[0] = 1f; it[5] = 1f; it[10] = 1f; it[15] = 1f }

    /** Returns the matrix that does [b] first, and then [a]. */
    fun times(a: FloatArray, b: FloatArray): FloatArray {
        val out = FloatArray(16)
        for (col in 0..3) for (row in 0..3) {
            out[4 * col + row] = a[row] * b[4 * col] + a[4 + row] * b[4 * col + 1] + a[8 + row] * b[4 * col + 2] + a[12 + row] * b[4 * col + 3]
        }
        return out
    }

    fun move(x: Double, y: Double, z: Double) = identity().also { it[12] = x.toFloat(); it[13] = y.toFloat(); it[14] = z.toFloat() }
    fun move(v: Vec) = move(v.x, v.y, v.z)

    /** Turns as Panda3D does: roll about Y, then pitch about X, then heading about Z. In degrees. */
    fun turn(heading: Double, pitch: Double, roll: Double): FloatArray {
        val h = Math.toRadians(heading); val p = Math.toRadians(pitch); val r = Math.toRadians(roll)
        val ch = cos(h).toFloat(); val sh = sin(h).toFloat()
        val cp = cos(p).toFloat(); val sp = sin(p).toFloat()
        val cr = cos(r).toFloat(); val sr = sin(r).toFloat()
        val z = identity().also { it[0] = ch; it[1] = sh; it[4] = -sh; it[5] = ch }
        val x = identity().also { it[5] = cp; it[6] = sp; it[9] = -sp; it[10] = cp }
        val y = identity().also { it[0] = cr; it[2] = -sr; it[8] = sr; it[10] = cr }
        return times(z, times(x, y))
    }

    fun scale(x: Float, y: Float = x, z: Float = x) = FloatArray(16).also { it[0] = x; it[5] = y; it[10] = z; it[15] = 1f }

    fun quaternion(x: Float, y: Float, z: Float, w: Float) = identity().also {
        it[0] = 1 - 2 * (y * y + z * z); it[1] = 2 * (x * y + z * w); it[2] = 2 * (x * z - y * w)
        it[4] = 2 * (x * y - z * w); it[5] = 1 - 2 * (x * x + z * z); it[6] = 2 * (y * z + x * w)
        it[8] = 2 * (x * z + y * w); it[9] = 2 * (y * z - x * w); it[10] = 1 - 2 * (x * x + y * y)
    }

    fun apply(m: FloatArray, v: Vec) = Vec(
        m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12],
        m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
        m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14],
    )

    fun place(m: FloatArray) = Vec(m[12].toDouble(), m[13].toDouble(), m[14].toDouble())

    /** Returns the matrix from the world to a camera at [eye] that looks along [yaw] and [pitch], in degrees. */
    fun view(eye: Vec, yaw: Double, pitch: Double): FloatArray {
        val y = Math.toRadians(yaw); val p = Math.toRadians(pitch)
        return look(eye, Vec(cos(y), sin(y), 0.0), Vec.forward(y, p))
    }

    /** Returns the matrix from the world to a camera, given its right and forward directions. */
    fun look(eye: Vec, right: Vec, forward: Vec): FloatArray {
        val up = Vec(right.y * forward.z - right.z * forward.y, right.z * forward.x - right.x * forward.z, right.x * forward.y - right.y * forward.x)
        val m = identity()
        for ((row, d) in listOf(right, up, forward * -1.0).withIndex()) {
            m[row] = d.x.toFloat(); m[4 + row] = d.y.toFloat(); m[8 + row] = d.z.toFloat()
            m[12 + row] = -(d.x * eye.x + d.y * eye.y + d.z * eye.z).toFloat()
        }
        return m
    }

    /** [fov] is the angle from the bottom to the top of the picture, in degrees. */
    fun perspective(fov: Double, aspect: Double, near: Double, far: Double) = FloatArray(16).also {
        val f = 1.0 / tan(Math.toRadians(fov) / 2)
        it[0] = (f / aspect).toFloat(); it[5] = f.toFloat()
        it[10] = ((far + near) / (near - far)).toFloat(); it[11] = -1f
        it[14] = (2 * far * near / (near - far)).toFloat()
    }

    fun orthographic(halfWidth: Double, near: Double, far: Double) = identity().also {
        it[0] = (1 / halfWidth).toFloat(); it[5] = it[0]
        it[10] = (-2 / (far - near)).toFloat(); it[14] = (-(far + near) / (far - near)).toFloat()
    }

    /** Returns the matrix for normals, as three columns of three. */
    fun normals(m: FloatArray): FloatArray {
        val a = m[0]; val b = m[4]; val c = m[8]; val d = m[1]; val e = m[5]; val f = m[9]; val g = m[2]; val h = m[6]; val i = m[10]
        // The cofactors: the inverse transposed, but for a scale that the shader takes out.
        val s = if (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) < 0) -1f else 1f
        return floatArrayOf(
            s * (e * i - f * h), s * (c * h - b * i), s * (b * f - c * e),
            s * (f * g - d * i), s * (a * i - c * g), s * (c * d - a * f),
            s * (d * h - e * g), s * (b * g - a * h), s * (a * e - b * d),
        )
    }

    /** Six planes around what a camera sees, for skipping what is outside. */
    class Frustum(m: FloatArray) {
        private val planes = Array(6) { i ->
            val row = i / 2; val sign = if (i % 2 == 0) 1 else -1
            DoubleArray(4) { col -> (m[4 * col + 3] + sign * m[4 * col + row]).toDouble() }
        }

        fun sees(low: Vec, high: Vec) = planes.all { p ->
            p[0] * (if (p[0] > 0) high.x else low.x) + p[1] * (if (p[1] > 0) high.y else low.y) + p[2] * (if (p[2] > 0) high.z else low.z) + p[3] >= 0
        }
    }
}
