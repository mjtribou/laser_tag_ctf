package ctf.lasertag.app

import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.opengl.GLES11Ext
import android.opengl.GLES30.*
import android.opengl.GLUtils
import ctf.lasertag.core.Outfit
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.pow

/** Pixels ready to give to the graphics chip. With [layers], a stack of pictures of the same size. */
class Pixels(val name: String, val size: Int, val layers: Int, val format: Int, val data: ByteBuffer)

/**
 * Unpacks the game's textures on a thread of its own and packs several into one, to save memory
 * and lookups. The graphics thread takes them one at a time, so that few are in memory at once.
 */
class PictureLoader(private val assets: AssetManager, private val sheets: List<String>, private val models: List<String> = listOf("robot", "hats", "grenade", "blasters", "flag")) {
    val ready = ArrayBlockingQueue<Pixels>(1)
    private val stopped = AtomicBoolean()
    private val thread = Thread({ try { load() } catch (_: InterruptedException) {} }, "pictures").apply { start() }

    fun stop() {
        stopped.set(true)
        thread.interrupt()
    }

    private fun read(name: String, shrink: Int, kind: String = "jpg"): Bitmap {
        if (stopped.get()) throw InterruptedException()
        val options = BitmapFactory.Options().apply { inSampleSize = shrink; inPremultiplied = false }
        return assets.open("models/textures/$name.$kind").use { BitmapFactory.decodeStream(it, null, options)!! }
    }

    private fun load() {
        for (sheet in sheets) {
            blocks("$sheet.base", 1, GL_SRGB8_ALPHA8, "${sheet}_base", "${sheet}_rough")
            blocks("$sheet.normal", 2, GL_RGBA8, "${sheet}_normal", null)
            blocks("$sheet.glow", 2, GL_SRGB8_ALPHA8, "${sheet}_glow", null)
        }
        for (model in models) {
            val shrink = if (model == "flag") 1 else 2  // its sheet is half as wide as those of the others
            pack("$model.base", GL_SRGB8_ALPHA8, read("${model}_base", shrink), read("${model}_team", shrink)) { base, team -> (base and 0xffffff) or (team shl 16 and 0xff.shl(24)) }
            // Roughness is in the green of its image, and metal in the blue.
            pack("$model.detail", GL_RGBA8, read("${model}_normal", shrink), read("${model}_rough", shrink)) { normal, rough ->
                (normal and 0xffff00) or (rough shr 8 and 0xff) or (rough and 0xff shl 24)
            }
            // What players can give colours of their own goes with what glows.
            if (model == "robot" || model == "blasters") pack("$model.glow", GL_RGBA8, read("${model}_glow", shrink), read("${model}_own", shrink, "png")) { glow, own -> (glow and 0xff0000) or (own shr 8 and 0xffff) or (own shl 24) }
            else glow("$model.glow", read("${model}_glow", shrink))
        }
    }

    private fun give(p: Pixels) {
        p.data.flip()
        ready.put(p)
    }

    private fun ByteBuffer.putPixel(argb: Int) {
        // Red comes first in memory.
        putInt((argb and 0xff00ff00.toInt()) or (argb shr 16 and 0xff) or (argb and 0xff shl 16))
    }

    private fun room(bytes: Int) = ByteBuffer.allocateDirect(bytes).order(ByteOrder.LITTLE_ENDIAN)

    /** Cuts the 4x4 sheet of tiles into layers, first the bottom left one, each from its bottom row up. */
    private fun blocks(name: String, shrink: Int, format: Int, file: String, alphaFile: String?) {
        val sheet = read(file, shrink)
        val alpha = alphaFile?.let { read(it, shrink) }
        val size = sheet.width / 4
        val out = room(4 * 16 * size * size)
        val row = IntArray(size); val alphaRow = IntArray(size)
        for (tile in 0 until 16) for (y in size - 1 downTo 0) {
            val left = tile % 4 * size; val top = (3 - tile / 4) * size + y
            sheet.getPixels(row, 0, size, left, top, size, 1)
            alpha?.getPixels(alphaRow, 0, size, left, top, size, 1)
            for (x in 0 until size) out.putPixel((row[x] and 0xffffff) or (if (alpha != null) alphaRow[x] shl 16 and 0xff.shl(24) else 0xff.shl(24)))
        }
        sheet.recycle(); alpha?.recycle()
        give(Pixels(name, size, 16, format, out))
    }

    private fun pack(name: String, format: Int, a: Bitmap, b: Bitmap, mix: (Int, Int) -> Int) {
        val size = a.width
        val out = room(4 * size * size)
        val rowA = IntArray(size); val rowB = IntArray(size)
        for (y in 0 until size) {
            a.getPixels(rowA, 0, size, 0, y, size, 1)
            b.getPixels(rowB, 0, size, 0, y, size, 1)
            for (x in 0 until size) out.putPixel(mix(rowA[x], rowB[x]))
        }
        a.recycle(); b.recycle()
        give(Pixels(name, size, 1, format, out))
    }

    private fun glow(name: String, a: Bitmap) {
        val size = a.width
        val out = room(size * size)
        val row = IntArray(size)
        for (y in 0 until size) {
            a.getPixels(row, 0, size, 0, y, size, 1)
            for (x in 0 until size) out.put(row[x].toByte())
        }
        a.recycle()
        give(Pixels(name, size, 1, GL_R8, out))
    }

    /** How many there will be. */
    val count = 3 * (models.size + sheets.size)
}

private fun smooth(target: Int, repeat: Boolean, mipmaps: Boolean) {
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, if (mipmaps) GL_LINEAR_MIPMAP_LINEAR else GL_LINEAR)
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    val wrap = if (repeat) GL_REPEAT else GL_CLAMP_TO_EDGE
    glTexParameteri(target, GL_TEXTURE_WRAP_S, wrap)
    glTexParameteri(target, GL_TEXTURE_WRAP_T, wrap)
    if (mipmaps) {
        glGenerateMipmap(target)
        if ("GL_EXT_texture_filter_anisotropic" in (glGetString(GL_EXTENSIONS) ?: "")) glTexParameterf(target, GLES11Ext.GL_TEXTURE_MAX_ANISOTROPY_EXT, 4f)
    }
}

fun newTexture(target: Int): Int {
    val id = IntArray(1)
    glGenTextures(1, id, 0)
    glBindTexture(target, id[0])
    return id[0]
}

fun upload(p: Pixels): Int {
    val kind = if (p.format == GL_R8) GL_RED else GL_RGBA
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    if (p.layers > 1) {
        val id = newTexture(GL_TEXTURE_2D_ARRAY)
        glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, p.format, p.size, p.size, p.layers, 0, kind, GL_UNSIGNED_BYTE, p.data)
        smooth(GL_TEXTURE_2D_ARRAY, repeat = false, mipmaps = true)
        return id
    }
    val id = newTexture(GL_TEXTURE_2D)
    glTexImage2D(GL_TEXTURE_2D, 0, p.format, p.size, p.size, 0, kind, GL_UNSIGNED_BYTE, p.data)
    smooth(GL_TEXTURE_2D, repeat = true, mipmaps = true)
    return id
}

/** Makes a texture with a row for each of the palettes that players can choose, which go all the way round. */
fun paletteTexture(): Int {
    val wide = 192; val all = Outfit.PALETTES.values
    val pixels = ByteBuffer.allocateDirect(4 * wide * all.size)
    fun shown(v: Float) = (255 * (if (v <= 0.0031308f) 12.92f * v else 1.055f * v.pow(1 / 2.4f) - 0.055f) + 0.5f).toInt().toByte()
    for (palette in all) for (x in 0 until wide) { for (v in palette.at((x + 0.5f) / wide)) pixels.put(shown(v)); pixels.put(-1) }
    pixels.flip()
    val id = newTexture(GL_TEXTURE_2D)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, wide, all.size, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels)
    smooth(GL_TEXTURE_2D, repeat = true, mipmaps = false)
    return id
}

/** Makes a texture of one colour, given as red, green, blue and alpha. */
fun plainTexture(r: Int, g: Int, b: Int, a: Int): Int {
    val id = newTexture(GL_TEXTURE_2D)
    val pixel = ByteBuffer.allocateDirect(4).put(r.toByte()).put(g.toByte()).put(b.toByte()).put(a.toByte())
    pixel.flip()
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixel)
    smooth(GL_TEXTURE_2D, repeat = true, mipmaps = false)
    return id
}

/** A picture to hang in the arena. */
class Sign(bitmap: Bitmap) {
    val id = newTexture(GL_TEXTURE_2D)
    /** Its width for a height of 1. */
    val shape = bitmap.width.toFloat() / bitmap.height

    init {
        GLUtils.texImage2D(GL_TEXTURE_2D, 0, bitmap, 0)
        smooth(GL_TEXTURE_2D, repeat = false, mipmaps = true)
        bitmap.recycle()
    }

    /** Text, with a small arrow below it if it is a [marker], and a dark edge if [edge] is not 0. */
    constructor(text: String, color: Int, size: Float, marker: Boolean, edge: Float = 0f) : this(write(text, color, size, marker, edge))

    fun delete() = glDeleteTextures(1, intArrayOf(id), 0)

    private companion object {
        fun write(text: String, color: Int, size: Float, marker: Boolean, edge: Float): Bitmap {
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                textSize = size
                typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
                textAlign = Paint.Align.CENTER
                setShadowLayer(size * 0.08f, 0f, size * 0.04f, Color.BLACK)
            }
            val width = (paint.measureText(text) + size * 0.4f).toInt().coerceAtLeast(8)
            val height = (size * (if (marker) 1.9f else 1.3f)).toInt()
            val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(bitmap)
            if (edge > 0f) {
                paint.style = Paint.Style.STROKE; paint.strokeWidth = edge; paint.strokeJoin = Paint.Join.ROUND; paint.color = Color.BLACK
                canvas.drawText(text, width / 2f, size, paint)
                paint.style = Paint.Style.FILL; paint.clearShadowLayer()
            }
            paint.color = if (color != 0) color else Color.WHITE
            canvas.drawText(text, width / 2f, size, paint)
            if (marker) canvas.drawText("▾", width / 2f, size * 1.75f, paint)
            return bitmap
        }
    }
}
