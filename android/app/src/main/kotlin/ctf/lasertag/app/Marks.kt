package ctf.lasertag.app

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface

val FLAG_LIGHT = Color.rgb(255, 214, 64)

fun teamLight(team: Int) = when (team) { 0 -> RED_LIGHT; 1 -> BLUE_LIGHT; else -> Color.WHITE }

/** The pictures that stand for things on the view from above, where the things themselves are tiny. */
class Marks {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)

    /** A dot with a nose that points where the robot looks, for each team. */
    val robots = listOf(0, 1).map { team ->
        picture { c, s ->
            val r = 0.3f * s; val mid = s / 2
            val nose = Path().apply { moveTo(mid, 0.03f * s); lineTo(mid + 0.25f * s, mid - 0.17f * s); lineTo(mid - 0.25f * s, mid - 0.17f * s); close() }
            // The dark edge first, then white and the colour on top of it.
            for ((color, wide) in listOf(Color.BLACK to 0.11f, Color.WHITE to 0.05f)) {
                paint.color = color
                paint.style = Paint.Style.FILL_AND_STROKE; paint.strokeWidth = 2 * wide * s * 0.6f; paint.strokeJoin = Paint.Join.ROUND
                c.drawPath(nose, paint); c.drawCircle(mid, mid, r, paint)
            }
            paint.style = Paint.Style.FILL; paint.color = teamLight(team)
            c.drawPath(nose, paint); c.drawCircle(mid, mid, r, paint)
        }
    }

    /** Where someone was tagged out. */
    val out = listOf(0, 1).map { team ->
        picture { c, s ->
            for ((color, wide) in listOf(Color.BLACK to 0.24f, teamLight(team) to 0.12f)) {
                paint.style = Paint.Style.STROKE; paint.strokeCap = Paint.Cap.ROUND; paint.strokeWidth = wide * s; paint.color = color
                c.drawLine(0.25f * s, 0.25f * s, 0.75f * s, 0.75f * s, paint); c.drawLine(0.75f * s, 0.25f * s, 0.25f * s, 0.75f * s, paint)
            }
        }
    }

    /** Goes around whoever has a flag. */
    val halo = picture { c, s ->
        for ((color, wide) in listOf(Color.BLACK to 0.15f, FLAG_LIGHT to 0.09f)) {
            paint.style = Paint.Style.STROKE; paint.strokeWidth = wide * s; paint.color = color
            c.drawCircle(s / 2, s / 2, 0.41f * s, paint)
        }
    }

    val flag = picture { c, s ->
        val cloth = Path().apply { moveTo(0.3f * s, 0.12f * s); lineTo(0.88f * s, 0.32f * s); lineTo(0.3f * s, 0.54f * s); close() }
        for ((color, wide) in listOf(Color.BLACK to 0.16f, FLAG_LIGHT to 0.03f)) {
            paint.color = color; paint.style = Paint.Style.FILL_AND_STROKE; paint.strokeWidth = wide * s; paint.strokeJoin = Paint.Join.ROUND; paint.strokeCap = Paint.Cap.ROUND
            c.drawPath(cloth, paint)
            paint.strokeWidth = (wide + 0.06f) * s
            c.drawLine(0.28f * s, 0.12f * s, 0.28f * s, 0.9f * s, paint)
        }
    }

    /** The letter of a capture point, plain or in the colour of whoever is capturing there. */
    fun point(letter: String, team: Int?) = picture { c, s ->
        paint.style = Paint.Style.FILL
        paint.color = Color.BLACK; c.drawCircle(s / 2, s / 2, 0.49f * s, paint)
        paint.color = Color.WHITE; c.drawCircle(s / 2, s / 2, 0.44f * s, paint)
        paint.color = if (team == null) Color.rgb(16, 120, 70) else teamLight(team); c.drawCircle(s / 2, s / 2, 0.38f * s, paint)
        paint.color = Color.WHITE; paint.textAlign = Paint.Align.CENTER; paint.typeface = Typeface.DEFAULT_BOLD; paint.textSize = 0.56f * s
        c.drawText(letter, s / 2, 0.7f * s, paint)
    }

    fun word(text: String, color: Int) = Sign(text, color, 44f, false)

    private fun picture(draw: (Canvas, Float) -> Unit): Sign {
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        paint.reset(); paint.isAntiAlias = true
        draw(Canvas(bitmap), SIZE.toFloat())
        return Sign(bitmap)
    }

    private companion object { const val SIZE = 128 }
}
