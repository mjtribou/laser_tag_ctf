package ctf.lasertag.app

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import ctf.lasertag.core.Hint

val FLAG_LIGHT = Color.rgb(255, 214, 64)

fun teamLight(team: Int) = when (team) { 0 -> RED_LIGHT; 1 -> BLUE_LIGHT; else -> Color.WHITE }

/** A person on your side, among all the robots. Nothing else has it. */
val FRIEND_LIGHT = Color.rgb(255, 115, 235)

/** For what the commander says. Neither team has it, and nor does anything in the arenas. */
val HINT_LIGHT = Color.rgb(214, 255, 72)

/** Draws the small pictures of the commander's hints, [size] across around a place. Sets the paint up itself. */
class HintIcons {
    private val path = Path()

    fun draw(c: Canvas, paint: Paint, icon: Hint.Icon, x: Float, y: Float, size: Float, color: Int) {
        val u = size / 2
        stroke(paint, 0.2f * u, color)
        path.reset()
        when (icon) {
            Hint.Icon.FLAG -> {
                c.drawLine(x - 0.55f * u, y - 0.85f * u, x - 0.55f * u, y + 0.9f * u, paint)
                path.moveTo(x - 0.5f * u, y - 0.8f * u); path.lineTo(x + 0.8f * u, y - 0.3f * u); path.lineTo(x - 0.5f * u, y + 0.2f * u); path.close()
                fill(paint); c.drawPath(path, paint)
            }
            Hint.Icon.SHIELD -> {
                path.moveTo(x, y - 0.95f * u)
                path.lineTo(x + 0.75f * u, y - 0.65f * u); path.quadTo(x + 0.8f * u, y + 0.5f * u, x, y + 0.95f * u)
                path.quadTo(x - 0.8f * u, y + 0.5f * u, x - 0.75f * u, y - 0.65f * u); path.close()
                fill(paint); c.drawPath(path, paint)
            }
            Hint.Icon.CROSSHAIR -> {
                c.drawCircle(x, y, 0.58f * u, paint)
                for (i in 0..3) {
                    val dx = if (i == 0) 1f else if (i == 1) -1f else 0f; val dy = if (i == 2) 1f else if (i == 3) -1f else 0f
                    c.drawLine(x + dx * 0.35f * u, y + dy * 0.35f * u, x + dx * 0.95f * u, y + dy * 0.95f * u, paint)
                }
            }
            Hint.Icon.EYE -> {
                path.moveTo(x - 0.95f * u, y); path.quadTo(x, y - 1.15f * u, x + 0.95f * u, y); path.quadTo(x, y + 1.15f * u, x - 0.95f * u, y); path.close()
                c.drawPath(path, paint)
                fill(paint); c.drawCircle(x, y, 0.3f * u, paint)
            }
            Hint.Icon.POINT -> {
                // An arrow down to a line, for where to bring the flag.
                c.drawLine(x, y - 0.9f * u, x, y + 0.2f * u, paint)
                path.moveTo(x - 0.5f * u, y - 0.15f * u); path.lineTo(x, y + 0.4f * u); path.lineTo(x + 0.5f * u, y - 0.15f * u)
                c.drawPath(path, paint)
                c.drawLine(x - 0.75f * u, y + 0.85f * u, x + 0.75f * u, y + 0.85f * u, paint)
            }
            Hint.Icon.OTHER -> {
                path.moveTo(x, y - 0.7f * u); path.lineTo(x + 0.7f * u, y); path.lineTo(x, y + 0.7f * u); path.lineTo(x - 0.7f * u, y); path.close()
                fill(paint); c.drawPath(path, paint)
            }
        }
    }

    fun grenade(c: Canvas, paint: Paint, x: Float, y: Float, size: Float, color: Int) {
        val u = size / 2
        paint.color = color; fill(paint)
        c.drawCircle(x - 0.1f * u, y + 0.25f * u, 0.65f * u, paint)
        c.drawRect(x - 0.35f * u, y - 0.8f * u, x + 0.15f * u, y - 0.3f * u, paint)
        stroke(paint, 0.2f * u, color)
        c.drawLine(x + 0.15f * u, y - 0.7f * u, x + 0.8f * u, y - 0.15f * u, paint)
    }

    fun clock(c: Canvas, paint: Paint, x: Float, y: Float, size: Float, color: Int) {
        val u = size / 2
        stroke(paint, 0.2f * u, color)
        c.drawCircle(x, y, 0.8f * u, paint)
        c.drawLine(x, y, x, y - 0.5f * u, paint); c.drawLine(x, y, x + 0.35f * u, y + 0.15f * u, paint)
    }

    /** Two arrows down, for staying put. */
    fun low(c: Canvas, paint: Paint, x: Float, y: Float, size: Float, color: Int) {
        val u = size / 2
        stroke(paint, 0.22f * u, color)
        for (n in 0..1) {
            val top = y + (n * 0.7f - 0.6f) * u
            c.drawLine(x - 0.7f * u, top, x, top + 0.5f * u, paint); c.drawLine(x, top + 0.5f * u, x + 0.7f * u, top, paint)
        }
    }

    private fun stroke(paint: Paint, wide: Float, color: Int) {
        paint.style = Paint.Style.STROKE; paint.strokeWidth = wide; paint.color = color
        paint.strokeCap = Paint.Cap.ROUND; paint.strokeJoin = Paint.Join.ROUND
    }

    private fun fill(paint: Paint) { paint.style = Paint.Style.FILL }
}

/** The pictures that stand for things on the view from above, where the things themselves are tiny. */
class Marks {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)

    /** A dot with a nose that points where the robot looks, for each team. */
    val robots = listOf(0, 1).map { team ->
        picture { c, s ->
            val r = 0.27f * s; val mid = s / 2
            val nose = Path().apply { moveTo(mid, 0.1f * s); lineTo(mid + 0.21f * s, mid - 0.17f * s); lineTo(mid - 0.21f * s, mid - 0.17f * s); close() }
            // The dark edge first, then white and the colour on top of it.
            for ((color, wide) in listOf(Color.BLACK to 0.19f, Color.WHITE to 0.12f)) {
                paint.color = color
                paint.style = Paint.Style.FILL_AND_STROKE; paint.strokeWidth = wide * s; paint.strokeJoin = Paint.Join.ROUND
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

    /** What the commander wants, by [Hint.Icon]: on a dark disc, to stand out before any wall. */
    val hints = HintIcons().let { icons ->
        Hint.Icon.entries.map { icon ->
            picture { c, s ->
                paint.style = Paint.Style.FILL
                paint.color = Color.BLACK; c.drawCircle(s / 2, s / 2, 0.49f * s, paint)
                paint.color = HINT_LIGHT; c.drawCircle(s / 2, s / 2, 0.45f * s, paint)
                paint.color = Color.rgb(20, 20, 34); c.drawCircle(s / 2, s / 2, 0.385f * s, paint)
                icons.draw(c, paint, icon, s / 2, s / 2, 0.46f * s, Color.WHITE)
            }
        }
    }

    /** An enemy whom teammates see, for each team: a robot's head in a diamond. */
    val spotted = listOf(0, 1).map { team ->
        picture { c, s ->
            val mid = s / 2
            paint.style = Paint.Style.FILL
            for ((color, half) in listOf(Color.BLACK to 0.49f, teamLight(team) to 0.43f, Color.rgb(13, 13, 31) to 0.34f)) {
                paint.color = color
                c.drawPath(Path().apply { moveTo(mid, mid - half * s); lineTo(mid + half * s, mid); lineTo(mid, mid + half * s); lineTo(mid - half * s, mid); close() }, paint)
            }
            paint.color = Color.WHITE
            c.drawRoundRect(mid - 0.17f * s, mid - 0.1f * s, mid + 0.17f * s, mid + 0.14f * s, 0.05f * s, 0.05f * s, paint)
            c.drawRect(mid - 0.02f * s, mid - 0.18f * s, mid + 0.02f * s, mid - 0.1f * s, paint)
            paint.color = Color.rgb(13, 13, 31)
            c.drawCircle(mid - 0.075f * s, mid + 0.01f * s, 0.035f * s, paint); c.drawCircle(mid + 0.075f * s, mid + 0.01f * s, 0.035f * s, paint)
        }
    }

    /** Goes around the disc, and points up. */
    val hintArrow = picture { c, s ->
        val tip = Path().apply { moveTo(0.5f * s, 0.05f * s); lineTo(0.69f * s, 0.26f * s); quadTo(0.5f * s, 0.17f * s, 0.31f * s, 0.26f * s); close() }
        for ((color, wide) in listOf(Color.BLACK to 0.06f, HINT_LIGHT to 0.005f)) {
            paint.color = color; paint.style = Paint.Style.FILL_AND_STROKE; paint.strokeWidth = wide * s; paint.strokeJoin = Paint.Join.ROUND
            c.drawPath(tip, paint)
        }
    }

    /** The digits, and then the "m" for metres. */
    val digits = List(11) { word(if (it < 10) "$it" else "m", Color.WHITE) }

    /** The letter of a capture point, plain or in the colour of whoever is capturing there. */
    fun point(letter: String, team: Int?) = picture { c, s ->
        paint.style = Paint.Style.FILL
        paint.color = Color.BLACK; c.drawCircle(s / 2, s / 2, 0.49f * s, paint)
        paint.color = Color.WHITE; c.drawCircle(s / 2, s / 2, 0.44f * s, paint)
        paint.color = if (team == null) Color.rgb(16, 120, 70) else teamLight(team); c.drawCircle(s / 2, s / 2, 0.38f * s, paint)
        paint.color = Color.WHITE; paint.textAlign = Paint.Align.CENTER; paint.typeface = Typeface.DEFAULT_BOLD; paint.textSize = 0.56f * s
        c.drawText(letter, s / 2, 0.7f * s, paint)
    }

    fun word(text: String, color: Int) = Sign(text, color, 44f, false, 9f)

    private fun picture(draw: (Canvas, Float) -> Unit): Sign {
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        paint.reset(); paint.isAntiAlias = true
        draw(Canvas(bitmap), SIZE.toFloat())
        return Sign(bitmap)
    }

    private companion object { const val SIZE = 128 }
}
