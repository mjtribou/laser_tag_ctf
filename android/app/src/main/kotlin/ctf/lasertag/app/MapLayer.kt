package ctf.lasertag.app

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.view.View
import ctf.lasertag.core.FloorPlan
import ctf.lasertag.core.MapDisc
import ctf.lasertag.core.MapFrame
import ctf.lasertag.core.MapMark
import ctf.lasertag.core.MiniMapView
import ctf.lasertag.core.Words
import kotlin.math.min

/** The mini map, in both its shapes. It is below the buttons and apart from them, as it changes all the time. */
@SuppressLint("ViewConstructor")
class MapLayer(context: Context, private val settings: Settings) : View(context) {
    private val density = resources.displayMetrics.density
    private fun dp(v: Float) = v * density

    @Volatile private var map: MiniMapView? = null
    private var x0 = 0f
    private var y0 = 0f
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ground = Paint().apply { isFilterBitmap = true }
    private val box = RectF()
    private val turn = Matrix()
    private val circle = Path().apply { addCircle(dp(RADIUS), dp(RADIUS), dp(RADIUS), Path.Direction.CW) }
    private var drawn: FloorPlan? = null
    private var picture: Bitmap? = null

    /** How far down it goes. */
    @Volatile var tall = 0f
        private set

    // A dot with a nose, that points up and is 1 in size.
    private val pointer = Path().apply {
        moveTo(0f, -1.25f)
        arcTo(RectF(-0.62f, -0.62f, 0.62f, 0.62f), -45f, 270f)
        close()
    }

    /** Takes what to draw. Called from the graphics thread, every frame. */
    fun show(now: MiniMapView?) {
        if (now != null) tall = if (settings.miniMap == 1) dp(2 * RADIUS) else now.plan.height * scaleOf(now.plan)
        if (now == map) return
        map = now
        postInvalidateOnAnimation()
    }

    /** Sets where its corner is. */
    fun at(x: Float, y: Float) { x0 = x; y0 = y; invalidate() }

    private fun scaleOf(plan: FloorPlan) = min(dp(WIDTH) / plan.width, dp(TALLEST) / plan.height)

    private fun take(plan: FloorPlan): Bitmap {
        // One more on each side, so that a turned picture has soft edges.
        val w = plan.width + 2; val h = plan.height + 2
        val colours = IntArray(w * h) { i ->
            val x = i % w - 1; val y = plan.height - i / w
            val floor = if (x in 0 until plan.width && y in 0 until plan.height) plan.floor(x, y) else FloorPlan.WALL
            if (floor == FloorPlan.WALL) 0 else {
                val share = (floor - plan.lowest).toFloat() / maxOf(4, plan.highest - plan.lowest)
                fun mix(a: Int, b: Int) = (a + (b - a) * share).toInt()
                Color.argb(200, mix(92, 204), mix(105, 214), mix(130, 230))
            }
        }
        drawn = plan
        return Bitmap.createBitmap(colours, w, h, Bitmap.Config.ARGB_8888).also { picture = it }
    }

    override fun onDraw(c: Canvas) {
        val map = map ?: return
        val plan = map.plan
        val picture = if (plan === drawn) picture!! else take(plan)
        val around = settings.miniMap == 1
        val scale = scaleOf(plan)
        val frame = if (around) MapFrame.Around(map.view, settings.mapReach.toDouble(), dp(RADIUS)) else MapFrame.Whole(plan, scale)
        c.save()
        c.translate(x0, y0)
        paint.style = Paint.Style.FILL; paint.color = WALLS
        if (around) c.drawPath(circle, paint) else { box.set(0f, 0f, frame.width, frame.height); c.drawRect(box, paint) }
        c.save()
        if (around) c.clipPath(circle) else c.clipRect(box)
        turn.reset()
        if (around) {
            val size = dp(RADIUS) / settings.mapReach * plan.cube.toFloat()  // of a cell
            // From the picture's own places to those around you, whose heights go down.
            turn.postTranslate(-(map.view.x / plan.cube - plan.lowX + 1).toFloat(), (map.view.y / plan.cube - plan.lowY).toFloat() - plan.height - 1)
            turn.postRotate(map.view.yaw.toFloat())
            turn.postScale(size, size)
            turn.postTranslate(dp(RADIUS), dp(RADIUS))
        } else {
            turn.postTranslate(-1f, -1f)
            turn.postScale(scale, scale)
        }
        c.drawBitmap(picture, turn, ground)
        c.restore()
        c.save()
        if (around) c.clipPath(circle) else c.clipRect(box)
        for (d in map.discs) disc(c, d, frame)
        c.restore()
        paint.style = Paint.Style.STROKE; paint.strokeWidth = dp(1.2f); paint.color = Color.argb(150, 220, 226, 240)
        if (around) c.drawPath(circle, paint) else c.drawRect(box, paint)
        paint.style = Paint.Style.FILL
        paint.textAlign = Paint.Align.CENTER; paint.typeface = Typeface.DEFAULT_BOLD; paint.textSize = dp(11f)
        for ((i, p) in map.points.withIndex()) {
            val at = frame.place(p.x, p.y)
            paint.color = Color.argb(215, 12, 15, 30); c.drawCircle(at.x, at.y, dp(7.5f), paint)
            paint.color = Color.WHITE; c.drawText(Words.point(i)!!, at.x, at.y + dp(4f), paint)
        }
        for (m in map.marks) draw(c, m, frame)
        c.restore()
    }

    private fun disc(c: Canvas, d: MapDisc, frame: MapFrame) {
        val at = frame.place(d.x, d.y); val team = d.team
        if (!at.onMap) return
        paint.style = Paint.Style.FILL
        if (team == null) {
            paint.color = Color.WHITE; c.drawCircle(at.x, at.y, d.radius.toFloat() * frame.metre + dp(1.2f), paint)
            paint.color = Color.BLACK; c.drawCircle(at.x, at.y, d.radius.toFloat() * frame.metre, paint)
            return
        }
        paint.color = teamLight(team); paint.alpha = if (d.sees) 115 else 50; c.drawCircle(at.x, at.y, d.radius.toFloat() * frame.metre, paint)
        paint.color = SENSOR; c.drawCircle(at.x, at.y, dp(2f), paint)
    }

    private fun draw(c: Canvas, m: MapMark, frame: MapFrame) {
        val at = frame.place(m.x, m.y)
        val team = m.team
        if (team == null) {
            // The flag, above whoever has it so that both can be seen.
            val y = if (m.carried && at.onMap) at.y - dp(6.5f) else at.y
            diamond(c, at.x, y, dp(6.2f), DARK); diamond(c, at.x, y, dp(4.5f), FLAG_LIGHT)
        } else if (at.onMap) {
            val size = dp(if (m.you) 6f else if (m.friend) 5.5f else 4f)
            val yaw = m.yaw?.let { frame.turn(it) }
            robot(c, m, yaw, at.x, at.y, 1.4f * size, if (m.you || m.friend) Color.WHITE else DARK)
            robot(c, m, yaw, at.x, at.y, size, if (m.friend) FRIEND_LIGHT else teamLight(team))
        }
    }

    private fun robot(c: Canvas, m: MapMark, yaw: Float?, x: Float, y: Float, size: Float, color: Int) {
        paint.color = color; paint.alpha = (255 * m.strength).toInt()
        if (yaw == null) { c.drawCircle(x, y, 0.8f * size, paint); return }
        c.save()
        c.translate(x, y); c.rotate(-yaw); c.scale(size, size)
        c.drawPath(pointer, paint)
        c.restore()
    }

    private val shape = Path()
    private fun diamond(c: Canvas, x: Float, y: Float, r: Float, color: Int) {
        paint.color = color
        shape.reset(); shape.moveTo(x, y - r); shape.lineTo(x + r, y); shape.lineTo(x, y + r); shape.lineTo(x - r, y); shape.close()
        c.drawPath(shape, paint)
    }

    private companion object {
        const val WIDTH = 150f; const val TALLEST = 112f; const val RADIUS = 60f  // in dp
        val DARK = Color.rgb(8, 8, 20)
        val SENSOR = Color.rgb(90, 242, 153)
        val WALLS = Color.argb(140, 10, 13, 26)
    }
}
