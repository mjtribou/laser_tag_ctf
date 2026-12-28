package ctf.lasertag.app

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.view.MotionEvent
import android.view.View
import android.view.WindowInsets
import ctf.lasertag.core.BLUE
import ctf.lasertag.core.Bit
import ctf.lasertag.core.Controls
import ctf.lasertag.core.GameClient
import ctf.lasertag.core.HudState
import ctf.lasertag.core.PlayerState
import ctf.lasertag.core.RED
import ctf.lasertag.core.Status
import ctf.lasertag.core.seconds
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.min

/**
 * The buttons, and everything written over the picture.
 *
 * A finger on the left moves you, from wherever it is put down. One on the right turns you, and
 * goes on doing so while it holds a button there, so that you can aim while you fire.
 */
@SuppressLint("ViewConstructor")
class TouchScreen(context: Context, private val settings: Settings, private val controls: Controls, private val openMenu: () -> Unit) : View(context) {
    private enum class Job { MOVE, TURN, FIRE, FIRE_LEFT, JUMP, CROUCH, GRENADE, SCORES, MENU }
    private class Finger(val job: Job, val startX: Float, val startY: Float, var x: Float, var y: Float)
    private class Spot(val job: Job, val x: Float, val y: Float, val r: Float)

    var client: GameClient? = null
    @Volatile private var hud: HudState? = null
    @Volatile private var players: List<PlayerState> = emptyList()
    @Volatile private var rate = 0
    @Volatile private var scores = false

    private val density = resources.displayMetrics.density
    private fun dp(v: Float) = v * density
    private val fingers = HashMap<Int, Finger>()
    private var spots = emptyList<Spot>()
    private var restX = 0f
    private var restY = 0f
    private val stickReach = dp(58f)

    // What the cut-out for the camera and the rounded corners leave free.
    private var left = 0f
    private var top = 0f
    private var right = 0f
    private var bottom = 0f
    private val inset = Rect()

    /** Takes what to write. Called from the graphics thread, every frame. */
    fun show(state: HudState, everyone: List<PlayerState>, framesPerSecond: Int) {
        val changed = state != hud || (scores && everyone !== players) || (settings.showRate && framesPerSecond != rate)
        hud = state
        players = everyone
        rate = framesPerSecond
        if (changed) postInvalidateOnAnimation()
    }

    fun toggleScores() { scores = !scores; invalidate() }

    fun settingsChanged() { place() }

    // ---------- Layout ----------
    override fun onApplyWindowInsets(insets: WindowInsets): WindowInsets {
        if (Build.VERSION.SDK_INT >= 28) insets.displayCutout?.let { inset.set(it.safeInsetLeft, it.safeInsetTop, it.safeInsetRight, it.safeInsetBottom) } ?: inset.setEmpty()
        place()
        return super.onApplyWindowInsets(insets)
    }

    override fun onSizeChanged(w: Int, h: Int, oldW: Int, oldH: Int) = place()

    private fun place() {
        if (width == 0) return
        // The same on both sides, so that turning the phone round moves nothing.
        val side = maxOf(inset.left, inset.right, dp(14f).toInt()).toFloat()
        left = side; right = width - side
        top = inset.top + dp(6f); bottom = height - inset.bottom - dp(10f)
        restX = left + dp(104f); restY = bottom - dp(92f)
        spots = listOfNotNull(
            Spot(Job.FIRE, right - dp(118f), bottom - dp(104f), dp(42f)),
            Spot(Job.JUMP, right - dp(38f), bottom - dp(60f), dp(31f)),
            Spot(Job.CROUCH, right - dp(202f), bottom - dp(42f), dp(27f)),
            Spot(Job.GRENADE, right - dp(38f), bottom - dp(146f), dp(28f)),
            Spot(Job.FIRE_LEFT, left + dp(40f), top + dp(116f), dp(30f)).takeIf { settings.leftFire },
            Spot(Job.MENU, left + dp(20f), top + dp(20f), dp(18f)),
            Spot(Job.SCORES, right - dp(20f), top + dp(20f), dp(18f)),
        )
        if (Build.VERSION.SDK_INT >= 29) {
            // Do not take a thumb near the edge for the gesture to go back.
            val tall = dp(200f).toInt()
            systemGestureExclusionRects = listOf(Rect(0, height - tall, dp(40f).toInt(), height), Rect(width - dp(40f).toInt(), height - tall, width, height))
        }
        invalidate()
    }

    // ---------- Fingers ----------
    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> e.actionIndex.let { down(e.getPointerId(it), e.getX(it), e.getY(it)) }
            MotionEvent.ACTION_MOVE -> for (i in 0 until e.pointerCount) moved(e.getPointerId(i), e.getX(i), e.getY(i))
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> up(e.getPointerId(e.actionIndex))
            MotionEvent.ACTION_CANCEL -> release()
        }
        invalidate()
        return true
    }

    private fun down(id: Int, x: Float, y: Float) {
        val spot = spots.filter { hypot(x - it.x, y - it.y) <= it.r + dp(9f) }.minByOrNull { hypot(x - it.x, y - it.y) / it.r }
        val job = spot?.job ?: if (x < width * 0.42f) Job.MOVE else Job.TURN
        if (job == Job.MOVE && fingers.values.any { it.job == Job.MOVE }) return
        fingers[id] = Finger(job, x, y, x, y)
        when (job) {
            Job.FIRE, Job.FIRE_LEFT -> controls.pressFire()
            Job.JUMP -> controls.pressJump()
            Job.CROUCH -> controls.crouch = !controls.crouch
            Job.GRENADE -> controls.grenade = true
            Job.SCORES -> scores = !scores
            Job.MENU -> openMenu()
            else -> {}
        }
    }

    private fun moved(id: Int, x: Float, y: Float) {
        val f = fingers[id] ?: return
        val dx = (x - f.x) / density; val dy = (y - f.y) / density
        f.x = x; f.y = y
        when (f.job) {
            Job.MOVE -> {
                val ox = x - f.startX; val oy = f.startY - y
                val far = hypot(ox, oy) / stickReach
                // A little slack in the middle, and full speed before the edge.
                val share = if (far < 0.12f) 0f else min(1f, (far - 0.12f) / 0.6f) / far
                controls.strafe = (ox / stickReach * share).toDouble()
                controls.forward = (oy / stickReach * share).toDouble()
            }
            Job.MENU, Job.SCORES, Job.FIRE_LEFT -> {}
            else -> controls.turn(-dx * settings.turning, -dy * settings.turning * (if (settings.invertPitch) -1 else 1))
        }
    }

    private fun up(id: Int) {
        val f = fingers.remove(id) ?: return
        when (f.job) {
            Job.MOVE -> { controls.strafe = 0.0; controls.forward = 0.0 }
            Job.FIRE, Job.FIRE_LEFT -> controls.fire = fingers.values.any { it.job == Job.FIRE || it.job == Job.FIRE_LEFT }
            Job.JUMP -> controls.jump = false
            Job.GRENADE -> controls.grenade = false
            else -> {}
        }
    }

    fun release() {
        fingers.clear()
        controls.release()
        invalidate()
    }

    // ---------- Drawing ----------
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { setShadowLayer(dp(2f), 0f, dp(1f), Color.BLACK) }
    private val bold = Typeface.create("sans-serif-medium", Typeface.BOLD)
    private val box = RectF()
    private val path = Path()

    private fun color(team: Int?) = when (team) { RED -> RED_LIGHT; BLUE -> BLUE_LIGHT; else -> Color.WHITE }

    private fun write(c: Canvas, s: String, x: Float, y: Float, size: Float, color: Int = Color.WHITE, align: Paint.Align = Paint.Align.CENTER, heavy: Boolean = true) {
        text.textSize = dp(size); text.color = color; text.textAlign = align
        text.typeface = if (heavy) bold else Typeface.SANS_SERIF
        c.drawText(s, x, y, text)
    }

    /** Writes pieces in different colours on one line. [side] is -1 to start at x, 0 to centre on it and 1 to end there. */
    private fun write(c: Canvas, bits: List<Bit>, x: Float, y: Float, size: Float, side: Int) {
        text.textSize = dp(size); text.typeface = bold
        val width = bits.sumOf { text.measureText(it.text).toDouble() }.toFloat()
        var at = when (side) { -1 -> x; 0 -> x - width / 2; else -> x - width }
        for (b in bits) {
            write(c, b.text, at, y, size, color(b.team), Paint.Align.LEFT)
            at += text.measureText(b.text)
        }
    }

    override fun onDraw(c: Canvas) {
        val client = client ?: return
        val status = client.status
        val hud = hud
        if (hud != null && client.session != null) {
            drawControls(c, hud)
            drawTop(c, hud)
            drawMiddle(c, hud)
            if (scores) drawScores(c, hud)
        } else {
            drawButton(c, spots.firstOrNull { it.job == Job.MENU } ?: return, false)
            drawIcon(c, spots.first { it.job == Job.MENU })
        }
        if (status != Status.Playing) {
            drawStatus(c, status)
            postInvalidateDelayed(200)
        } else if (hud == null) {
            write(c, "Getting ready…", width / 2f, height / 2f, 20f)
            postInvalidateDelayed(200)
        }
    }

    private fun drawStatus(c: Canvas, status: Status) {
        val (title, detail) = when (status) {
            is Status.Connecting -> "Connecting…" to (if (status.attempt > 1) "Attempt ${status.attempt}" else "")
            is Status.Loading -> "Loading ${status.arena.replace('_', ' ')}…" to ""
            is Status.Lost -> status.why to (if (status.final) "Go back to the menu to try again" else "Trying again in ${ceil(status.retryAt - seconds()).toInt().coerceAtLeast(0)}")
            else -> "" to ""
        }
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(170, 8, 8, 24)
        c.drawRect(0f, height / 2f - dp(46f), width.toFloat(), height / 2f + dp(42f), paint)
        write(c, title, width / 2f, height / 2f, 20f)
        write(c, detail, width / 2f, height / 2f + dp(26f), 14f, Color.LTGRAY, heavy = false)
    }

    private fun drawTop(c: Canvas, hud: HudState) {
        val mid = width / 2f
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(95, 6, 6, 20)
        box.set(mid - dp(88f), top - dp(2f), mid + dp(88f), top + dp(if (hud.below.isEmpty()) 38f else 54f))
        c.drawRoundRect(box, dp(10f), dp(10f), paint)
        write(c, "${hud.score[RED]}", mid - dp(62f), top + dp(27f), 26f, RED_LIGHT)
        write(c, "${hud.score[BLUE]}", mid + dp(62f), top + dp(27f), 26f, BLUE_LIGHT)
        // A line under your own team's score.
        paint.style = Paint.Style.FILL
        paint.color = color(hud.team)
        val own = mid + dp(62f) * (if (hud.team == RED) -1 else 1)
        c.drawRect(own - dp(11f), top + dp(32f), own + dp(11f), top + dp(35f), paint)
        if (hud.timer.isEmpty()) write(c, ":", mid, top + dp(25f), 22f, Color.LTGRAY)
        else write(c, hud.timer, mid, top + dp(26f), 24f, if (hud.hurry) RED_LIGHT else Color.WHITE)
        write(c, hud.below, mid, top + dp(48f), 13f, 0)
        for ((i, line) in hud.news.withIndex()) write(c, line, left + dp(48f), top + dp(17f + 17f * i), 13f, -1)
        for ((i, line) in hud.tags.withIndex()) write(c, line, right - dp(48f), top + dp(17f + 17f * i), 13f, 1)
        if (settings.showRate) write(c, "$rate fps   ${hud.ping} ms", mid, bottom, 11f, Color.LTGRAY, heavy = false)
    }

    private fun drawMiddle(c: Canvas, hud: HudState) {
        val mid = width / 2f
        val at = height * 0.27f
        for ((i, line) in hud.banner.withIndex()) write(c, line, mid, at + dp(if (i == 0) 0f else 28f), if (i == 0) 28f else 20f, color(hud.bannerTeam))
        hud.capturing?.let {
            paint.style = Paint.Style.FILL
            val y = at + dp(38f); val half = dp(90f)
            paint.color = Color.argb(140, 0, 0, 0)
            box.set(mid - half, y, mid + half, y + dp(8f)); c.drawRoundRect(box, dp(4f), dp(4f), paint)
            paint.color = color(hud.bannerTeam)
            box.set(mid - half, y, mid - half + 2 * half * it, y + dp(8f)); c.drawRoundRect(box, dp(4f), dp(4f), paint)
        }
        if (hud.hint.isNotEmpty()) write(c, hud.hint, mid, height * 0.72f, 15f)
    }

    // ---------- Buttons ----------
    private fun drawButton(c: Canvas, s: Spot, held: Boolean, tint: Int = Color.WHITE) {
        paint.style = Paint.Style.FILL
        paint.color = tint
        paint.alpha = if (held) 90 else 32
        c.drawCircle(s.x, s.y, s.r, paint)
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = dp(1.5f)
        paint.color = tint
        paint.alpha = if (held) 230 else 130
        c.drawCircle(s.x, s.y, s.r, paint)
    }

    private fun arc(c: Canvas, s: Spot, share: Float, color: Int, wide: Float = 4f) {
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = dp(wide)
        paint.color = color
        val r = s.r - dp(wide / 2)
        box.set(s.x - r, s.y - r, s.x + r, s.y + r)
        c.drawArc(box, -90f, 360f * share, false, paint)
    }

    private fun drawControls(c: Canvas, hud: HudState) {
        val held = fingers.values.map { it.job }.toSet()
        for (s in spots) {
            when (s.job) {
                Job.FIRE, Job.FIRE_LEFT -> {
                    drawButton(c, s, s.job in held, RED_LIGHT)
                    val reloading = hud.reloading
                    if (reloading != null) arc(c, s, reloading, Color.LTGRAY)
                    else if (hud.alive) arc(c, s, hud.ammo.toFloat() / hud.magazine.coerceAtLeast(1), RED_LIGHT)
                    if (s.job == Job.FIRE_LEFT) drawIcon(c, s)
                    else write(c, if (reloading != null) "Reload" else "${hud.ammo}", s.x, s.y + dp(if (reloading != null) 5f else 9f), if (reloading != null) 14f else 26f)
                }
                Job.GRENADE -> {
                    val alpha = if (hud.hasGrenade) 255 else 90
                    drawButton(c, s, s.job in held && hud.hasGrenade, if (hud.hasGrenade) Color.WHITE else Color.GRAY)
                    hud.grenade?.let { arc(c, s, it, Color.rgb(255, 170, 40), 5f) }
                    val left = hud.grenadeIn
                    if (left != null) write(c, "$left", s.x, s.y + dp(7f), 20f, Color.LTGRAY) else drawIcon(c, s, alpha)
                }
                Job.CROUCH -> { drawButton(c, s, controls.crouch); drawIcon(c, s) }
                Job.SCORES -> { drawButton(c, s, scores); drawIcon(c, s) }
                else -> { drawButton(c, s, s.job in held); drawIcon(c, s) }
            }
        }
        val stick = fingers.values.firstOrNull { it.job == Job.MOVE }
        val x = stick?.startX ?: restX; val y = stick?.startY ?: restY
        drawButton(c, Spot(Job.MOVE, x, y, stickReach), false)
        val ox = (stick?.x ?: x) - x; val oy = (stick?.y ?: y) - y
        val pull = min(1f, stickReach / hypot(ox, oy).coerceAtLeast(1f))
        drawButton(c, Spot(Job.MOVE, x + ox * pull, y + oy * pull, dp(24f)), stick != null)
    }

    private fun drawIcon(c: Canvas, s: Spot, alpha: Int = 255) {
        val u = s.r * 0.42f
        paint.color = Color.WHITE
        paint.alpha = alpha
        paint.strokeWidth = dp(2.5f)
        paint.style = Paint.Style.STROKE
        when (s.job) {
            Job.JUMP, Job.CROUCH -> {
                val way = if (s.job == Job.JUMP) -1 else 1
                for (n in 0..1) {
                    path.reset()
                    val y = s.y + way * (n - 0.75f) * u * 0.9f
                    path.moveTo(s.x - u, y); path.lineTo(s.x, y + way * u * 0.8f); path.lineTo(s.x + u, y)
                    c.drawPath(path, paint)
                }
            }
            Job.GRENADE -> {
                paint.style = Paint.Style.FILL
                c.drawCircle(s.x - u * 0.1f, s.y + u * 0.25f, u * 0.8f, paint)
                c.drawRect(s.x - u * 0.4f, s.y - u * 0.95f, s.x + u * 0.2f, s.y - u * 0.4f, paint)
                paint.style = Paint.Style.STROKE
                c.drawLine(s.x + u * 0.2f, s.y - u * 0.85f, s.x + u * 0.95f, s.y - u * 0.2f, paint)
            }
            Job.FIRE_LEFT -> {
                c.drawCircle(s.x, s.y, u * 0.7f, paint)
                for ((dx, dy) in listOf(0f to 1f, 0f to -1f, 1f to 0f, -1f to 0f)) c.drawLine(s.x + dx * u * 0.5f, s.y + dy * u * 0.5f, s.x + dx * u * 1.2f, s.y + dy * u * 1.2f, paint)
            }
            Job.MENU -> for (n in -1..1) c.drawLine(s.x - u, s.y + n * u * 0.75f, s.x + u, s.y + n * u * 0.75f, paint)
            Job.SCORES -> {
                for ((n, high) in listOf(-1 to 0.9f, 0 to 1.7f, 1 to 0.5f)) c.drawLine(s.x + n * u * 0.8f, s.y + u * 0.9f, s.x + n * u * 0.8f, s.y + u * (0.9f - high), paint)
            }
            else -> {}
        }
    }

    // ---------- Scores ----------
    private fun drawScores(c: Canvas, hud: HudState) {
        val wide = min(dp(680f), right - left - dp(120f)); val from = width / 2f - wide / 2
        val teams = listOf(RED, BLUE).map { t -> players.filter { it.team == t }.sortedByDescending { it.tags } }
        val rows = teams.maxOf { it.size }.coerceAtLeast(1)
        val line = min(dp(24f), (bottom - top - dp(110f)) / (rows + 2)); val y0 = top + dp(58f)
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(205, 10, 10, 28)
        box.set(from - dp(12f), y0, from + wide + dp(12f), y0 + line * (rows + 2) + dp(10f))
        c.drawRoundRect(box, dp(10f), dp(10f), paint)
        val me = client?.session?.pid
        for ((t, team) in teams.withIndex()) {
            val x = from + t * (wide / 2 + dp(8f)); val w = wide / 2 - dp(8f)
            val columns = listOf("Tags" to 0.52f, "Outs" to 0.66f, "Caps" to 0.8f, "Ping" to 0.95f)
            write(c, if (t == RED) "RED  ${hud.score[RED]}" else "BLUE  ${hud.score[BLUE]}", x, y0 + line, 15f, color(t), Paint.Align.LEFT)
            for ((name, at) in columns) write(c, name, x + w * at, y0 + line, 10f, Color.LTGRAY, heavy = false)
            for ((i, p) in team.withIndex()) {
                val y = y0 + line * (i + 2)
                if (p.pid == me) {
                    paint.color = Color.argb(60, 255, 255, 255)
                    c.drawRect(x - dp(4f), y - line * 0.72f, x + w + dp(4f), y + line * 0.28f, paint)
                }
                var name = p.name
                text.textSize = dp(13f); text.typeface = bold
                while (name.length > 1 && text.measureText(name) > w * 0.44f) name = name.dropLast(1)
                write(c, name, x, y, 13f, if (p.alive) color(t) else Color.GRAY, Paint.Align.LEFT)
                for ((value, column) in listOf(p.tags, p.outs, p.captures, p.ping).zip(columns)) write(c, "$value", x + w * column.second, y, 13f, heavy = false)
            }
        }
    }
}
