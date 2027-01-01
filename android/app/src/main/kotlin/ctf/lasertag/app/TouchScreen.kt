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
import android.view.ViewConfiguration
import android.view.WindowInsets
import ctf.lasertag.core.BLUE
import ctf.lasertag.core.Bit
import ctf.lasertag.core.Blaster
import ctf.lasertag.core.Gadget
import ctf.lasertag.core.Controls
import ctf.lasertag.core.Fingers
import ctf.lasertag.core.GameClient
import ctf.lasertag.core.HintLine
import ctf.lasertag.core.HudState
import ctf.lasertag.core.PlayerState
import ctf.lasertag.core.RED
import ctf.lasertag.core.Rating
import ctf.lasertag.core.Show
import ctf.lasertag.core.ShowHud
import ctf.lasertag.core.Status
import ctf.lasertag.core.WatchControls
import ctf.lasertag.core.WatchHud
import ctf.lasertag.core.Way
import ctf.lasertag.core.seconds
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.min

/**
 * The buttons, and everything written over the picture.
 *
 * What fingers do beside the buttons is up to [Fingers]. One that holds a button on the right
 * turns you too, so that you can aim while you fire.
 *
 * With [watch] there are other buttons, for choosing what to see of a match.
 */
@SuppressLint("ViewConstructor")
class TouchScreen(context: Context, private val settings: Settings, private val controls: Controls, private val watch: WatchControls?, private val miniMap: MapLayer, private val hintEdge: (DoubleArray) -> Unit, private val openMenu: () -> Unit) : View(context) {
    private enum class Job { FREE, FIRE, FIRE_LEFT, JUMP, WALK, GRENADE, EYES, BLASTER, PULSE, SCATTER, LONGSHOT, BLAST, SMOKE, SENSOR, SCORES, MENU, WAY, AUTO, PREVIOUS, NEXT, UP, DOWN, MAP, SKIP, NOTHING }
    private class Finger(val job: Job, var x: Float, var y: Float)
    /** A round button, or a long one if it goes on for [w] to both sides. */
    private class Spot(val job: Job, val x: Float, val y: Float, val r: Float, val w: Float = 0f) {
        fun distance(px: Float, py: Float) = hypot((abs(px - x) - w).coerceAtLeast(0f), py - y)
    }

    var client: GameClient? = null
    /** What to do when the show before or after a match is to be skipped. */
    var skip: () -> Unit = {}
    /** Whether there is one now. */
    val showing get() = hud?.show != null
    @Volatile private var hud: HudState? = null
    @Volatile private var players: List<PlayerState> = emptyList()
    @Volatile private var rate = 0
    @Volatile private var scores = false

    private val density = resources.displayMetrics.density
    private fun dp(v: Float) = v * density
    private val fingers = HashMap<Int, Finger>()
    private var spots = emptyList<Spot>()
    private var cards = emptyList<Spot>()  // to choose a blaster from
    private var gadgetCards = emptyList<Spot>()
    private val shownCards get() = if (hud?.gadget != null) cards + gadgetCards else cards
    @Volatile private var picking = false  // outside of the time when everyone does
    @Volatile private var choiceSince = 0.0  // when the cards or the button for them appeared
    private val choice get() = hud?.takeIf { it.watching == null && it.blaster != null && it.mayChoose }
    private val choosing get() = choice?.let { it.choosing || picking } ?: false
    private var restX = 0f
    private var restY = 0f
    private val loose = Fingers(controls, ViewConfiguration.get(context).scaledTouchSlop / density.toDouble(), STICK.toDouble())
    private var hintUntil = 0.0

    // What the cut-out for the camera and the rounded corners leave free.
    private var left = 0f
    private var top = 0f
    private var right = 0f
    private var bottom = 0f
    private val inset = Rect()

    /** Takes what to write. Called from the graphics thread, every frame. */
    fun show(now: HudState, everyone: List<PlayerState>, framesPerSecond: Int) {
        miniMap.show(now.map.takeIf { !scores && now.show == null })
        if (now.show != null && hud?.show == null) post { release() }  // whatever was held is not for the game now
        val state = now.copy(map = null)  // or everything here would be drawn again whenever someone moves
        if (!state.mayChoose) picking = false
        if (state.mayChoose && hud?.mayChoose != true || state.choosing && hud?.choosing != true) choiceSince = seconds()
        if (now.show == null && hud?.show != null) choiceSince = seconds()
        val changed = state != hud || (scores && everyone !== players) || (settings.showRate && framesPerSecond != rate)
        hud = state
        players = everyone
        rate = framesPerSecond
        if (changed) postInvalidateOnAnimation()
    }

    fun toggleScores() { scores = !scores; invalidate() }

    fun settingsChanged() { place() }

    private fun useSettings() {
        loose.taps = settings.tapFire && watch == null
        loose.turning = settings.turning
        loose.invertPitch = settings.invertPitch
    }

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
        miniMap.at(left + dp(46f), top + dp(3f))
        if (watch != null) { placeForWatching(watch); invalidate(); return }
        placeArrows()
        spots = listOfNotNull(
            Spot(Job.FIRE, right - dp(118f), bottom - dp(104f), dp(42f)).takeIf { settings.fireButtons },
            Spot(Job.JUMP, right - dp(38f), bottom - dp(60f), dp(31f)),
            Spot(Job.WALK, right - dp(202f), bottom - dp(42f), dp(27f)),
            Spot(Job.GRENADE, right - dp(38f), bottom - dp(146f), dp(28f)),
            Spot(Job.BLASTER, right - dp(118f), bottom - dp(170f), dp(18f), dp(26f)),
            Spot(Job.EYES, width / 2f, bottom - dp(20f), dp(19f), dp(43f)),
            Spot(Job.FIRE_LEFT, left + dp(40f), top + dp(166f), dp(30f)).takeIf { settings.fireButtons && settings.leftFire },
            Spot(Job.MENU, left + dp(20f), top + dp(20f), dp(18f)),
            Spot(Job.SCORES, right - dp(20f), top + dp(20f), dp(18f)),
        )
        fun row(jobs: Collection<Job>, y: Float) = jobs.mapIndexed { i, job -> Spot(job, width / 2f + (i - 1) * dp(146f), y, dp(27f), dp(42f)) }
        cards = row(CARDS.keys, height * 0.5f); gadgetCards = row(GADGET_CARDS.keys, height * 0.5f + dp(61f))
        if (Build.VERSION.SDK_INT >= 29) {
            // Do not take a thumb near the edge for the gesture to go back.
            val tall = dp(200f).toInt()
            systemGestureExclusionRects = listOf(Rect(0, height - tall, dp(40f).toInt(), height), Rect(width - dp(40f).toInt(), height - tall, width, height))
        }
        invalidate()
    }

    /** Works out what the arrows of the commander's hints go around, clear of the buttons and what is written at the top. */
    private fun placeArrows() {
        val high = min(top + dp(150f), height / 2f - dp(20f))
        val x = floatArrayOf(left + dp(96f), right - dp(100f), right - dp(100f), right - dp(190f), right - dp(265f), left + dp(200f), left + dp(96f))
        val y = floatArrayOf(high, high, bottom - dp(180f), bottom - dp(138f), bottom - dp(34f), bottom - dp(34f), bottom - dp(166f))
        hintEdge(DoubleArray(14) { i -> if (i % 2 == 0) 2.0 * x[i / 2] / width - 1.0 else 1.0 - 2.0 * maxOf(y[i / 2], high) / height })
    }

    private fun placeForWatching(watch: WatchControls) {
        val always = listOf(
            Spot(Job.MENU, left + dp(20f), top + dp(20f), dp(18f)),
            Spot(Job.SCORES, right - dp(20f), top + dp(20f), dp(18f)),
            Spot(Job.WAY, right - dp(146f), bottom - dp(20f), dp(19f), dp(43f)),
        )
        spots = always + when (watch.way) {
            Way.FOLLOW, Way.EYES -> listOf(
                Spot(Job.PREVIOUS, left + dp(38f), bottom - dp(38f), dp(30f)), Spot(Job.NEXT, right - dp(38f), bottom - dp(38f), dp(30f)),
                Spot(Job.AUTO, left + dp(146f), bottom - dp(20f), dp(19f), dp(43f)),
            )
            Way.ABOVE -> emptyList()
            Way.FREE -> listOf(Spot(Job.UP, right - dp(38f), bottom - dp(108f), dp(29f)), Spot(Job.DOWN, right - dp(38f), bottom - dp(38f), dp(29f)))
        }
    }

    // ---------- Fingers ----------
    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> e.actionIndex.let { down(e.getPointerId(it), e.getX(it), e.getY(it), e.eventTime / 1000.0) }
            MotionEvent.ACTION_MOVE -> if (fingers.values.any { it.job == Job.MAP }) moveMap(e) else for (i in 0 until e.pointerCount) moved(e.getPointerId(i), e.getX(i), e.getY(i), e.eventTime / 1000.0)
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> e.actionIndex.let {
                // Android may find out late that it was the palm of a hand.
                val meant = Build.VERSION.SDK_INT < 33 || e.flags and MotionEvent.FLAG_CANCELED == 0
                up(e.getPointerId(it), e.getX(it), e.getY(it), e.eventTime / 1000.0, meant)
            }
            MotionEvent.ACTION_CANCEL -> release()
        }
        invalidate()
        return true
    }

    private fun down(id: Int, x: Float, y: Float, time: Double) {
        if (showing) {
            val there = skipSpot().distance(x, y) <= skipSpot().r + dp(12f)
            fingers[id] = Finger(if (there) Job.SKIP else Job.NOTHING, x, y)
            if (there && hud?.show?.maySkip == true) skip()
            return
        }
        val sure = seconds() - choiceSince > 0.6  // whoever was still firing did not mean to choose
        val spot = (if (choosing && sure) shownCards else emptyList()).firstOrNull { it.distance(x, y) <= it.r } ?: spots.filter { (it.job != Job.BLASTER || choice != null && sure) && (it.job != Job.EYES || hud?.throughEyes != null) }.filter { it.distance(x, y) <= it.r + dp(9f) }.minByOrNull { it.distance(x, y) / it.r }
        val job = spot?.job ?: if (watch?.way == Way.ABOVE) Job.MAP else Job.FREE
        fingers[id] = Finger(job, x, y)
        when (job) {
            Job.FREE -> {
                useSettings()
                loose.down(id, x.toDouble() / density, y.toDouble() / density, time, left = watch?.way?.ofRobot != true && x < width * 0.42f)
            }
            Job.FIRE, Job.FIRE_LEFT -> controls.pressFire()
            Job.JUMP -> controls.pressJump()
            Job.WALK -> controls.walk = !controls.walk
            Job.GRENADE -> controls.grenade = true
            Job.BLASTER -> picking = !picking
            Job.EYES -> { controls.eyes = !controls.eyes; settings.eyes = controls.eyes }
            Job.PULSE, Job.SCATTER, Job.LONGSHOT -> { choose(CARDS.getValue(job)); picking = false }
            Job.BLAST, Job.SMOKE, Job.SENSOR -> { choose(GADGET_CARDS.getValue(job)); picking = false }
            Job.SCORES -> scores = !scores
            Job.MENU -> openMenu()
            Job.WAY -> changeWay()
            Job.AUTO -> watch?.toggleAuto()
            Job.PREVIOUS -> watch?.pick(-1)
            Job.NEXT -> watch?.pick(1)
            Job.UP, Job.DOWN -> lift()
            else -> {}
        }
    }

    private fun choose(blaster: Blaster) { controls.blaster = blaster; settings.blaster = blaster }
    private fun choose(gadget: Gadget) { controls.gadget = gadget; settings.gadget = gadget }

    /** For a gamepad. */
    fun nextBlaster() { if (choice != null) choose(Blaster.entries[(controls.blaster.ordinal + 1) % Blaster.entries.size]); invalidate() }
    fun nextGadget() { if (choice?.gadget != null) choose(Gadget.entries[(controls.gadget.ordinal + 1) % Gadget.entries.size]); invalidate() }

    /** Goes on to the next way to watch. */
    fun changeWay() {
        val watch = watch ?: return
        release()
        watch.nextWay()
        hintUntil = seconds() + 4.0
        place()
    }

    private fun lift() {
        fun held(job: Job) = if (fingers.values.any { it.job == job }) 1.0 else 0.0
        watch?.lift = held(Job.UP) - held(Job.DOWN)
    }

    /** One finger drags the view from above, and two also zoom it. */
    private fun moveMap(e: MotionEvent) {
        val on = (0 until e.pointerCount).mapNotNull { i -> fingers[e.getPointerId(i)]?.takeIf { it.job == Job.MAP }?.let { it to i } }.take(2)
        if (on.isEmpty()) return
        fun middle(of: List<Float>) = of.sum() / of.size
        fun apart(xs: List<Float>, ys: List<Float>) = if (xs.size < 2) 1f else hypot(xs[0] - xs[1], ys[0] - ys[1]).coerceAtLeast(dp(20f))
        val oldX = on.map { it.first.x }; val oldY = on.map { it.first.y }
        val newX = on.map { e.getX(it.second) }; val newY = on.map { e.getY(it.second) }
        for ((n, f) in on.withIndex()) { f.first.x = newX[n]; f.first.y = newY[n] }
        val high = height.toDouble()
        watch?.move(
            (middle(newX) - middle(oldX)) / high, (middle(oldY) - middle(newY)) / high, (apart(newX, newY) / apart(oldX, oldY)).toDouble(),
            (middle(newX) - width / 2f) / high, (height / 2f - middle(newY)) / high,
        )
    }

    private fun moved(id: Int, x: Float, y: Float, time: Double) {
        val f = fingers[id] ?: return
        val dx = (x - f.x) / density; val dy = (y - f.y) / density
        f.x = x; f.y = y
        when (f.job) {
            Job.FREE -> loose.move(id, x.toDouble() / density, y.toDouble() / density, time)
            Job.SKIP, Job.NOTHING, Job.MENU, Job.SCORES, Job.EYES, Job.BLASTER, Job.PULSE, Job.SCATTER, Job.LONGSHOT, Job.BLAST, Job.SMOKE, Job.SENSOR, Job.FIRE_LEFT, Job.WAY, Job.AUTO, Job.MAP -> {}
            else -> controls.turn(-dx * settings.turning, -dy * settings.turning * (if (settings.invertPitch) -1 else 1))
        }
    }

    private fun up(id: Int, x: Float, y: Float, time: Double, meant: Boolean) {
        val f = fingers.remove(id) ?: return
        when (f.job) {
            Job.FREE -> if (meant) loose.up(id, x.toDouble() / density, y.toDouble() / density, time) else loose.cancel(id)
            Job.FIRE, Job.FIRE_LEFT -> controls.fire = fingers.values.any { it.job == Job.FIRE || it.job == Job.FIRE_LEFT }
            Job.JUMP -> controls.jump = false
            Job.GRENADE -> controls.grenade = false
            Job.UP, Job.DOWN -> lift()
            else -> {}
        }
    }

    fun release() {
        fingers.clear()
        loose.clear()
        controls.release()
        watch?.lift = 0.0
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
        val show = hud?.show
        if (show != null && client.session != null) drawShow(c, show)
        else if (hud != null && client.session != null) {
            if (hud.watching != null) drawWatching(c, hud.watching!!) else drawControls(c, hud)
            drawTop(c, hud, if (hud.watching?.way == Way.ABOVE) 0f else miniMap.tall + dp(9f))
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

    /** Writes what goes along the top, with the news [lower] down to make room for the mini map. */
    private fun drawTop(c: Canvas, hud: HudState, lower: Float) {
        val mid = width / 2f
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(95, 6, 6, 20)
        box.set(mid - dp(88f), top - dp(2f), mid + dp(88f), top + dp(if (hud.below.isEmpty()) 38f else 54f))
        c.drawRoundRect(box, dp(10f), dp(10f), paint)
        write(c, "${hud.score[RED]}", mid - dp(62f), top + dp(27f), 26f, RED_LIGHT)
        write(c, "${hud.score[BLUE]}", mid + dp(62f), top + dp(27f), 26f, BLUE_LIGHT)
        if (hud.watching == null) {
            // A line under your own team's score.
            paint.style = Paint.Style.FILL
            paint.color = color(hud.team)
            val own = mid + dp(62f) * (if (hud.team == RED) -1 else 1)
            c.drawRect(own - dp(11f), top + dp(32f), own + dp(11f), top + dp(35f), paint)
        }
        if (hud.timer.isEmpty()) write(c, ":", mid, top + dp(25f), 22f, Color.LTGRAY)
        else write(c, hud.timer, mid, top + dp(26f), 24f, if (hud.hurry) RED_LIGHT else Color.WHITE)
        write(c, hud.below, mid, top + dp(48f), 13f, 0)
        val orders = hud.orders
        if (orders != null) drawOrders(c, orders, top + dp(if (hud.below.isEmpty()) 60f else 76f))
        hud.trouble?.let {
            val y = if (orders != null) top + dp(if (orders.plan.isEmpty()) 94f else 110f) + (if (hud.banner.isEmpty()) 0f else dp(34f)) else top + dp(if (hud.watching?.way == Way.ABOVE && hud.banner.isNotEmpty()) 100f else if (hud.below.isEmpty()) 56f else 72f)
            write(c, "Unsteady connection   $it ms", mid, y, 13f, WARNING)
        }
        for ((i, line) in hud.news.withIndex()) write(c, line, left + dp(if (lower > 0f && spots.any { it.job == Job.FIRE_LEFT }) 80f else 48f), top + lower + dp(17f + 17f * i), 13f, -1)
        for ((i, line) in hud.tags.withIndex()) write(c, line, right - dp(48f), top + dp(17f + 17f * i), 13f, 1)
        if (settings.showRate) {
            // Those who watch have no ping, and a name at the bottom.
            if (hud.watching == null) write(c, "$rate fps   ${hud.ping} ms   ${hud.updates} updates/s", mid, bottom, 11f, Color.LTGRAY, heavy = false)
            else write(c, "$rate fps   ${hud.updates} updates/s", left + dp(218f), bottom, 11f, Color.LTGRAY, Paint.Align.LEFT, heavy = false)
        }
    }

    // ---------- The show before and after a match ----------
    private fun skipSpot() = Spot(Job.SKIP, right - dp(54f), height - maxOf(dp(BAR) / 2, inset.bottom + dp(20f)), dp(17f), dp(34f))
    private var showCard: Show.Card? = null
    private var cardSince = 0.0
    private var cardLeft = 0.0  // when it began to go, or 0

    /** Writes who is on, as on television, over a picture that somebody else takes. */
    private fun drawShow(c: Canvas, show: ShowHud) {
        if (show.flying) return
        val now = seconds()
        paint.style = Paint.Style.FILL; paint.color = Color.BLACK
        c.drawRect(0f, 0f, width.toFloat(), dp(BAR), paint)
        c.drawRect(0f, height - dp(BAR), width.toFloat(), height.toFloat(), paint)

        val card = show.card
        if (card != showCard) { showCard = card; cardSince = now; cardLeft = 0.0 }
        if (show.leaving && cardLeft == 0.0) cardLeft = now
        if (card != null) {
            val come = Show.smooth((now - cardSince) / CARD_COMES).toFloat()
            val gone = if (cardLeft > 0.0) Show.smooth((now - cardLeft) / CARD_GOES).toFloat() else 0f
            drawCard(c, card, come * (1f - gone), (1f - come) * -dp(60f) + gone * dp(40f))
            if (come < 1f || cardLeft > 0.0 && gone < 1f) postInvalidateOnAnimation()
        }
        if (!show.maySkip) return
        val s = skipSpot()
        box.set(s.x - s.w - s.r, s.y - s.r, s.x + s.w + s.r, s.y + s.r)
        paint.style = Paint.Style.FILL; paint.color = Color.argb(if (show.skipped) 60 else 150, 40, 44, 80); c.drawRoundRect(box, s.r, s.r, paint)
        paint.style = Paint.Style.STROKE; paint.strokeWidth = dp(1.5f); paint.color = Color.WHITE; paint.alpha = if (show.skipped) 70 else 170; c.drawRoundRect(box, s.r, s.r, paint)
        write(c, if (!show.skipped) "Skip" else if (show.audience > 1) "Skipped ${show.skips}/${show.audience}" else "Skipped", s.x, s.y + dp(5f), if (show.skipped) 12f else 15f, if (show.skipped) Color.LTGRAY else Color.WHITE)
    }

    private fun drawCard(c: Canvas, card: Show.Card, clear: Float, aside: Float) {
        if (clear <= 0.01f) return
        fun wide(s: String, size: Float, heavy: Boolean): Float { text.textSize = dp(size); text.typeface = if (heavy) bold else Typeface.SANS_SERIF; return text.measureText(s) }
        val most = width * 0.62f; val tint = color(card.team)
        val title = 40f * min(1f, most / wide(card.title, 40f, true).coerceAtLeast(1f)); val line = 18f * min(1f, most / wide(card.line, 18f, true).coerceAtLeast(1f))
        val icon = if (card.icon == null) 0f else dp(48f)
        val w = maxOf(wide(card.title, title, true), wide(card.line, line, true), wide(card.over, 14f, true)) + icon + dp(36f)
        val x = maxOf(left, width * 0.07f); val y1 = height - dp(BAR) - dp(16f); val y0 = y1 - dp(if (card.line.isEmpty()) 76f else 102f)
        // Everything on one sheet, so that it fades as one.
        box.set(0f, y0 - dp(8f), width.toFloat(), y1 + dp(8f))
        c.saveLayerAlpha(box, (255 * clear).toInt())
        c.translate(aside, 0f)
        box.set(x, y0, x + w, y1)
        paint.style = Paint.Style.FILL; paint.color = Color.argb(185, 8, 8, 26); c.drawRoundRect(box, dp(10f), dp(10f), paint)
        paint.color = if (card.team == null) CARD_LIGHT else tint
        box.set(x, y0, x + dp(6f), y1); c.drawRoundRect(box, dp(3f), dp(3f), paint)
        val at = x + dp(20f) + icon
        if (card.icon != null) drawPrize(c, card.icon!!, x + dp(18f) + icon / 2 - dp(4f), (y0 + y1) / 2, dp(19f))
        write(c, card.over, at, y0 + dp(23f), 14f, Color.LTGRAY, Paint.Align.LEFT)
        write(c, card.title, at, y0 + dp(62f), title, if (card.team == null) Color.WHITE else tint, Paint.Align.LEFT)
        write(c, card.line, at, y0 + dp(88f), line, Color.WHITE, Paint.Align.LEFT)
        c.restore()
    }

    /** Draws a star or a cup. Others there may be one day are left out. */
    private fun drawPrize(c: Canvas, icon: String, x: Float, y: Float, u: Float) {
        paint.style = Paint.Style.FILL; paint.color = CARD_LIGHT
        path.reset()
        when (icon) {
            "star" -> {
                for (i in 0 until 10) {
                    val r = if (i % 2 == 0) u else 0.45f * u; val a = Math.PI * i / 5 - Math.PI / 2
                    val px = x + r * kotlin.math.cos(a).toFloat(); val py = y + r * kotlin.math.sin(a).toFloat()
                    if (i == 0) path.moveTo(px, py) else path.lineTo(px, py)
                }
                path.close(); c.drawPath(path, paint)
            }
            "trophy" -> {
                box.set(x - 0.6f * u, y - 1.5f * u, x + 0.6f * u, y + 0.3f * u); c.drawArc(box, 0f, 180f, true, paint)
                c.drawRect(x - 0.6f * u, y - 0.9f * u, x + 0.6f * u, y - 0.55f * u, paint)
                c.drawRect(x - 0.13f * u, y + 0.2f * u, x + 0.13f * u, y + 0.7f * u, paint)
                c.drawRect(x - 0.5f * u, y + 0.65f * u, x + 0.5f * u, y + 0.95f * u, paint)
                paint.style = Paint.Style.STROKE; paint.strokeWidth = 0.16f * u
                for (side in intArrayOf(-1, 1)) { box.set(x + side * 0.6f * u - 0.32f * u, y - 0.8f * u, x + side * 0.6f * u + 0.32f * u, y - 0.1f * u); c.drawArc(box, if (side < 0) 90f else -90f, 180f, false, paint) }
            }
        }
    }

    // ---------- The commander's hints ----------
    private val icons = HintIcons()
    private var ordersNumber: Int? = null
    private var ordersSince = 0.0

    /** Writes what the commander would have you do, with the bottom of the letters at [y]. */
    private fun drawOrders(c: Canvas, o: HintLine, y: Float) {
        val now = seconds()
        if (o.number != ordersNumber) { ordersNumber = o.number; ordersSince = now }
        val age = ((now - ordersSince) / PULSE_SECONDS).toFloat()
        val beat = if (age < 1f) kotlin.math.sin(Math.PI.toFloat() * age) else 0f
        if (age < 1f) postInvalidateOnAnimation()

        text.typeface = bold
        // Long ones get smaller, so as not to run into what is written on both sides.
        val most = min(dp(250f), right - left - dp(200f))
        text.textSize = dp(15f)
        val size = 15f * min(1f, most / text.measureText(o.text)).coerceAtLeast(0.6f)
        text.textSize = dp(size)
        val gap = dp(6f); val pic = dp(15f)
        val soon = when (val s = o.soon) { null -> ""; 0 -> "now"; else -> "$s s" }
        val words = text.measureText(o.text)
        // As wide for any number, or it would shiver as it counts down.
        val count = if (soon.isEmpty()) 0f else maxOf(text.measureText("00 s"), text.measureText(soon))
        val wide = pic + gap + words + (if (o.low) gap + pic else 0f) + (if (o.grenade) gap + pic else 0f) + (if (soon.isEmpty()) 0f else 1.5f * gap + pic + 0.7f * gap + count)
        val mid = width / 2f; val line = y - dp(5f)

        c.save()
        c.scale(1f + 0.18f * beat, 1f + 0.18f * beat, mid, line)
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(120, 6, 6, 20)
        box.set(mid - wide / 2 - dp(9f), line - dp(11f), mid + wide / 2 + dp(9f), line + dp(11f))
        c.drawRoundRect(box, dp(11f), dp(11f), paint)
        if (beat > 0f) {
            paint.style = Paint.Style.STROKE; paint.strokeWidth = dp(1.5f); paint.color = HINT_LIGHT; paint.alpha = (255 * beat).toInt()
            c.drawRoundRect(box, dp(11f), dp(11f), paint)
        }
        var x = mid - wide / 2
        icons.draw(c, paint, o.icon, x + pic / 2, line, pic, HINT_LIGHT); x += pic + gap
        write(c, o.text, x, y, size, Color.WHITE, Paint.Align.LEFT); x += words
        if (o.low) { x += gap; icons.low(c, paint, x + pic / 2, line, pic, HINT_LIGHT); x += pic }
        if (o.grenade) { x += gap; icons.grenade(c, paint, x + pic / 2, line, pic, HINT_LIGHT); x += pic }
        if (soon.isNotEmpty()) {
            x += 1.5f * gap; icons.clock(c, paint, x + pic / 2, line, pic, HINT_LIGHT); x += pic + 0.7f * gap
            write(c, soon, x, y, size, HINT_LIGHT, Paint.Align.LEFT)
        }
        c.restore()
        if (o.plan.isNotEmpty()) write(c, "Plan: ${o.plan}", mid, y + dp(18f), 11f, Color.LTGRAY)
    }

    private fun drawMiddle(c: Canvas, hud: HudState) {
        val mid = width / 2f
        if (hud.watching?.way == Way.ABOVE) {
            // On one line at the top, out of the way of the arena.
            if (hud.banner.isEmpty()) return
            write(c, hud.banner.joinToString("   "), mid, top + dp(72f), 16f, color(hud.bannerTeam))
            hud.capturing?.let { bar(c, it, top + dp(77f), color(hud.bannerTeam)) }
            return
        }
        if (hud.orders != null && hud.banner.isNotEmpty()) {
            // Smaller and on one line, below what the commander says.
            val y = top + dp(if (hud.orders?.plan.isNullOrEmpty()) 100f else 114f)
            write(c, hud.banner.joinToString("   "), mid, y, 20f, color(hud.bannerTeam))
            hud.capturing?.let { bar(c, it, y + dp(6f), color(hud.bannerTeam)) }
            if (hud.hint.isNotEmpty()) write(c, hud.hint, mid, height * 0.72f, 15f)
            return
        }
        val at = height * 0.27f
        for ((i, line) in hud.banner.withIndex()) write(c, line, mid, at + dp(if (i == 0) 0f else 28f), if (i == 0) 28f else 20f, color(hud.bannerTeam))
        hud.capturing?.let {
            bar(c, it, at + dp(38f), color(hud.bannerTeam))
        }
        if (hud.hint.isNotEmpty()) write(c, hud.hint, mid, height * 0.72f, 15f)
    }

    private fun bar(c: Canvas, share: Float, y: Float, color: Int) {
        val mid = width / 2f; val half = dp(90f)
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(140, 0, 0, 0)
        box.set(mid - half, y, mid + half, y + dp(8f)); c.drawRoundRect(box, dp(4f), dp(4f), paint)
        paint.color = color
        box.set(mid - half, y, mid - half + 2 * half * share, y + dp(8f)); c.drawRoundRect(box, dp(4f), dp(4f), paint)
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

    private var healthWas = 1.0
    private var hurtAt = -1.0

    /** Draws a bar for every hit you can still take, and a red edge around the screen when you lose one. */
    private fun drawHealth(c: Canvas, hud: HudState) {
        val now = seconds()
        if (hud.alive && hud.health < healthWas) hurtAt = now
        healthWas = hud.health
        val fade = 1f - ((now - hurtAt) / HURT_SECONDS).toFloat()
        if (hurtAt > 0 && fade > 0f) {
            paint.style = Paint.Style.STROKE; paint.strokeWidth = dp(26f)
            paint.color = Color.rgb(255, 40, 30); paint.alpha = (170 * fade).toInt()
            c.drawRect(0f, 0f, width.toFloat(), height.toFloat(), paint)
            postInvalidateOnAnimation()
        }
        if (!hud.alive || hud.mostHealth < 2) return
        val wide = dp(38f); val gap = dp(6f); val y = bottom - dp(20f)  // above the line with the frame rate
        var x = width / 2f - (hud.mostHealth * (wide + gap) - gap) / 2
        for (i in 0 until hud.mostHealth) {
            box.set(x, y - dp(10f), x + wide, y)
            paint.style = Paint.Style.FILL
            paint.color = Color.argb(150, 6, 6, 20)
            c.drawRoundRect(box, dp(3f), dp(3f), paint)
            val full = (hud.health - i).coerceIn(0.0, 1.0).toFloat()  // a scatter takes off halves
            paint.color = if (hud.health <= 1.0) RED_LIGHT else Color.rgb(110, 240, 140)
            box.right = x + wide * full
            if (full > 0f) c.drawRoundRect(box, dp(3f), dp(3f), paint)
            box.right = x + wide
            paint.style = Paint.Style.STROKE; paint.strokeWidth = dp(1f); paint.color = Color.argb(150, 255, 255, 255)
            c.drawRoundRect(box, dp(3f), dp(3f), paint)
            x += wide + gap
        }
    }

    private fun drawControls(c: Canvas, hud: HudState) {
        drawHealth(c, hud)
        val held = fingers.values.map { it.job }.toSet()
        for (s in spots) {
            when (s.job) {
                Job.FIRE, Job.FIRE_LEFT -> {
                    drawButton(c, s, s.job in held, RED_LIGHT)
                    drawAmmo(c, hud, s, words = s.job == Job.FIRE)
                    if (s.job == Job.FIRE_LEFT) drawIcon(c, s)
                }
                Job.GRENADE -> {
                    val alpha = if (hud.hasGrenade) 255 else 90
                    drawButton(c, s, s.job in held && hud.hasGrenade, if (hud.hasGrenade) Color.WHITE else Color.GRAY)
                    hud.grenade?.let { arc(c, s, it, Color.rgb(255, 170, 40), 5f) }
                    val left = hud.grenadeIn
                    if (left != null) write(c, "$left", s.x, s.y + dp(7f), 20f, Color.LTGRAY) else drawIcon(c, s, alpha)
                }
                Job.BLASTER -> choice?.blaster?.let { drawLong(c, s, it.label, if (hud.wanted != it) "Next: ${hud.wanted?.label}" else if (hud.wantedGadget != hud.gadget) "Next: ${hud.wantedGadget?.label}" else "Blaster", picking) }
                Job.EYES -> hud.throughEyes?.let { drawLong(c, s, if (it) "First person" else "Behind", "View", false) }
                Job.WALK -> { drawButton(c, s, controls.walk); write(c, "Walk", s.x, s.y + dp(4.5f), 13f, Color.WHITE) }
                Job.SCORES -> { drawButton(c, s, scores); drawIcon(c, s) }
                else -> { drawButton(c, s, s.job in held); drawIcon(c, s) }
            }
        }
        if (!settings.fireButtons) drawAmmo(c, hud, Spot(Job.FIRE, right - dp(118f), bottom - dp(30f), dp(25f)), words = true)
        drawStick(c)
        if (choosing) for (s in shownCards) {
            val blaster = CARDS[s.job]; val gadget = GADGET_CARDS[s.job]
            if (blaster != null) drawCard(c, s, blaster.label, if (hud.taken && blaster == hud.wanted) listOf("two have it, so", "you get ${hud.blaster?.label}") else blaster.about, blaster == hud.wanted)
            if (gadget != null) drawCard(c, s, gadget.label, gadget.about, gadget == hud.wantedGadget)
        }
    }

    /** Draws something to choose, and what it is good for. */
    private fun drawCard(c: Canvas, s: Spot, label: String, about: List<String>, lit: Boolean) {
        box.set(s.x - s.w - s.r, s.y - s.r, s.x + s.w + s.r, s.y + s.r)
        paint.style = Paint.Style.FILL
        paint.color = if (lit) Color.argb(215, 32, 70, 130) else Color.argb(170, 10, 10, 30); c.drawRoundRect(box, dp(10f), dp(10f), paint)
        paint.style = Paint.Style.STROKE; paint.strokeWidth = dp(if (lit) 2.5f else 1.5f)
        paint.color = Color.WHITE; paint.alpha = if (lit) 255 else 130; c.drawRoundRect(box, dp(10f), dp(10f), paint)
        write(c, label, s.x, s.y - dp(9f), 16f)
        for ((i, line) in about.withIndex()) write(c, line, s.x, s.y + dp(7f + 13f * i), 11f, Color.LTGRAY, heavy = false)
    }

    private fun drawAmmo(c: Canvas, hud: HudState, s: Spot, words: Boolean) {
        val reloading = hud.reloading
        if (reloading != null) arc(c, s, reloading, Color.LTGRAY)
        else if (hud.alive) arc(c, s, hud.ammo.toFloat() / hud.magazine.coerceAtLeast(1), RED_LIGHT)
        if (!words) return
        val size = s.r / dp(42f)
        if (reloading != null) write(c, "Reload", s.x, s.y + dp(5f) * size, maxOf(11f, 14f * size))
        else write(c, "${hud.ammo}", s.x, s.y + dp(9f) * size, 26f * size)
    }

    private fun drawStick(c: Canvas) {
        val stick = loose.stick
        val reach = dp(STICK)
        val x = stick?.let { dp(it.x.toFloat()) } ?: restX; val y = stick?.let { dp(it.y.toFloat()) } ?: restY
        drawButton(c, Spot(Job.FREE, x, y, reach), false)
        val ox = stick?.let { dp((it.fingerX - it.x).toFloat()) } ?: 0f; val oy = stick?.let { dp((it.fingerY - it.y).toFloat()) } ?: 0f
        val pull = min(1f, reach / hypot(ox, oy).coerceAtLeast(1f))
        drawButton(c, Spot(Job.FREE, x + ox * pull, y + oy * pull, dp(24f)), stick != null)
    }

    private fun drawWatching(c: Canvas, hud: WatchHud) {
        val held = fingers.values.map { it.job }.toSet()
        for (s in spots) when (s.job) {
            Job.WAY -> drawLong(c, s, when (hud.way) { Way.FOLLOW -> "Follow"; Way.EYES -> "First person"; Way.ABOVE -> "From above"; Way.FREE -> "Fly" }, "View", false)
            Job.AUTO -> drawLong(c, s, if (hud.auto) "On" else "Off", "Find the action", hud.auto)
            Job.SCORES -> { drawButton(c, s, scores); drawIcon(c, s) }
            else -> { drawButton(c, s, s.job in held); drawIcon(c, s) }
        }
        if (hud.way == Way.FREE) drawStick(c)
        if (hud.way.ofRobot && hud.name.isNotEmpty()) drawPlate(c, hud)
        val hint = when (hud.way) {
            Way.FOLLOW -> "Drag to look around"
            Way.EYES -> "What this robot sees"
            Way.ABOVE -> "Pinch to zoom, drag to move"
            Way.FREE -> "Move on the left, look on the right"
        }
        if (seconds() < hintUntil) {
            write(c, hint, width / 2f, bottom - dp(36f), 14f)
            postInvalidateDelayed(300)
        }
    }

    /** Draws a long button with what it is for, and what it is set to below that. */
    private fun drawLong(c: Canvas, s: Spot, value: String, what: String, lit: Boolean) {
        box.set(s.x - s.w - s.r, s.y - s.r, s.x + s.w + s.r, s.y + s.r)
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(120, 10, 10, 30); c.drawRoundRect(box, s.r, s.r, paint)
        paint.color = if (lit) BLUE_LIGHT else Color.WHITE
        paint.alpha = if (lit) 90 else 28; c.drawRoundRect(box, s.r, s.r, paint)
        paint.style = Paint.Style.STROKE; paint.strokeWidth = dp(1.5f)
        paint.alpha = 150; c.drawRoundRect(box, s.r, s.r, paint)
        write(c, what, s.x, s.y - dp(3f), 10f, Color.LTGRAY, heavy = false)
        write(c, value, s.x, s.y + dp(12f), 14f)
    }

    /** Draws the name of the robot you follow, and what there is to say about it. */
    private fun drawPlate(c: Canvas, hud: WatchHud) {
        val mid = width / 2f; val y = bottom - dp(5f)
        text.typeface = bold
        text.textSize = dp(17f); val name = text.measureText(hud.name)
        val about = listOfNotNull(hud.rating?.takeIf { settings.showRatings }?.let { "MMR $it" }, hud.note.ifEmpty { null }).joinToString("   ")
        text.textSize = dp(13f); val note = if (about.isEmpty()) 0f else text.measureText(about) + dp(10f)
        val half = (name + note) / 2
        box.set(mid - half - dp(14f), y - dp(20f), mid + half + dp(14f), y + dp(9f))
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(150, 6, 6, 20); c.drawRoundRect(box, dp(9f), dp(9f), paint)
        // A bar in the colour of the team, or of the flag if it has one.
        paint.color = if (hud.carries) FLAG_LIGHT else color(hud.team)
        c.drawRect(mid - half, y - dp(20f), mid + half, y - dp(17.5f), paint)
        write(c, hud.name, mid - half, y, 17f, if (hud.alive) color(hud.team) else Color.GRAY, Paint.Align.LEFT)
        write(c, about, mid + half, y, 13f, if (hud.carries) FLAG_LIGHT else Color.LTGRAY, Paint.Align.RIGHT)
    }

    private fun drawIcon(c: Canvas, s: Spot, alpha: Int = 255) {
        val u = s.r * 0.42f
        paint.color = Color.WHITE
        paint.alpha = alpha
        paint.strokeWidth = dp(2.5f)
        paint.style = Paint.Style.STROKE
        when (s.job) {
            Job.PREVIOUS, Job.NEXT -> {
                val way = if (s.job == Job.NEXT) 1 else -1
                path.reset()
                path.moveTo(s.x - way * u * 0.4f, s.y - u); path.lineTo(s.x + way * u * 0.6f, s.y); path.lineTo(s.x - way * u * 0.4f, s.y + u)
                c.drawPath(path, paint)
            }
            Job.JUMP, Job.UP, Job.DOWN -> {
                val way = if (s.job == Job.JUMP || s.job == Job.UP) -1 else 1
                for (n in 0..1) {
                    path.reset()
                    val y = s.y + way * (n - 0.75f) * u * 0.9f
                    path.moveTo(s.x - u, y); path.lineTo(s.x, y + way * u * 0.8f); path.lineTo(s.x + u, y)
                    c.drawPath(path, paint)
                }
            }
            Job.GRENADE -> if (hud?.gadget == Gadget.SMOKE) {
                paint.style = Paint.Style.FILL
                c.drawCircle(s.x, s.y, u, paint)
                val colour = paint.color; paint.color = Color.BLACK; c.drawCircle(s.x, s.y, 0.78f * u, paint); paint.color = colour
                paint.style = Paint.Style.STROKE
            } else if (hud?.gadget == Gadget.SENSOR) {
                for (r in listOf(0.55f, 1.0f)) { box.set(s.x - r * u, s.y + 0.45f * u - r * u, s.x + r * u, s.y + 0.45f * u + r * u); c.drawArc(box, 215f, 110f, false, paint) }
                paint.style = Paint.Style.FILL; c.drawCircle(s.x, s.y + 0.45f * u, 0.24f * u, paint); paint.style = Paint.Style.STROKE
            } else {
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

    private companion object {
        val CARDS = linkedMapOf(Job.PULSE to Blaster.PULSE, Job.SCATTER to Blaster.SCATTER, Job.LONGSHOT to Blaster.LONGSHOT)
        val GADGET_CARDS = linkedMapOf(Job.BLAST to Gadget.BLAST, Job.SMOKE to Gadget.SMOKE, Job.SENSOR to Gadget.SENSOR)
        const val PULSE_SECONDS = 0.5
        const val HURT_SECONDS = 0.45  // that the edge of the screen is red after a hit
        val WARNING = Color.rgb(255, 190, 70)
        const val STICK = 58f  // how far it goes, in dp
        const val BAR = 30f  // how high the black bars of the show are, in dp
        const val CARD_COMES = 0.3  // seconds
        const val CARD_GOES = 0.22
        val CARD_LIGHT = Color.rgb(255, 214, 90)
    }

    // ---------- Scores ----------
    private fun drawScores(c: Canvas, hud: HudState) {
        val rated = settings.showRatings
        val wide = min(dp(if (rated) 780f else 680f), right - left - dp(120f)); val from = width / 2f - wide / 2
        val teams = listOf(RED, BLUE).map { t -> players.filter { it.team == t }.sortedByDescending { it.tags } }
        val rows = teams.maxOf { it.size }.coerceAtLeast(1)
        val line = min(dp(24f), (bottom - top - dp(110f)) / (rows + 2.3f)); val y0 = top + dp(58f)
        paint.style = Paint.Style.FILL
        paint.color = Color.argb(205, 10, 10, 28)
        box.set(from - dp(12f), y0, from + wide + dp(12f), y0 + line * (rows + 2.3f) + dp(10f))
        c.drawRoundRect(box, dp(10f), dp(10f), paint)
        val me = client?.session?.pid
        for ((t, team) in teams.withIndex()) {
            val x = from + t * (wide / 2 + dp(8f)); val w = wide / 2 - dp(8f)
            val columns = if (rated) listOf("MMR" to 0.5f, "Tags" to 0.63f, "Outs" to 0.74f, "Caps" to 0.85f, "Ping" to 0.96f)
                else listOf("Tags" to 0.52f, "Outs" to 0.66f, "Caps" to 0.8f, "Ping" to 0.95f)
            write(c, if (t == RED) "RED  ${hud.score[RED]}" else "BLUE  ${hud.score[BLUE]}", x, y0 + line, 15f, color(t), Paint.Align.LEFT)
            for ((name, at) in columns) write(c, name, x + w * at, y0 + line, 10f, Color.LTGRAY, heavy = false)
            // Below the score, who leads them.
            val leader = hud.commanders[t]?.let { "Commander $it" }
            leader?.let { write(c, it, x, y0 + line * 2, 13f, Color.WHITE, Paint.Align.LEFT) }
            if (rated) Rating.of(team)?.let {
                text.textSize = dp(13f); text.typeface = bold
                val after = if (leader == null) 0f else text.measureText(leader) + dp(12f)
                write(c, "Team MMR $it", x + after, y0 + line * 2, 13f, Color.LTGRAY, Paint.Align.LEFT)
            }
            for ((i, p) in team.withIndex()) {
                val y = y0 + line * (i + 3)
                if (p.pid == me) {
                    paint.color = Color.argb(60, 255, 255, 255)
                    c.drawRect(x - dp(4f), y - line * 0.72f, x + w + dp(4f), y + line * 0.28f, paint)
                }
                // What the others have, you find out by looking.
                var name = if (t == hud.team && hud.blaster != null) "${p.name} (${p.blaster.label})" else p.name
                text.textSize = dp(13f); text.typeface = bold
                while (name.length > 1 && text.measureText(name) > w * (if (rated) 0.41f else 0.44f)) name = name.dropLast(1)
                write(c, name, x, y, 13f, if (!p.alive) Color.GRAY else if (p.human && t == hud.team && p.pid != me) FRIEND_LIGHT else color(t), Paint.Align.LEFT)
                for ((value, column) in (listOfNotNull(if (rated) p.rating ?: "–" else null) + listOf(p.tags, p.outs, p.captures, p.ping)).zip(columns)) write(c, "$value", x + w * column.second, y, 13f, heavy = false)
            }
        }
    }
}
