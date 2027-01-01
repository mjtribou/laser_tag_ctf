package ctf.lasertag.app

import android.app.Activity
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.media.AudioManager
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.view.Gravity
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.Surface
import android.view.SurfaceHolder
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.ScrollView
import ctf.lasertag.core.Controls
import ctf.lasertag.core.GameClient
import ctf.lasertag.core.Visit
import ctf.lasertag.core.WatchControls
import javax.microedition.khronos.egl.EGL10
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.egl.EGLDisplay
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.sign

/** The game itself: the picture, the buttons over it, and the connection. With [WATCH] it only shows a match. */
class PlayActivity : Activity() {
    private lateinit var settings: Settings
    private val notes by lazy { notes(this) }
    private lateinit var surface: GLSurfaceView
    private lateinit var renderer: GameRenderer
    private lateinit var screen: TouchScreen
    private lateinit var root: FrameLayout
    private var menu: View? = null
    private val controls = Controls()
    private var watch: WatchControls? = null
    private val later = Handler(Looper.getMainLooper())
    private var client: GameClient? = null
    private val leaveNow = Runnable { client?.leave(); client = null }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        settings = Settings(this)
        controls.blaster = settings.blaster; controls.gadget = settings.gadget
        controls.eyes = settings.eyes
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        volumeControlStream = AudioManager.STREAM_MUSIC

        if (intent.getBooleanExtra(WATCH, false)) watch = WatchControls()
        val miniMap = MapLayer(this, settings)
        screen = TouchScreen(this, settings, controls, watch, miniMap, { renderer.hintEdge = it }) { openMenu() }
        renderer = GameRenderer(assets, settings, controls, watch, Speaker.of(this), screen::show, ::feel) { notes.add(it) }
        surface = GLSurfaceView(this).apply {
            setEGLContextClientVersion(3)
            setEGLConfigChooser(ChooseConfig(if (settings.quality > 0) 4 else 0))
            preserveEGLContextOnPause = true
            setRenderer(renderer)
            addOnLayoutChangeListener { _, l, t, r, b, _, _, _, _ -> shrink(r - l, b - t); renderer.screenHeight = (b - t) / resources.displayMetrics.density.toDouble() }
            holder.addCallback(object : SurfaceHolder.Callback {
                override fun surfaceCreated(h: SurfaceHolder) = askForSpeed(h.surface)
                override fun surfaceChanged(h: SurfaceHolder, f: Int, w: Int, t: Int) {}
                override fun surfaceDestroyed(h: SurfaceHolder) {}
            })
        }
        root = FrameLayout(this).apply {
            addView(surface, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(miniMap, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(screen, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        }
        setContentView(root)
        if (Build.VERSION.SDK_INT >= 33) onBackInvokedDispatcher.registerOnBackInvokedCallback(0) { back() }
    }

    /** Draws fewer dots than the screen has, unless a sharp picture is wanted. The chip stretches it. */
    private fun shrink(w: Int, h: Int) {
        if (w <= 0 || h <= 0) return
        val share = listOf(0.55f, 0.75f, 1f)[settings.quality.coerceIn(0, 2)]
        surface.holder.setFixedSize((w * share).toInt(), (h * share).toInt())
    }

    private fun askForSpeed(s: Surface) {
        if (Build.VERSION.SDK_INT < 30) return
        @Suppress("DEPRECATION") val fastest = windowManager.defaultDisplay.supportedModes.maxOf { it.refreshRate }
        try { s.setFrameRate(minOf(fastest, 120f), Surface.FRAME_RATE_COMPATIBILITY_DEFAULT) } catch (_: IllegalStateException) {}
    }

    // ---------- Coming and going ----------
    override fun onStart() {
        super.onStart()
        later.removeCallbacks(leaveNow)
        if (client == null) {
            val ticket = intent.getStringExtra(TICKET).orEmpty()
            val (host, port) = if (ticket.isEmpty()) settings.host to settings.port else settings.ladder.first to intent.getIntExtra(PORT, 0)
            val visit = Visit(settings.name, watch != null, renderer.usualRules, notes::add, if (ticket.isEmpty()) settings.code else "", ticket, settings.outfit, { settings.showSeen }, { settings.showSeen = true })
            client = GameClient(host, port, visit, renderer::loadArena).also {
                it.onOver = { runOnUiThread { finish() } }
                renderer.client = it
                screen.skip = renderer::skipShow
                screen.client = it
                it.start()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        surface.onResume()
        Speaker.of(this).resume()
    }

    override fun onPause() {
        letGo()
        renderer.pause()
        surface.onPause()
        Speaker.of(this).run { silence(); pause() }
        super.onPause()
    }

    override fun onStop() {
        super.onStop()
        // Keep the place for a moment, for a glance at something else. After that, make room: a
        // phone that has gone to sleep does not read the server's updates.
        if (isFinishing) leaveNow.run() else later.postDelayed(leaveNow, KEEP_PLACE)
    }

    override fun onDestroy() {
        later.removeCallbacks(leaveNow)
        leaveNow.run()
        renderer.stop()
        super.onDestroy()
    }

    override fun onWindowFocusChanged(focused: Boolean) {
        super.onWindowFocusChanged(focused)
        if (focused) hideBars() else letGo()
    }

    private fun letGo() {
        screen.release()
        controls.release()
        renderer.padTurnYaw = 0.0
        renderer.padTurnPitch = 0.0
    }

    @Suppress("DEPRECATION")
    private fun hideBars() {
        window.decorView.systemUiVisibility = View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY or View.SYSTEM_UI_FLAG_FULLSCREEN or
            View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or View.SYSTEM_UI_FLAG_LAYOUT_STABLE or
            View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
    }

    // ---------- Menu ----------
    @Deprecated("Deprecated in Java")
    override fun onBackPressed() = back()

    private fun back() { if (menu == null) openMenu() else closeMenu() }

    private fun openMenu() {
        if (menu != null) return
        letGo()
        val panel = column(
            label("Laser tag", 20f, Color.WHITE),
            button("Carry on", Color.rgb(38, 100, 220)) { closeMenu() },
            button(if (watch != null) "Stop watching" else "Leave the game", Color.rgb(170, 45, 35)) { finish() },
            *playSettings(settings).toTypedArray(),
        ).apply {
            setPadding(dp(20f), dp(10f), dp(20f), dp(16f))
            background = GradientDrawable().apply { cornerRadius = dp(12f).toFloat(); setColor(Color.argb(235, 18, 17, 42)) }
        }
        val shade = FrameLayout(this).apply {
            setBackgroundColor(Color.argb(120, 0, 0, 0))
            isClickable = true
            setOnClickListener { closeMenu() }
            val scroll = ScrollView(this@PlayActivity).apply { addView(panel); isClickable = true }
            addView(scroll, FrameLayout.LayoutParams(dp(420f), WRAP_CONTENT, Gravity.CENTER).apply { topMargin = dp(12f); bottomMargin = dp(12f) })
        }
        root.addView(shade, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        menu = shade
    }

    private fun closeMenu() {
        root.removeView(menu ?: return)
        menu = null
        screen.settingsChanged()
        hideBars()
    }

    // ---------- Vibration ----------
    private fun feel(what: GameRenderer.Feel) {
        if (!settings.vibrate) return
        @Suppress("DEPRECATION") val motor = getSystemService(VIBRATOR_SERVICE) as Vibrator
        motor.vibrate(VibrationEffect.createOneShot(when (what) { GameRenderer.Feel.OUT -> 180L; GameRenderer.Feel.HURT -> 80L; else -> 35L }, VibrationEffect.DEFAULT_AMPLITUDE))
    }

    // ---------- Gamepad ----------
    private var padMoved = false

    override fun onGenericMotionEvent(e: MotionEvent): Boolean {
        if (!e.isFromSource(InputDevice.SOURCE_JOYSTICK) || e.action != MotionEvent.ACTION_MOVE || menu != null) return super.onGenericMotionEvent(e)
        fun stick(x: Int, y: Int): Pair<Double, Double> {
            val dx = e.getAxisValue(x).toDouble(); val dy = -e.getAxisValue(y).toDouble()
            val far = hypot(dx, dy)
            if (far < DEAD) return 0.0 to 0.0
            val share = ((far - DEAD) / (1 - DEAD)).coerceAtMost(1.0) / far
            return dx * share to dy * share
        }
        val (strafe, forward) = stick(MotionEvent.AXIS_X, MotionEvent.AXIS_Y)
        val moving = strafe != 0.0 || forward != 0.0
        if (moving || padMoved) { controls.strafe = strafe; controls.forward = forward }
        padMoved = moving
        val (turn, lift) = stick(MotionEvent.AXIS_Z, MotionEvent.AXIS_RZ)
        val speed = 900.0 * settings.turning  // degrees a second with the stick all the way over
        renderer.padTurnYaw = -sign(turn) * abs(turn * turn) * speed
        renderer.padTurnPitch = sign(lift) * lift * lift * 0.6 * speed * (if (settings.invertPitch) -1 else 1)
        if (watch != null) return true
        val fire = maxOf(e.getAxisValue(MotionEvent.AXIS_RTRIGGER), e.getAxisValue(MotionEvent.AXIS_GAS)) > 0.4f
        if (fire != padFire) { padFire = fire; if (fire) controls.pressFire() else controls.fire = false }
        val grenade = maxOf(e.getAxisValue(MotionEvent.AXIS_LTRIGGER), e.getAxisValue(MotionEvent.AXIS_BRAKE)) > 0.4f
        if (grenade != padGrenade) { padGrenade = grenade; controls.grenade = grenade }
        return true
    }

    private var padFire = false
    private var padGrenade = false

    override fun dispatchKeyEvent(e: KeyEvent): Boolean {
        if (menu != null || !e.isFromSource(InputDevice.SOURCE_GAMEPAD)) return super.dispatchKeyEvent(e)
        val down = e.action == KeyEvent.ACTION_DOWN
        if (down && e.repeatCount > 0) return true
        if (screen.showing && e.keyCode != KeyEvent.KEYCODE_BUTTON_START) {
            if (down && e.keyCode == KeyEvent.KEYCODE_BUTTON_A) renderer.skipShow()
            return true
        }
        watch?.let { if (watchKey(it, e.keyCode, down)) return true }
        when (e.keyCode) {
            KeyEvent.KEYCODE_BUTTON_A -> if (down) controls.pressJump() else controls.jump = false
            KeyEvent.KEYCODE_BUTTON_B, KeyEvent.KEYCODE_BUTTON_THUMBR -> if (down) controls.walk = !controls.walk
            KeyEvent.KEYCODE_BUTTON_R1, KeyEvent.KEYCODE_BUTTON_R2 -> if (down) controls.pressFire() else controls.fire = false
            KeyEvent.KEYCODE_BUTTON_L1, KeyEvent.KEYCODE_BUTTON_L2 -> controls.grenade = down
            KeyEvent.KEYCODE_BUTTON_Y, KeyEvent.KEYCODE_BUTTON_SELECT -> if (down) screen.toggleScores()
            KeyEvent.KEYCODE_BUTTON_START -> if (down) openMenu()
            KeyEvent.KEYCODE_BUTTON_X -> if (down) screen.nextBlaster()
            KeyEvent.KEYCODE_BUTTON_THUMBL -> if (down) screen.nextGadget()
            else -> return super.dispatchKeyEvent(e)
        }
        return true
    }

    /** Handles a key while watching. Returns false for those that do the same as in a game. */
    private fun watchKey(watch: WatchControls, key: Int, down: Boolean): Boolean {
        when (key) {
            KeyEvent.KEYCODE_BUTTON_A -> watch.lift = if (down) 1.0 else 0.0
            KeyEvent.KEYCODE_BUTTON_B -> watch.lift = if (down) -1.0 else 0.0
            KeyEvent.KEYCODE_BUTTON_R1 -> if (down) watch.pick(1)
            KeyEvent.KEYCODE_BUTTON_L1 -> if (down) watch.pick(-1)
            KeyEvent.KEYCODE_BUTTON_X -> if (down) screen.changeWay()
            KeyEvent.KEYCODE_BUTTON_THUMBR -> if (down) watch.toggleAuto()
            KeyEvent.KEYCODE_BUTTON_Y, KeyEvent.KEYCODE_BUTTON_SELECT, KeyEvent.KEYCODE_BUTTON_START -> return false
        }
        return true
    }

    companion object {
        /** Whether to only watch, in the intent that starts this. */
        const val WATCH = "watch"
        /** The ticket and the port of a match on the ladder. */
        const val TICKET = "ticket"
        const val PORT = "port"
        private const val KEEP_PLACE = 4000L  // milliseconds
        private const val DEAD = 0.14
    }
}

/** Asks for smooth edges if possible, and always for a fine depth buffer. */
class ChooseConfig(private val samples: Int) : GLSurfaceView.EGLConfigChooser {
    override fun chooseConfig(egl: EGL10, display: EGLDisplay): EGLConfig {
        for (depth in listOf(24, 16)) for (n in listOf(samples, 0).distinct()) {
            val want = intArrayOf(
                EGL10.EGL_RED_SIZE, 8, EGL10.EGL_GREEN_SIZE, 8, EGL10.EGL_BLUE_SIZE, 8, EGL10.EGL_DEPTH_SIZE, depth,
                EGL10.EGL_RENDERABLE_TYPE, 0x40, EGL10.EGL_SAMPLE_BUFFERS, if (n > 0) 1 else 0, EGL10.EGL_SAMPLES, n, EGL10.EGL_NONE,
            )
            val found = arrayOfNulls<EGLConfig>(1); val count = IntArray(1)
            if (egl.eglChooseConfig(display, want, found, 1, count) && count[0] > 0) return found[0]!!
        }
        throw IllegalStateException("this phone cannot draw the game (it needs OpenGL ES 3)")
    }
}
