package ctf.lasertag.app

import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.SweepGradient
import android.media.AudioManager
import android.opengl.GLES30.*
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.SystemClock
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import ctf.lasertag.core.Blaster
import ctf.lasertag.core.Hats
import ctf.lasertag.core.Look
import ctf.lasertag.core.Mat4
import ctf.lasertag.core.Model
import ctf.lasertag.core.Outfit
import ctf.lasertag.core.Vec
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.atan
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/** Where you choose how your robot looks. What you choose is kept at once, and everyone sees it from the next match on. */
class RobotActivity : Activity() {
    private lateinit var settings: Settings
    private lateinit var surface: GLSurfaceView
    private lateinit var robot: TurningRobot
    private lateinit var choices: LinearLayout
    private var part = "marks"  // whose colours are shown

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        settings = Settings(this)
        volumeControlStream = AudioManager.STREAM_MUSIC
        robot = TurningRobot(this).apply { name = settings.name; outfit = settings.outfit }
        surface = GLSurfaceView(this).apply {
            setEGLContextClientVersion(3)
            setEGLConfigChooser(ChooseConfig(4))
            setRenderer(robot)
            setOnClickListener { robot.team = 1 - robot.team }
            contentDescription = "Your robot. Tap to see it in the other team"
        }
        choices = column()
        val scroll = ScrollView(this).apply { isFillViewport = true; addView(choices.apply { setPadding(dp(18f), dp(4f), dp(14f), dp(6f)) }) }
        val both = LinearLayout(this).apply {
            addView(surface, LinearLayout.LayoutParams(0, MATCH_PARENT, 2f))
            addView(scroll, LinearLayout.LayoutParams(0, MATCH_PARENT, 3f))
        }
        both.setOnApplyWindowInsetsListener { v, insets ->
            @Suppress("DEPRECATION") v.setPadding(insets.systemWindowInsetLeft, insets.systemWindowInsetTop, insets.systemWindowInsetRight, insets.systemWindowInsetBottom)
            insets
        }
        setContentView(both)
        draw()
    }

    override fun onResume() { super.onResume(); surface.onResume(); Speaker.of(this).run { playMusic("menu"); resume() } }
    override fun onPause() { Speaker.of(this).pause(); surface.onPause(); super.onPause() }
    override fun onDestroy() { robot.stop(); super.onDestroy() }

    private fun choose(outfit: Outfit) {
        settings.outfit = outfit
        robot.outfit = outfit
        draw()
    }

    private fun draw() {
        val now = settings.outfit
        val (hat, skin) = Hats.pick(settings.name, now.hat, now.skin)
        choices.removeAllViews()
        fun add(v: View, above: Float = 5f) = choices.addView(v, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(above) })
        add(LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            addView(label("Your robot", 22f, Color.WHITE), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(button("Surprise me", Color.rgb(38, 100, 220)) { choose(Outfit.any()) }.small())
            addView(button("Back", Color.rgb(58, 56, 96)) { finish() }.small(), LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginStart = dp(8f) })
        })
        add(names("Hat", Hats.HATS, hat) { choose(now.copy(hat = it)) })
        add(names("Pattern", Hats.SKINS, skin) { choose(now.copy(skin = it)) })
        add(names("Blaster", listOf(USUAL) + Outfit.BLASTER_SKINS, now.blasterSkin ?: if (now.blaster != null) "solid" else USUAL) {
            show("blaster")
            choose(if (it == USUAL) now.copy(blasterSkin = null, blaster = null) else now.copy(blasterSkin = it, blaster = now.blaster ?: "white"))
        })
        add(names("Colours", PARTS, part) { show(it); draw() })
        val colour = when (part) { "marks" -> now.stripes; "wheels" -> now.wheels; else -> now.blaster }
        for (row in (listOf(null) + Outfit.PALETTES.keys).chunked(10)) add(spots(row, colour) {
            choose(when (part) {
                "marks" -> now.copy(stripes = it)
                "wheels" -> now.copy(wheels = it)
                else -> now.copy(blaster = it, blasterSkin = if (it == null) null else now.blasterSkin ?: "solid")
            })
        }, 3f)
        add(label("The armour always has your team's colour. Tap the robot to see the other one.", 12f, Color.GRAY))
    }

    private fun show(what: String) { part = what; robot.near = what == "blaster" }

    private fun Button.small() = apply { textSize = 15f; setPadding(dp(16f), 0, dp(16f), 0); minHeight = dp(40f); minimumHeight = dp(40f) }

    private fun names(what: String, all: List<String>, now: String, then: (String) -> Unit) = LinearLayout(this).apply {
        gravity = Gravity.CENTER_VERTICAL
        addView(label(what), LinearLayout.LayoutParams(dp(58f), WRAP_CONTENT))
        for (one in all) addView(button(NAMES.getValue(one), if (one == now) Color.rgb(38, 100, 220) else Color.rgb(58, 56, 96)) { then(one) }.apply {
            textSize = 13f; maxLines = 1; setPadding(0, 0, 0, 0); minHeight = 0; minimumHeight = 0; minWidth = 0; minimumWidth = 0; isSelected = one == now
        }, LinearLayout.LayoutParams(0, dp(40f), 1f).apply { marginStart = dp(5f) })
    }

    private fun spots(row: List<String?>, now: String?, then: (String?) -> Unit) = LinearLayout(this).apply {
        for (one in row) addView(Spot(context, one, one == now).apply { setOnClickListener { then(one) } }, LinearLayout.LayoutParams(0, dp(42f), 1f))
        for (i in row.size until 10) addView(View(context), LinearLayout.LayoutParams(0, 1, 1f))
    }

    /** A round spot of a colour to choose, of all of them for a rainbow, or none for the usual. */
    private class Spot(context: Context, private val colour: String?, private val chosen: Boolean) : View(context) {
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        private val box = RectF()

        init { contentDescription = colour ?: "the usual"; isSelected = chosen }

        override fun onDraw(c: Canvas) {
            val x = width / 2f; val y = height / 2f; val r = minOf(x, y) * 0.94f
            fun disc(size: Float, color: Int) { paint.color = color; c.drawCircle(x, y, size * r, paint) }
            paint.style = Paint.Style.FILL
            disc(1f, if (chosen) Color.WHITE else Color.argb(70, 255, 255, 255)); disc(0.86f, Color.rgb(20, 20, 40))
            val palette = Outfit.PALETTES[colour]
            if (palette == null) {
                paint.style = Paint.Style.STROKE; paint.strokeWidth = 0.14f * r; paint.color = Color.rgb(200, 200, 220)
                c.drawLine(x - 0.4f * r, y + 0.4f * r, x + 0.4f * r, y - 0.4f * r, paint)
            } else {
                val colours = palette.six.map { Color.rgb(shown(it[0]), shown(it[1]), shown(it[2])) }
                box.set(x - 0.76f * r, y - 0.76f * r, x + 0.76f * r, y + 0.76f * r)
                if (palette.bands) for ((i, one) in colours.withIndex()) { paint.color = one; c.drawArc(box, 60f * i - 90, 60f, true, paint) }
                else {
                    paint.color = Color.WHITE
                    paint.shader = SweepGradient(x, y, (colours + colours[0]).toIntArray(), null)
                    c.drawOval(box, paint)
                    paint.shader = null
                }
            }
        }

        private fun shown(v: Float) = (255 * v.pow(1 / 2.2f)).toInt()
    }

    private companion object {
        const val USUAL = ""
        val PARTS = listOf("marks", "wheels", "blaster")
        val NAMES = mapOf("ballcap" to "Cap", "top_hat" to "Top hat", "headband" to "Headband", "helmet" to "Helmet", "crown" to "Crown", "classic" to "Plain", "stripes" to "Stripes", "camo" to "Camo", "circuit" to "Circuit",
            USUAL to "Usual", "solid" to "Whole", "lightning" to "Lightning", "marks" to "Stripes", "wheels" to "Wheels", "blaster" to "Blaster")
    }
}

/** Draws a robot that turns slowly, as render/robot_view.py does. */
private class TurningRobot(private val context: Context) : GLSurfaceView.Renderer {
    @Volatile var name = ""
    @Volatile var outfit = Outfit()
    @Volatile var team = 0
    @Volatile var near = false  // show the blaster from close by
    private var nearness = 0.0
    private var heading = 25.0
    private var last = 0L

    private val look = Look(context.assets.open("configs/defaults.json").bufferedReader().use { it.readText() })
    private lateinit var program: Program
    private lateinit var robot: ModelShapes
    private lateinit var hats: ModelShapes
    private lateinit var blasters: ModelShapes
    private var pictures: PictureLoader? = null
    private val textures = HashMap<String, Int>()
    private var noShadow = 0
    private var palettes = 0
    private var aspect = 1.0
    private var middle = 0.0

    fun stop() { pictures?.stop() }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        program = Program(MODEL_VERTEX, MODEL_FRAGMENT)
        fun model(name: String) = ModelShapes(Model(context.assets.open("models/$name.glb").use { it.readBytes() }))
        robot = model("robot_textured"); hats = model("hats"); blasters = model("blasters")
        middle = robot.model.heights().let { (it.first + it.second) / 2 }
        textures.clear()
        pictures?.stop()
        pictures = PictureLoader(context.assets, emptyList(), listOf("robot", "hats", "blasters"))
        palettes = paletteTexture()
        // A shadow map that says that the light gets everywhere.
        noShadow = newTexture(GL_TEXTURE_2D)
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT16, 1, 1)
        for ((key, value) in listOf(GL_TEXTURE_MIN_FILTER to GL_NEAREST, GL_TEXTURE_MAG_FILTER to GL_NEAREST, GL_TEXTURE_COMPARE_MODE to GL_COMPARE_REF_TO_TEXTURE, GL_TEXTURE_COMPARE_FUNC to GL_LEQUAL)) glTexParameteri(GL_TEXTURE_2D, key, value)
        val frame = IntArray(1)
        glGenFramebuffers(1, frame, 0)
        glBindFramebuffer(GL_FRAMEBUFFER, frame[0])
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, noShadow, 0)
        glDrawBuffers(1, intArrayOf(GL_NONE), 0)
        glClearDepthf(1f)
        glClear(GL_DEPTH_BUFFER_BIT)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glDeleteFramebuffers(1, frame, 0)
    }

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) { glViewport(0, 0, w, h); aspect = w.toDouble() / max(1, h) }

    override fun onDrawFrame(gl: GL10?) {
        glClearColor(0.09f, 0.09f, 0.16f, 1f)
        glClear(GL_COLOR_BUFFER_BIT or GL_DEPTH_BUFFER_BIT)
        pictures?.ready?.poll()?.let { textures[it.name] = upload(it) }
        if (textures.size != pictures?.count) return
        glEnable(GL_DEPTH_TEST)
        val time = SystemClock.uptimeMillis(); val dt = ((time - last) / 1000.0).coerceIn(0.0, 0.1); last = time
        val ease = min(1.0, 5 * dt)
        // Near the blaster it swings to and fro, and otherwise it turns.
        if (near) heading += ((272 + 28 * sin(time / 1000.0) - heading + 180).mod(360.0) - 180) * ease else heading += 360 * dt / TURN
        nearness += ((if (near) 1.0 else 0.0) - nearness) * ease
        val eye = Vec(0.42 * nearness, -5.6 + 2.4 * nearness, 0.45)
        val high = Math.toDegrees(2 * atan(0.24 * max(1.0, 0.77 / aspect)))  // wide enough for the arm, too
        program.use()
        program.matrix("uCamera", Mat4.times(Mat4.perspective(high, aspect, 0.5, 30.0), Mat4.view(eye, 0.0, -4.1 - 1.3 * nearness)))
        program.matrix("uShadowCamera", FloatArray(16).also { it[15] = 1f })  // the same place for everything
        program.set("uGap", 0f)
        program.set("uEye", eye.x.toFloat(), eye.y.toFloat(), eye.z.toFloat())
        program.vectors("uLightFrom", floatArrayOf(-0.47f, -0.67f, 0.57f, 0.75f, 0.63f, 0.17f))
        program.vectors("uLightColor", floatArrayOf(3.4f, 3.2f, 3.0f, 1.2f, 1.3f, 2.2f))
        program.set("uAmbient", 0.55f, 0.55f, 0.75f)
        program.set("uFog", 0f, 0f, 0f); program.set("uFogDensity", 0f)
        program.set("uBase", 0); program.set("uDetail", 1); program.set("uGlow", 2); program.set("uShadow", 3); program.set("uPalettes", 4)
        program.set("uAlpha", 1f); program.set("uShine", 1f); program.set("uFlash", 0f)
        glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, noShadow)
        glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, palettes)

        val colour = look.team[team]; val now = outfit
        val places = robot.model.pose(Mat4.times(Mat4.turn(heading, 0.0, 0.0), Mat4.move(0.0, 0.0, -middle)))
        skin("robot").wearRobot(program, colour, now)
        robot.draw(program, places)
        fun put(shapes: ModelShapes, skin: String, shape: Int, on: String, blaster: Boolean = false) {
            if (shape < 0) return
            if (blaster) skin(skin).wearBlaster(program, colour, now) else skin(skin).wear(program, colour)
            shapes.draw(program, shape, Mat4.times(places[robot.model.find(on)], shapes.model.nodes[shape].local))
        }
        put(hats, "hats", hats.model.find(Hats.choose(name, now.hat, now.skin)), "Hat")
        put(blasters, "blasters", blasters.model.find(Blaster.PULSE.key), "Blaster", blaster = true)
    }

    private fun skin(name: String) = Skin(textures["$name.base"]!!, textures["$name.detail"]!!, textures["$name.glow"]!!)

    private companion object { const val TURN = 9.0 }  // seconds for a whole turn
}
