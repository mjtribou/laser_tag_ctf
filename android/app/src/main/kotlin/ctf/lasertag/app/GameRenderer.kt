package ctf.lasertag.app

import android.content.res.AssetManager
import android.opengl.GLES30.*
import android.opengl.GLSurfaceView
import ctf.lasertag.core.*
import java.util.concurrent.ConcurrentHashMap
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.tan

/** Runs the game and draws it, once for every frame of the screen. */
class GameRenderer(
    private val assets: AssetManager,
    private val settings: Settings,
    private val controls: Controls,
    private val show: (HudState, List<PlayerState>, Int) -> Unit,
    private val felt: (Feel) -> Unit,
) : GLSurfaceView.Renderer {
    enum class Feel { TAGGED_SOMEONE, OUT }

    private val look = Look(text("configs/defaults.json"))
    private val theme = Theme.load(text("configs/themes.json"), look.theme)
    private val scenes = ConcurrentHashMap<Arena, Scene>()
    @Volatile var client: GameClient? = null

    private fun text(name: String) = assets.open(name).use { it.readBytes().toString(Charsets.UTF_8) }

    /** Reads an arena and works out its shapes. Takes a moment, so not for the graphics thread. */
    fun loadArena(name: String): Arena? {
        val file = "$name.json"
        if (file !in (assets.list("configs/maps") ?: emptyArray())) return null
        val arena = Arena.parse(text("configs/maps/$file"), name)
        scenes.clear()
        scenes[arena] = Scene(arena, look, theme)
        return arena
    }

    // ---------- Made anew whenever the graphics chip forgets everything ----------
    private lateinit var blockProgram: Program
    private lateinit var modelProgram: Program
    private lateinit var glowProgram: Program
    private lateinit var signProgram: Program
    private lateinit var shadowProgram: Program
    private lateinit var stencils: Stencils
    private lateinit var robot: ModelShapes
    private lateinit var hats: ModelShapes
    private lateinit var flag: ModelShapes
    private lateinit var arm: Arm
    private lateinit var flagSkin: Skin
    private lateinit var lights: GlowShapes
    private var emptyArray = 0
    private var robotMiddle = 0.0
    private var pictures: PictureLoader? = null
    private val textures = HashMap<String, Int>()
    private var sceneShapes: SceneShapes? = null
    private val signs = HashMap<String, Sign>()

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        blockProgram = Program(BLOCK_VERTEX, BLOCK_FRAGMENT)
        modelProgram = Program(MODEL_VERTEX, MODEL_FRAGMENT)
        glowProgram = Program(GLOW_VERTEX, GLOW_FRAGMENT)
        signProgram = Program(SIGN_VERTEX, SIGN_FRAGMENT)
        shadowProgram = Program(SHADOW_VERTEX, SHADOW_FRAGMENT)
        stencils = Stencils(theme)
        fun model(name: String) = ModelShapes(Model(assets.open("models/$name.glb").use { it.readBytes() }))
        robot = model("robot_textured"); hats = model("hats"); flag = model("flag")
        robotMiddle = robot.model.heights().let { (it.first + it.second) / 2 }
        arm = Arm(robot.model)
        flagSkin = Skin(plainTexture(255, 255, 255, 255), plainTexture(128, 128, 150, 0), plainTexture(150, 0, 0, 0))
        lights = GlowShapes()
        emptyArray = newVertexArray()
        textures.clear(); signs.clear()
        sceneShapes = null
        pictures?.stop()
        pictures = PictureLoader(assets)
        last = 0.0
    }

    private var width = 1
    private var height = 1

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) { width = max(1, w); height = max(1, h) }

    fun stop() { pictures?.stop() }

    // ---------- Every frame ----------
    private var last = 0.0
    private var session: Session? = null
    private var game: Game? = null
    private val tracers = Tracers()
    private val flashes = ArrayList<Pair<Effect, Double>>()  // launches and warps, and when they were
    private val blasts = ArrayList<Pair<Vec, Double>>()  // grenades that went off, and when
    private class Bearing(var heading: Double, var seen: Double)
    private val bearings = HashMap<Int, Bearing>()  // which way each robot's wheels point
    private var robots = HashMap<Int, List<FloatArray>>()
    private var hits = 0
    private var hitAt = -1.0
    private var wasAlive = false
    private var frames = 0
    private var framesSince = 0.0
    private var rate = 0
    @Volatile var padTurnYaw = 0.0  // degrees a second, from a gamepad
    @Volatile var padTurnPitch = 0.0

    override fun onDrawFrame(gl: GL10?) {
        val now = seconds()
        val dt = if (last == 0.0) 0.0 else (now - last).coerceIn(0.0, 0.25)
        last = now
        countFrames(now)
        pictures?.ready?.poll()?.let { textures[it.name] = upload(it) }

        val joined = client?.session
        if (joined !== session) {
            session = joined
            game = joined?.let { Game(it, controls) }
            tracers.clear(); flashes.clear(); blasts.clear(); bearings.clear(); robots.clear()
            hits = 0; wasAlive = false
            arm.hide()
        }
        val g = game
        if (g != null && joined?.closed == false) {
            controls.turn(padTurnYaw * dt, padTurnPitch * dt)
            g.update(now, dt)
        }
        val ready = g?.view != null && textures.size == PictureLoader.COUNT
        if (!ready) {
            glClearColor(0.04f, 0.04f, 0.11f, 1f)
            glClear(GL_COLOR_BUFFER_BIT)
        } else {
            draw(g!!, now, dt)
            if (BuildConfig.DEBUG) glGetError().let { if (it != 0) android.util.Log.w("lasertag", "OpenGL error $it") }
        }
        if (g != null && ready) {
            show(g.hud(now), g.timeline.latest?.players ?: emptyList(), rate)
            if (g.hits > hits) { hits = g.hits; hitAt = now; felt(Feel.TAGGED_SOMEONE) }
            if (wasAlive && !g.alive) { controls.crouch = false; felt(Feel.OUT) }
            wasAlive = g.alive
        }
    }

    private fun countFrames(now: Double) {
        frames++
        if (now - framesSince < 1.0) return
        rate = (frames / (now - framesSince)).toInt()
        frames = 0
        framesSince = now
    }

    private fun color(team: Int) = look.team.getOrElse(team) { look.neutral }

    private fun draw(g: Game, now: Double, dt: Double) {
        val scene = sceneShapes?.takeIf { it.scene.arena === g.arena } ?: run {
            sceneShapes?.delete()
            val most = IntArray(1).also { glGetIntegerv(GL_MAX_TEXTURE_SIZE, it, 0) }[0]
            SceneShapes(scenes[g.arena] ?: Scene(g.arena, look, theme), theme, shadowProgram, minOf(most, if (settings.quality == 0) 2048 else 4096))
                .also { sceneShapes = it }
        }
        val watched = g.players.firstOrNull { it.state.pid == g.watching.pid }
        val eye = if (watched != null) Watching.cameraBehind(watched.at, g.yaw, g.pitch, g.arena.blocks) else g.eye() ?: return
        val aspect = width.toDouble() / height
        val fov = settings.verticalFov
        val camera = Mat4.times(Mat4.perspective(fov, aspect, 0.03, 400.0), Mat4.view(eye, g.yaw, g.pitch))
        val yaw = Math.toRadians(g.yaw); val pitch = Math.toRadians(g.pitch)
        val right = Vec(kotlin.math.cos(yaw), kotlin.math.sin(yaw), 0.0)
        val ahead = Vec.forward(yaw, pitch)
        val up = Vec(right.y * ahead.z, -right.x * ahead.z, right.x * ahead.y - right.y * ahead.x)

        poseRobots(g, now, dt)
        if (g.alive) arm.update(dt, eye, g.yaw, g.pitch, g.predictor.velocity()) else arm.hide()
        startEffects(g, now, eye)
        tracers.update(dt, eye, right, up)

        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, width, height)
        glDepthMask(true)
        glClear(GL_COLOR_BUFFER_BIT or GL_DEPTH_BUFFER_BIT)
        drawSky(eye, g)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glDisable(GL_BLEND)
        drawBlocks(scene, camera, eye)
        drawModels(scene, g, camera, eye)
        drawLights(scene, g, camera, eye, now)
        drawSigns(scene, g, camera, eye, right, up)
        drawCrosshair(g, now, aspect, fov)
    }

    // ---------- Working out where things are ----------
    private fun poseRobots(g: Game, now: Double, dt: Double) {
        val model = robot.model
        val base = model.find("Base"); val head = model.find("Head"); val shoulder = model.find("Shoulder.R")
        val posed = HashMap<Int, List<FloatArray>>()
        for (p in g.players) {
            if (p.state.pid == g.pid) continue
            val b = bearings.getOrPut(p.state.pid) { Bearing(p.yaw, now) }
            b.seen = now
            if (p.going.x * p.going.x + p.going.y * p.going.y > 1e-6) {
                val way = Math.toDegrees(atan2(p.going.y, p.going.x))
                b.heading = lerpDegrees(b.heading, way, 1.0 - exp(-14.0 * dt))
            }
            val tilt = Mat4.turn(0.0, 0.0, p.pitch)
            val root = Mat4.times(Mat4.move(p.at), Mat4.times(Mat4.turn(p.yaw, 0.0, 0.0), Mat4.move(0.0, 0.0, -robotMiddle)))
            posed[p.state.pid] = model.pose(root, mapOf(base to Mat4.turn(b.heading - p.yaw, 0.0, 0.0), head to tilt, shoulder to tilt))
        }
        bearings.values.removeAll { now - it.seen > 1.0 }
        robots = posed
    }

    private fun startEffects(g: Game, now: Double, eye: Vec) {
        val blaster = robot.model.find("Blaster")
        for (s in g.shots) {
            val color = color(s.team)
            if (s.owner == g.pid) {
                arm.fire()
                tracers.fire(arm.muzzle, s.to, s.hit, color, 0.0)
                tracers.flash(color, 0.13) { if (g.alive) arm.muzzle else null }
                continue
            }
            val owner = s.owner
            val muzzle = robots[owner]?.get(blaster)?.let { Mat4.place(it) }
            tracers.fire(muzzle ?: s.from ?: eye, s.to, s.hit, color, s.age)
            if (owner != null && muzzle != null) tracers.flash(color, 0.42) { robots[owner]?.get(blaster)?.let { Mat4.place(it) } }
        }
        blasts.removeAll { now - it.second > FLASH_SECONDS }
        for (at in g.explosions) blasts.add(at to now)
        for (e in g.effects) flashes.add(e to now)
        flashes.removeAll { now - it.second > FLASH_SECONDS }
    }

    // ---------- Drawing ----------
    private fun bind(unit: Int, target: Int, texture: Int) {
        glActiveTexture(GL_TEXTURE0 + unit)
        glBindTexture(target, texture)
    }

    private fun light(program: Program, scene: SceneShapes, camera: FloatArray, eye: Vec) {
        program.use()
        program.matrix("uCamera", camera)
        program.matrix("uShadowCamera", scene.shadowCamera)
        program.set("uGap", scene.shadowGap)
        program.set("uEye", eye.x.toFloat(), eye.y.toFloat(), eye.z.toFloat())
        val two = theme.lights.take(2)
        program.vectors("uLightFrom", FloatArray(6) { i -> two.getOrNull(i / 3)?.from?.let { f -> (listOf(f.x, f.y, f.z)[i % 3] / f.length()).toFloat() } ?: 0f })
        program.vectors("uLightColor", FloatArray(6) { i -> two.getOrNull(i / 3)?.color?.get(i % 3) ?: 0f })
        program.vectors("uAmbient", theme.ambient)
        program.vectors("uFog", theme.fog)
        program.set("uFogDensity", theme.fogDensity)
        bind(3, GL_TEXTURE_2D, scene.shadow)
        program.set("uShadow", 3)
    }

    private fun glow(camera: FloatArray, tint: FloatArray = WHITE, alpha: Float = 1f) {
        glowProgram.matrix("uCamera", camera)
        glowProgram.set("uTint", tint[0], tint[1], tint[2], alpha)
    }

    private fun drawSky(eye: Vec, g: Game) {
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_CULL_FACE)
        glDisable(GL_BLEND)
        glDepthMask(false)
        val turned = Mat4.times(Mat4.perspective(settings.verticalFov, width.toDouble() / height, 1.0, 400.0), Mat4.view(Vec.ZERO, g.yaw, g.pitch))
        glowProgram.use()
        glowProgram.set("uPoint", max(2f, height / 400f))
        glow(turned)
        stencils.sky.draw()
        stencils.stars.draw(GL_POINTS)
        glDepthMask(true)
    }

    private fun drawBlocks(scene: SceneShapes, camera: FloatArray, eye: Vec) {
        light(blockProgram, scene, camera, eye)
        blockProgram.set("uCube", scene.scene.arena.blocks.cube.toFloat())
        for ((unit, name) in listOf("base", "normal", "glow").withIndex()) {
            bind(unit, GL_TEXTURE_2D_ARRAY, textures["blocks.$name"]!!)
            blockProgram.set(listOf("uBase", "uNormal", "uGlow")[unit], unit)
        }
        glEnable(GL_CULL_FACE)
        val frustum = Mat4.Frustum(camera)
        // Nearest first, so that little is painted over.
        scene.draw(scene.scene.blocks.chunks.filter { frustum.sees(it.low, it.high) }.sortedBy { c ->
            val x = eye.x.coerceIn(c.low.x, c.high.x) - eye.x; val y = eye.y.coerceIn(c.low.y, c.high.y) - eye.y
            x * x + y * y
        })
        glDisable(GL_CULL_FACE)

        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(-1f, -4f)
        glowProgram.use()
        glow(camera)
        scene.trim.draw()
        glDisable(GL_POLYGON_OFFSET_FILL)
    }

    private fun wear(skin: Skin, team: FloatArray) {
        for ((unit, texture) in listOf(skin.base, skin.detail, skin.glow).withIndex()) bind(unit, GL_TEXTURE_2D, texture)
        modelProgram.vectors("uTeam", team)
    }

    private fun skin(name: String) = Skin(textures["$name.base"]!!, textures["$name.detail"]!!, textures["$name.glow"]!!)

    private fun drawModels(scene: SceneShapes, g: Game, camera: FloatArray, eye: Vec) {
        light(modelProgram, scene, camera, eye)
        modelProgram.set("uBase", 0); modelProgram.set("uDetail", 1); modelProgram.set("uGlow", 2)
        modelProgram.set("uAlpha", 1f)
        modelProgram.set("uFlash", 0f)
        val frustum = Mat4.Frustum(camera)
        val body = Vec(1.2, 1.2, 1.6)
        val seen = g.players.filter { it.state.pid in robots && frustum.sees(it.at - body, it.at + body) }
        val robotSkin = skin("robot"); val hatSkin = skin("hats")
        for (p in seen) {
            wear(robotSkin, color(p.state.team))
            robot.draw(modelProgram, robots[p.state.pid]!!, wires = !p.state.alive)
        }
        val hatPlace = robot.model.find("Hat")
        for (p in seen) {
            val hat = hats.model.find(Hats.choose(p.state.name, p.state.hat, p.state.hatSkin))
            if (hat < 0) continue
            wear(hatSkin, color(p.state.team))
            hats.draw(modelProgram, hat, Mat4.times(robots[p.state.pid]!![hatPlace], hats.model.nodes[hat].local), wires = !p.state.alive)
        }
        if (g.alive) {
            wear(robotSkin, color(g.team))
            modelProgram.set("uFlash", 1.5f * arm.glare)
            glDepthRangef(0f, 0.05f)  // so that walls never cut into it
            for (n in arm.nodes) robot.draw(modelProgram, n, arm.places[n])
            glDepthRangef(0f, 1f)
            modelProgram.set("uFlash", 0f)
        }
        drawFlags(g)
    }

    private fun drawFlags(g: Game) {
        val view = g.view!!
        val carried = view.after.flags.any { it.carriedBy != null }
        wear(flagSkin, look.neutral)
        // The faint ones last, as they are see-through.
        for (f in view.after.flags.sortedBy { it.backIn > 0 || carried && it.carriedBy == null }) {
            val before = view.before.flags.firstOrNull { it.key == f.key } ?: f
            val at = when {
                f.carriedBy == g.pid && g.predictor.active -> g.predictor.position() + Vec(0.0, 0.0, FLAG_CARRY_HEIGHT)
                (before.at - f.at).length() > TELEPORT_DISTANCE -> f.at
                else -> before.at.mix(f.at, view.share)
            }
            // After a capture it is away for a while, and while another is carried it is locked.
            val faint = f.backIn > 0.0 || (carried && f.carriedBy == null)
            if (faint) {
                glEnable(GL_BLEND)
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                glDepthMask(false)
            }
            modelProgram.set("uAlpha", if (faint) 0.18f else 1f)
            flag.draw(modelProgram, flag.model.pose(Mat4.times(Mat4.move(at), Mat4.scale(1.2f))))
            glDisable(GL_BLEND)
            glDepthMask(true)
        }
    }

    private fun drawLights(scene: SceneShapes, g: Game, camera: FloatArray, eye: Vec, now: Double) {
        glowProgram.use()
        val view = g.view!!
        for (after in view.after.grenades) {
            val before = view.before.grenades.firstOrNull { it.id == after.id } ?: after
            val at = before.at.mix(after.at, view.share)
            val beat = if ((now * 8).toInt() % 2 == 0) 1f else 0.45f
            glow(Mat4.times(camera, Mat4.times(Mat4.move(at), Mat4.scale(0.36f))), vivid(color(after.team)).map { it * beat }.toFloatArray())
            stencils.box.draw()
        }
        glEnable(GL_BLEND)
        glDepthMask(false)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        for (p in g.players) if (p.state.alive && p.state.pid != g.pid) drawSpot(g, camera, p.at)
        glow(camera)
        scene.beacons.draw()

        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        scene.rings.draw()
        for (pad in g.arena.pads) for (i in 0 until 3) {
            val phase = (now / 1.1 + i / 3.0).mod(1.0)
            val place = Mat4.times(Mat4.move(pad.pos + Vec(0.0, 0.0, 0.03 + 0.2 * pad.speed * phase)), Mat4.scale(0.72f * PAD_RADIUS.toFloat()))
            glow(Mat4.times(camera, place), Scene.PAD, (0.8 * (1 - phase)).toFloat())
            stencils.ring.draw()
        }
        for ((i, portal) in g.arena.portals.withIndex()) for (end in listOf(portal.a, portal.b)) {
            glow(Mat4.times(camera, Mat4.times(Mat4.move(end), Mat4.turn(-140.0 * now % 360.0, 0.0, 0.0))), Scene.portalColor(i))
            stencils.swirl.draw()
        }
        for ((e, began) in flashes) {
            val age = (now - began) / FLASH_SECONDS
            val portal = g.arena.portals.indexOfFirst { (it.a - e.at).length() < 0.2 || (it.b - e.at).length() < 0.2 }
            glow(
                Mat4.times(camera, Mat4.times(Mat4.move(e.at + Vec(0.0, 0.0, 0.05)), Mat4.scale((1 + 2 * age).toFloat()))),
                if (portal >= 0) Scene.portalColor(portal) else Scene.PAD, (1 - age).toFloat(),
            )
            stencils.ring.draw()
        }
        // As render/blast.py: a flash in the middle, and a shell that grows as far as it tags.
        for ((at, began) in blasts) {
            val age = ((now - began) / FLASH_SECONDS).coerceIn(0.0, 1.0)
            val left = (1 - age) * (1 - age); val reach = g.rules.grenadeRadius
            glow(Mat4.times(camera, Mat4.times(Mat4.move(at), Mat4.scale(max(0.1, reach * (1 - (1 - age).pow(4))).toFloat()))), SHELL, (0.3 * left).toFloat())
            stencils.ball.draw()
            glow(Mat4.times(camera, Mat4.times(Mat4.move(at), Mat4.scale((0.22 * reach * (0.4 + 0.6 * left)).toFloat()))), FLASH, (0.9 * left).toFloat())
            stencils.ball.draw()
        }
        lights.fill(tracers.mesh)
        glow(camera)
        lights.draw()
        glDepthMask(true)
        glDisable(GL_BLEND)
    }

    /** Draws a soft dark spot on the floor under a player, which shows how high they are. */
    private fun drawSpot(g: Game, camera: FloatArray, at: Vec) {
        val feet = at.z - 0.5 * g.rules.height
        val drop = Shooting.distanceToWall(g.arena.blocks, Vec(at.x, at.y, feet + 0.3), Vec(0.0, 0.0, -1.0), 6.0) ?: return
        val size = (0.75 + 0.1 * drop).toFloat()
        glow(Mat4.times(camera, Mat4.times(Mat4.move(at.x, at.y, feet + 0.3 - drop + 0.03), Mat4.scale(size))), WHITE, (1.2 - 0.15 * drop).coerceIn(0.2, 1.0).toFloat())
        stencils.spot.draw()
    }

    private fun drawSigns(scene: SceneShapes, g: Game, camera: FloatArray, eye: Vec, right: Vec, up: Vec) {
        signProgram.use()
        signProgram.matrix("uCamera", camera)
        signProgram.set("uPicture", 0)
        glBindVertexArray(emptyArray)
        glEnable(GL_BLEND)
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(false)
        fun hang(sign: Sign, at: Vec, height: Double, alpha: Float) {
            bind(0, GL_TEXTURE_2D, sign.id)
            val r = right * (height * sign.shape); val u = up * height
            signProgram.set("uCentre", at.x.toFloat(), at.y.toFloat(), at.z.toFloat())
            signProgram.set("uRight", r.x.toFloat(), r.y.toFloat(), r.z.toFloat())
            signProgram.set("uUp", u.x.toFloat(), u.y.toFloat(), u.z.toFloat())
            signProgram.set("uTint", alpha, alpha, alpha, alpha)
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        }
        for ((at, letter) in scene.letters) hang(letter, at + Vec(0.0, 0.0, 6.5), 3.0, 1f)
        // Your own team's names show through walls.
        glDisable(GL_DEPTH_TEST)
        val names = HashSet<String>()
        for (p in g.players) {
            if (p.state.team != g.team || p.state.pid == g.pid || !p.state.alive || p.state.pid == g.watching.pid) continue
            names.add(p.state.name)
            val far = (p.at - eye).length()
            val alpha = ((90.0 - far) / 40.0).coerceIn(0.0, 0.9).toFloat()
            if (alpha <= 0f) continue
            val sign = signs.getOrPut(p.state.name) { Sign(p.state.name, 0, 44f, true) }
            hang(sign, p.at + Vec(0.0, 0.0, 1.35), max(0.45, 0.034 * far), alpha)
        }
        signs.entries.removeAll { (name, sign) -> (name !in names && signs.size > 16).also { if (it) sign.delete() } }
        glBindVertexArray(0)
        glDepthMask(true)
        glDisable(GL_BLEND)
    }

    private val crosshair = GlowMesh()

    private fun drawCrosshair(g: Game, now: Double, aspect: Double, fov: Double) {
        if (!g.alive) return
        val y = tan(Math.toRadians(g.climb)) / tan(Math.toRadians(fov / 2))
        crosshair.clear()
        fun bar(x0: Double, y0: Double, x1: Double, y1: Double, color: FloatArray) =
            crosshair.quad(listOf(Vec(x0 / aspect, y0 + y, 0.0), Vec(x1 / aspect, y0 + y, 0.0), Vec(x1 / aspect, y1 + y, 0.0), Vec(x0 / aspect, y1 + y, 0.0)), color)
        for ((grow, color) in listOf(0.0025 to DARK, 0.0 to WHITE)) {
            val w = 0.0025 + grow; val a = 0.012 - grow; val b = 0.034 + grow
            bar(-b, -w, -a, w, color); bar(a, -w, b, w, color)
            bar(-w, -b, w, -a, color); bar(-w, a, w, b, color)
        }
        // A cross for a moment after tagging someone.
        if (now - hitAt < 0.3) for (sx in listOf(-1, 1)) for (sy in listOf(-1, 1)) {
            val n = 0.004; val a = 0.035; val b = 0.075
            crosshair.quad(
                listOf(Vec((sx * a - n) / aspect, sy * a + n * sx * sy + y, 0.0), Vec((sx * a + n) / aspect, sy * a - n * sx * sy + y, 0.0),
                    Vec((sx * b + n) / aspect, sy * b - n * sx * sy + y, 0.0), Vec((sx * b - n) / aspect, sy * b + n * sx * sy + y, 0.0)), HIT,
            )
        }
        val shapes = lights  // its contents have been drawn by now
        shapes.fill(crosshair)
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glowProgram.use()
        glow(Mat4.identity())
        shapes.draw()
        glDisable(GL_BLEND)
    }

    private companion object {
        const val FLASH_SECONDS = 0.45
        val WHITE = floatArrayOf(1f, 1f, 1f)
        val SHELL = floatArrayOf(1f, 0.5f, 0.12f)
        val FLASH = floatArrayOf(1f, 0.85f, 0.55f)
        val DARK = floatArrayOf(0f, 0f, 0f, 0.6f)
        val HIT = floatArrayOf(1f, 0.25f, 0.12f)
    }
}
