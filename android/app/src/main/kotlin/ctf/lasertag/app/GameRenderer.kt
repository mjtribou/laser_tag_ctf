package ctf.lasertag.app

import android.content.res.AssetManager
import android.graphics.Color
import android.opengl.GLES30.*
import android.opengl.GLSurfaceView
import ctf.lasertag.core.Blaster
import ctf.lasertag.core.*
import java.util.concurrent.ConcurrentHashMap
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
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
    /** Set to watch the match instead of playing in it. */
    private val watch: WatchControls?,
    private val speaker: Speaker,
    private val show: (HudState, List<PlayerState>, Int) -> Unit,
    private val felt: (Feel) -> Unit,
    private val note: (String) -> Unit,
) : GLSurfaceView.Renderer {
    enum class Feel { TAGGED_SOMEONE, HURT, OUT }

    private val look = Look(text("configs/defaults.json"))
    val usualRules get() = look.gameplay
    private val scenes = ConcurrentHashMap<Arena, Scene>()
    @Volatile var client: GameClient? = null

    private fun text(name: String) = assets.open(name).use { it.readBytes().toString(Charsets.UTF_8) }

    @Volatile private var canDraw = false  // whether all pictures are there

    /** Reads an arena and works out its shapes. Takes a moment, so not for the graphics thread. */
    fun loadArena(playing: Playing): Arena? {
        val name = playing.arena; val file = "$name.json"
        if (file !in (assets.list("configs/maps") ?: emptyArray())) return null
        val arena = Arena.parse(text("configs/maps/$file"), name)
        scenes.clear()
        scenes[arena] = Scene(arena, look, light(playing.light))
        // The match may begin with a show as soon as you are there, so come when there is something to see.
        val until = seconds() + PATIENCE
        while (!canDraw && seconds() < until) Thread.sleep(20)
        return arena
    }

    private fun light(name: String?) = Theme.load(text("configs/themes.json"), name ?: look.theme)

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
    private lateinit var grenade: ModelShapes
    private lateinit var blasters: ModelShapes
    private val muzzles = HashMap<Blaster, Vec>()  // where shots come out, from the end of the arm
    private lateinit var arm: Arm
    private val flagSkin get() = skin("flag")
    private lateinit var cloth: List<Int>  // the strips of a flag
    private val banners = HashMap<Int, Banner>()
    private lateinit var lights: GlowShapes
    private lateinit var marks: Marks
    private val outfit = settings.outfit  // of your own arm
    private var emptyArray = 0
    private var palettes = 0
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
        stencils = Stencils()
        fun model(name: String) = ModelShapes(Model(assets.open("models/$name.glb").use { it.readBytes() }))
        robot = model("robot_textured"); hats = model("hats"); flag = model("flag"); grenade = model("grenade"); blasters = model("blasters")
        for (b in Blaster.entries) muzzles[b] = blasters.model.find("${b.key}-muzzle").let { if (it < 0) Vec.ZERO else blasters.model.nodes[it].move }
        robotMiddle = robot.model.heights().let { (it.first + it.second) / 2 }
        arm = Arm(robot.model)
        cloth = List(Banner.STRIPS) { flag.model.find("Cloth$it") }
        lights = GlowShapes()
        marks = Marks()
        emptyArray = newVertexArray()
        palettes = paletteTexture()
        textures.clear(); signs.clear()
        sceneShapes = null
        pictures?.stop()
        pictures = PictureLoader(assets, look.sheets)
        canDraw = false
        last = 0.0
    }

    private var width = 1
    private var height = 1

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) { width = max(1, w); height = max(1, h) }

    /** What the arrows of the commander's hints go around, as [Pointer] takes it. */
    @Volatile var hintEdge = doubleArrayOf(-0.7, 0.3, 0.7, 0.3, 0.7, -0.5, -0.7, -0.5)

    /** How high the screen is in dp, for things that should stay readable. */
    @Volatile var screenHeight = 400.0

    @Volatile private var paused = false
    /** Call before the picture stops for a while. */
    fun pause() { paused = true }

    fun stop() { pictures?.stop() }

    // ---------- Every frame ----------
    private var last = 0.0
    private var session: Session? = null
    private var game: Match? = null
    private var song: String? = ""  // none has been chosen yet
    @Volatile private var wantsSkip = false
    /** Asks the server to go on from the show before or after a match. */
    fun skipShow() { wantsSkip = true }
    private val tracers = Tracers()
    private val grenades = Grenades()
    private val flashes = ArrayList<Pair<Effect, Double>>()  // launches and warps, and when they were
    private val blasts = ArrayList<Pair<Vec, Double>>()  // grenades that went off, and when
    private class Bearing(var heading: Double, var seen: Double)
    private val bearings = HashMap<Int, Bearing>()  // which way each robot's wheels point
    private var robots = HashMap<Int, List<FloatArray>>()
    private val fading = Fading()
    private val left = HashMap<Int, Float>()  // how much there still is to see of each robot
    private var armOf: Int? = null
    private var hits = 0
    private var hitAt = -1.0
    private var hurt = 0
    private var wasAlive = false
    private var frames = 0
    private var framesSince = 0.0
    private var rate = 0
    @Volatile var padTurnYaw = 0.0  // degrees a second, from a gamepad
    @Volatile var padTurnPitch = 0.0

    // A slow phone may do this all the time, which must not push everything else out of the notes.
    private var stops = 0
    private var longestStop = 0.0
    private var stopsNotedAt = 0.0
    private fun noteStops(now: Double) {
        if (stops == 0 || now - stopsNotedAt < 10.0) return
        note(if (stops == 1) "The picture stood still for ${(1000 * longestStop).toInt()} ms" else "The picture stood still $stops times, for ${(1000 * longestStop).toInt()} ms at most")
        stopsNotedAt = now; stops = 0; longestStop = 0.0
    }

    override fun onDrawFrame(gl: GL10?) {
        val now = seconds()
        if (paused) { paused = false; last = 0.0 }
        val dt = if (last == 0.0) 0.0 else (now - last).coerceIn(0.0, 0.25)
        if (last != 0.0 && now - last > 0.25) { stops++; longestStop = maxOf(longestStop, now - last) }
        noteStops(now)
        last = now
        countFrames(now)
        pictures?.ready?.poll()?.let { textures[it.name] = upload(it) }
        canDraw = textures.size == pictures?.count

        val joined = client?.session
        if (joined !== session) {
            session = joined
            game = joined?.let { if (watch != null) Spectator(it, controls, watch) else Game(it, controls) }
            tracers.clear(); grenades.clear(); flashes.clear(); blasts.clear(); bearings.clear(); robots.clear(); banners.clear(); fading.keep(emptySet()); spottedAlpha.clear()
            hits = 0; hurt = 0; wasAlive = false
            arm.hide()
            speaker.listening?.stop()
        }
        val g = game
        if (g != null && joined?.closed == false) {
            controls.turn(padTurnYaw * dt, padTurnPitch * dt)
            if (g is Spectator) g.aspect = width.toDouble() / height
            g.hints = settings.hints
            g.update(now, dt)
            if (wantsSkip) { wantsSkip = false; g.filming.skip() }
            speaker.listening?.update(now, g)
        } else speaker.listening?.stop()
        Sounds.musicFor(g?.view?.after).let { if (it != song) { song = it; speaker.playMusic(it) } }
        val ready = g?.view != null && canDraw
        if (!ready) {
            glClearColor(0.04f, 0.04f, 0.11f, 1f)
            glClear(GL_COLOR_BUFFER_BIT)
        } else {
            draw(g!!, now, dt)
            if (BuildConfig.DEBUG) glGetError().let { if (it != 0) android.util.Log.w("lasertag", "OpenGL error $it") }
        }
        if (g != null && ready) {
            show(g.hud(now), g.timeline.latest?.players ?: emptyList(), rate)
            if (g is Game && g.hits > hits) { hits = g.hits; hitAt = now; felt(Feel.TAGGED_SOMEONE) }
            if (g is Game && g.hurt > hurt) { hurt = g.hurt; felt(Feel.HURT) }
            if (wasAlive && !g.alive) { controls.walk = false; felt(Feel.OUT) }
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

    /** What a grenade looks like: a blast has the colour of its team, the others their own. */
    private fun paint(one: Grenades.Flying) = when (one.gadget) { Gadget.BLAST -> color(one.team); Gadget.SMOKE -> SMOKE_PAINT; Gadget.SENSOR -> SENSOR_PAINT }

    private var fov = 60.0  // from the bottom to the top of the picture, in degrees
    private var fog = 1f  // how much of the arena's own fog to show

    private fun draw(g: Match, now: Double, dt: Double) {
        val scene = sceneShapes?.takeIf { it.scene.arena === g.arena } ?: run {
            sceneShapes?.delete()
            val most = IntArray(1).also { glGetIntegerv(GL_MAX_TEXTURE_SIZE, it, 0) }[0]
            SceneShapes(scenes[g.arena] ?: Scene(g.arena, look, light(null)), shadowProgram, minOf(most, if (settings.quality == 0) 2048 else 4096))
                .also { sceneShapes = it }
        }
        val from = g.picture ?: return
        val eye = from.eye
        val film = g.filming.on
        val aspect = width.toDouble() / height
        val above = (g as? Spectator)?.above?.takeIf { g.fromAbove }
        fov = if (film) FILM_FOV else if (above != null) AboveView.FOV else settings.verticalFov
        // From above everything is far away, so there is no need to see what is near, nor for fog.
        val lens = if (above != null) Mat4.perspective(fov, aspect, 1.0, 1500.0) else Mat4.perspective(fov, aspect, 0.03, 400.0)
        fog = if (above != null) 0.1f else 1f
        val camera = Mat4.times(lens, Mat4.view(eye, from.yaw, from.pitch))
        val yaw = Math.toRadians(from.yaw); val pitch = Math.toRadians(from.pitch)
        val right = Vec(kotlin.math.cos(yaw), kotlin.math.sin(yaw), 0.0)
        val ahead = Vec.forward(yaw, pitch)
        val up = Vec(right.y * ahead.z, -right.x * ahead.z, right.x * ahead.y - right.y * ahead.x)

        poseRobots(g, now, dt)
        val other = g.players.firstOrNull { it.state.pid == g.inside && it.state.pid != g.pid }
        if (g.inside != armOf) { armOf = g.inside; arm.hide() }
        if (g is Game && g.alive && !g.fromOutside) {
            arm.ahead = muzzles.getValue(g.blaster)
            arm.update(dt, eye, from.yaw, from.pitch, g.predictor.velocity())
        } else if (other != null) {
            arm.ahead = muzzles.getValue(other.state.blaster)
            arm.update(dt, eye, from.yaw, from.pitch, g.speedOf(other))
        } else arm.hide()
        startEffects(g, now, eye)
        tracers.update(dt, eye, right, up)
        grenades.update(now, dt, g.view!!, g.arena.blocks) { g.rules.of(it).get("grenade_fuse", 3.0) }
        grenades.trails(tracers.mesh, now, eye) { vivid(paint(it)) }

        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, width, height)
        glDepthMask(true)
        glClear(GL_COLOR_BUFFER_BIT or GL_DEPTH_BUFFER_BIT)
        drawSky(from, scene)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glDisable(GL_BLEND)
        drawBlocks(scene, camera, eye)
        drawModels(scene, g, camera, eye, dt)
        val clouds = Smoke.between(g.view!!)
        drawSensors(g, camera, now)
        drawSmoke(clouds, camera, eye)
        drawLights(scene, g, camera, eye, right, up, now)
        if (above == null) drawVeil(Smoke.around(eye, clouds))
        if (above != null) drawMarks(g, camera, above, right, up, now) else drawSigns(scene, g, camera, eye, right, up)
        if (above == null) drawSpotted(g, camera, eye, dt, aspect, settings.enemyMarks && !film && !g.flying)
        if (above == null && g.guide.marked && !film && !g.flying) drawHint(g.guide, camera, from, now, dt, aspect)
        if (film || g.flying) return
        if (g is Game && g.alive) drawCrosshair(g.climb, g.spread, now, aspect, fov)
        else if (other != null) {
            val speed = g.speedOf(other)
            drawCrosshair(0.0, Shooting.spreadDegrees(g.rules.of(other.state.blaster), kotlin.math.hypot(speed.x, speed.y), abs(speed.z) < 1.0, 0.0), now, aspect, fov)
        }
    }

    // ---------- Working out where things are ----------
    private fun poseRobots(g: Match, now: Double, dt: Double) {
        val model = robot.model
        val base = model.find("Base"); val head = model.find("Head"); val shoulder = model.find("Shoulder.R")
        val posed = HashMap<Int, List<FloatArray>>()
        left.clear()
        for (p in g.players) left[p.state.pid] = fading.share(p.state.pid, p.state.alive, now).toFloat()
        fading.keep(left.keys)
        for (p in g.players) {
            if (left[p.state.pid] == 0f) continue
            if (p.state.pid == g.pid && !g.fromOutside || p.state.pid == g.inside) continue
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

    private fun startEffects(g: Match, now: Double, eye: Vec) {
        val blaster = robot.model.find("Blaster")
        for (s in g.shots) {
            val color = color(s.team)
            if (s.owner == g.pid || s.owner == g.inside && s.owner != null) {
                tracers.fire(arm.muzzle, s.to, s.hit, color, s.age, s.blaster)
                if (s.pellet > 0) continue
                arm.fire()
                tracers.flash(color, 0.13) { if (g.inside == s.owner) arm.muzzle else null }
                continue
            }
            val owner = s.owner
            fun muzzle() = robots[owner]?.get(blaster)?.let { Mat4.apply(it, muzzles.getValue(s.blaster)) }
            tracers.fire(muzzle() ?: s.from ?: eye, s.to, s.hit, color, s.age, s.blaster)
            if (s.pellet == 0 && muzzle() != null) tracers.flash(color, 0.42) { muzzle() }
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
        val theme = scene.scene.theme
        val two = theme.lights.take(2)
        program.vectors("uLightFrom", FloatArray(6) { i -> two.getOrNull(i / 3)?.from?.let { f -> (listOf(f.x, f.y, f.z)[i % 3] / f.length()).toFloat() } ?: 0f })
        program.vectors("uLightColor", FloatArray(6) { i -> two.getOrNull(i / 3)?.color?.get(i % 3) ?: 0f })
        program.vectors("uAmbient", theme.ambient)
        program.vectors("uFog", theme.fog)
        program.set("uFogDensity", theme.fogDensity * fog)
        bind(3, GL_TEXTURE_2D, scene.shadow)
        program.set("uShadow", 3)
    }

    private fun glow(camera: FloatArray, tint: FloatArray = WHITE, alpha: Float = 1f) {
        glowProgram.matrix("uCamera", camera)
        glowProgram.set("uTint", tint[0], tint[1], tint[2], alpha)
    }

    private fun drawSky(from: Camera, scene: SceneShapes) {
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_CULL_FACE)
        glDisable(GL_BLEND)
        glDepthMask(false)
        val turned = Mat4.times(Mat4.perspective(fov, width.toDouble() / height, 1.0, 400.0), Mat4.view(Vec.ZERO, from.yaw, from.pitch))
        glowProgram.use()
        glowProgram.set("uPoint", max(2f, height / 400f))
        glow(turned)
        scene.sky.draw()
        scene.stars.draw(GL_POINTS)
        glDepthMask(true)
    }

    private fun drawBlocks(scene: SceneShapes, camera: FloatArray, eye: Vec) {
        light(blockProgram, scene, camera, eye)
        blockProgram.set("uCube", scene.scene.arena.blocks.cube.toFloat())
        for ((unit, name) in listOf("base", "normal", "glow").withIndex()) {
            bind(unit, GL_TEXTURE_2D_ARRAY, textures["${scene.scene.sheet}.$name"]!!)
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

    private fun wear(skin: Skin, team: FloatArray, outfit: Outfit? = null, blaster: Boolean = false) = when {
        outfit == null -> skin.wear(modelProgram, team)
        blaster -> skin.wearBlaster(modelProgram, team, outfit)
        else -> skin.wearRobot(modelProgram, team, outfit)
    }

    private fun skin(name: String) = Skin(textures["$name.base"]!!, textures["$name.detail"]!!, textures["$name.glow"]!!)

    private fun drawModels(scene: SceneShapes, g: Match, camera: FloatArray, eye: Vec, dt: Double) {
        light(modelProgram, scene, camera, eye)
        modelProgram.set("uBase", 0); modelProgram.set("uDetail", 1); modelProgram.set("uGlow", 2); modelProgram.set("uPalettes", 4)
        bind(4, GL_TEXTURE_2D, palettes)
        modelProgram.set("uAlpha", 1f)
        modelProgram.set("uShine", 1f)
        modelProgram.set("uFlash", 0f)
        val frustum = Mat4.Frustum(camera)
        val body = Vec(1.2, 1.2, 1.6)
        val seen = g.players.filter { it.state.pid in robots && frustum.sees(it.at - body, it.at + body) }
        val robotSkin = skin("robot"); val hatSkin = skin("hats")
        /** Draws something of a robot, fainter and fainter once they are out. */
        fun fade(p: ShownPlayer, draw: (Boolean) -> Unit) {
            if (p.state.alive) return draw(false)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            modelProgram.set("uAlpha", left[p.state.pid] ?: 1f)
            draw(true)
            modelProgram.set("uAlpha", 1f)
            glDisable(GL_BLEND)
        }
        for (p in seen) {
            wear(robotSkin, color(p.state.team), p.state.outfit)
            fade(p) { robot.draw(modelProgram, robots[p.state.pid]!!, it) }
        }
        val hatPlace = robot.model.find("Hat")
        for (p in seen) {
            val hat = hats.model.find(Hats.choose(p.state.name, p.state.outfit.hat, p.state.outfit.skin))
            if (hat < 0) continue
            wear(hatSkin, color(p.state.team))
            fade(p) { hats.draw(modelProgram, hat, Mat4.times(robots[p.state.pid]!![hatPlace], hats.model.nodes[hat].local), it) }
        }
        val blasterSkin = skin("blasters"); val tip = robot.model.find("Blaster")
        fun hold(blaster: Blaster, place: FloatArray, wires: Boolean = false) {
            val shape = blasters.model.find(blaster.key)
            if (shape >= 0) blasters.draw(modelProgram, shape, Mat4.times(place, blasters.model.nodes[shape].local), wires)
        }
        for (p in seen) {
            wear(blasterSkin, color(p.state.team), p.state.outfit, blaster = true)
            fade(p) { hold(p.state.blaster, robots[p.state.pid]!![tip], it) }
        }
        val grenadeSkin = skin("grenade")
        for (one in grenades.all) {
            wear(grenadeSkin, paint(one))
            modelProgram.set("uShine", (0.35 + 2.2 * one.shine + 2.0 * one.ending).toFloat())
            grenade.draw(modelProgram, grenade.model.pose(Mat4.times(Mat4.move(one.at), one.turn)))
        }
        modelProgram.set("uShine", 1f)
        val inside = g.players.firstOrNull { it.state.pid == g.inside }?.state
        val holder = if (g.fromOutside) null else if (g is Game && g.alive) Triple(g.team, g.blaster, outfit) else inside?.let { Triple(it.team, it.blaster, it.outfit) }
        if (holder != null) {
            wear(robotSkin, color(holder.first), holder.third)
            modelProgram.set("uFlash", 1.5f * arm.glare)
            glDepthRangef(0f, 0.05f)  // so that walls never cut into it
            for (n in arm.nodes) robot.draw(modelProgram, n, arm.places[n])
            wear(blasterSkin, color(holder.first), holder.third, blaster = true)
            hold(holder.second, arm.tip)
            glDepthRangef(0f, 1f)
            modelProgram.set("uFlash", 0f)
        }
        drawFlags(g, dt)
    }

    private fun drawFlags(g: Match, dt: Double) {
        val view = g.view!!
        val carried = view.after.flags.any { it.carriedBy != null }
        wear(flagSkin, if (g.arena.assault) color(RED) else look.neutral)
        // The faint ones last, as they are see-through.
        for (f in view.after.flags.sortedBy { it.backIn > 0 || carried && it.carriedBy == null }) {
            val before = view.before.flags.firstOrNull { it.key == f.key } ?: f
            val at = when {
                g is Game && f.carriedBy == g.pid && g.predictor.active -> g.predictor.position() + Vec(0.0, 0.0, FLAG_CARRY_HEIGHT)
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
            val banner = banners.getOrPut(f.key) { Banner(25.0 + 130.0 * banners.size) }
            banner.moveTo(at, dt)
            val turns = cloth.zip(banner.bends()).withIndex().associate { (i, it) -> it.first to Mat4.turn(it.second + if (i == 0) banner.heading else 0.0, 0.0, 0.0) }
            flag.draw(modelProgram, flag.model.pose(Mat4.times(Mat4.move(at), Mat4.scale(1.2f)), turns))
            glDisable(GL_BLEND)
            glDepthMask(true)
        }
    }

    private fun drawLights(scene: SceneShapes, g: Match, camera: FloatArray, eye: Vec, right: Vec, up: Vec, now: Double) {
        glowProgram.use()
        glEnable(GL_BLEND)
        glDepthMask(false)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        for (p in g.players) if (p.state.alive && p.state.pid in robots) drawSpot(g, camera, p.at)
        glow(camera)
        if (!g.filming.on && !g.flying) scene.beacons.draw()  // or they would cover half of a team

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
        for (one in grenades.all) drawGrenadeLight(one, camera, eye, right, up)
        lights.fill(tracers.mesh)
        glow(camera)
        lights.draw()
        glDepthMask(true)
        glDisable(GL_BLEND)
    }

    /** As render/gadgets.py: a foot, a dome in the colour of its team, and an eye that blinks, quickly while it has found someone. */
    private fun drawSensors(g: Match, camera: FloatArray, now: Double) {
        val sensors = g.view!!.after.sensors
        if (sensors.isEmpty()) return
        glowProgram.use()
        fun ball(at: Vec, wide: Float, high: Float, tint: FloatArray) {
            glow(Mat4.times(camera, Mat4.times(Mat4.move(at), Mat4.scale(wide, wide, high))), tint)
            stencils.ball.draw()
        }
        for (s in sensors) {
            val floor = s.at - Vec(0.0, 0.0, 0.3)
            val lit = (now * (if (s.sees) 6.0 else 0.8)).mod(1.0) < (if (s.sees) 0.5 else 0.15)
            ball(floor + Vec(0.0, 0.0, 0.05), 0.26f, 0.07f, SENSOR_FOOT)
            ball(floor + Vec(0.0, 0.0, 0.14), 0.17f, 0.12f, color(s.team).let { c -> FloatArray(3) { c[it] * c[it] } })
            ball(s.at, if (lit) 0.09f else 0.07f, if (lit) 0.09f else 0.07f, if (lit) SENSOR_LIT else SENSOR_DARK)
        }
    }

    /** As render/gadgets.py: a ball that swallows all light, and a white rim. */
    private fun drawSmoke(clouds: List<Cloud>, camera: FloatArray, eye: Vec) {
        if (clouds.isEmpty()) return
        glowProgram.use()
        for (cloud in clouds) {
            val size = (Smoke.size(cloud.age, cloud.of) * cloud.radius).coerceAtLeast(0.01)
            glow(Mat4.times(camera, Mat4.times(Mat4.move(cloud.at), Mat4.scale(size.toFloat()))), BLACK)
            stencils.hole.draw()
        }
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE); glDepthMask(false)
        for (cloud in clouds) {
            val size = (Smoke.size(cloud.age, cloud.of) * cloud.radius).coerceAtLeast(0.01)
            val breath = (0.85 + 0.15 * kotlin.math.sin(3.1 * cloud.age)).toFloat()
            val toward = eye - cloud.at; val away = toward.length()
            if (away > 1.02 * size) {
                // Flat towards the eye, which is not quite the same as flat on the screen.
                val ahead = toward * (1.0 / away)
                val side = Vec(-ahead.y, ahead.x, 0.0).let { if (it.length() < 1e-6) Vec(1.0, 0.0, 0.0) else it * (1.0 / it.length()) }
                val up = Vec(ahead.y * side.z - ahead.z * side.y, ahead.z * side.x - ahead.x * side.z, ahead.x * side.y - ahead.y * side.x)
                val wide = size * Smoke.widened(away / size)
                fun ring(shape: GlowShapes, turned: Double) {
                    val c = kotlin.math.cos(turned) * wide; val s = kotlin.math.sin(turned) * wide
                    val place = Mat4.identity()
                    for ((i, v) in arrayOf(side * c + up * s, up * c - side * s).withIndex()) { place[4 * i] = v.x.toFloat(); place[4 * i + 1] = v.y.toFloat(); place[4 * i + 2] = v.z.toFloat() }
                    glow(Mat4.times(camera, Mat4.times(Mat4.move(cloud.at), place)), RIM, breath)
                    shape.draw()
                }
                ring(stencils.rim, 0.0)
                for (spin in Smoke.SPIN) ring(stencils.wisps, Math.toRadians(spin * cloud.age))
            }
            if (size > 1.1 * Smoke.FLOOR) {
                val wide = kotlin.math.sqrt(size * size - Smoke.FLOOR * Smoke.FLOOR).toFloat()
                glow(Mat4.times(camera, Mat4.times(Mat4.move(cloud.at + Vec(0.0, 0.0, 0.04 - Smoke.FLOOR)), Mat4.scale(wide))), RIM, 0.8f * breath)
                stencils.spill.draw()
            }
        }
        glDepthMask(true); glDisable(GL_BLEND)
    }

    /** Hides everything from whoever is in the middle of it. */
    private fun drawVeil(thick: Double) {
        if (thick <= 0.0) return
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glowProgram.use()
        glow(still, BLACK, (0.97 * thick).toFloat())
        stencils.veil.draw()
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)
    }

    /** As render/grenades.py: a halo that beats, and a pool of light on the floor. */
    private fun drawGrenadeLight(one: Grenades.Flying, camera: FloatArray, eye: Vec, right: Vec, up: Vec) {
        val tint = vivid(paint(one)); val toward = eye - one.at; val away = toward.length()
        fun spot(at: Vec, x: Vec, y: Vec, size: Double, tint: FloatArray, alpha: Double) {
            val place = Mat4.identity()
            for ((i, v) in listOf(x, y).withIndex()) { place[4 * i] = (v.x * size).toFloat(); place[4 * i + 1] = (v.y * size).toFloat(); place[4 * i + 2] = (v.z * size).toFloat() }
            place[12] = at.x.toFloat(); place[13] = at.y.toFloat(); place[14] = at.z.toFloat()
            glow(Mat4.times(camera, place), tint, alpha.toFloat())
            stencils.light.draw()
        }
        val near = one.near
        if (near > 0.0) spot(
            one.at + Vec(0.0, 0.0, 0.03 - one.drop!!), Vec(1.0, 0.0, 0.0), Vec(0.0, 1.0, 0.0),
            1.7 * (0.8 + 0.2 * one.shine + 0.6 * (1 - near)), tint, 0.55 * one.shine * near * near,
        )
        // Far away it is drawn wider, to be seen. A halo would end in a hard line where it meets the floor, so there the pool takes over.
        val far = max(1.0, away / 14.0)
        val at = one.at + toward * (minOf(0.3 * (1 - one.clear), 0.5 * away) / max(away, 1e-6))
        spot(at, right, up, 0.62 * far * (0.6 + 0.4 * one.clear) * (0.75 + 0.35 * one.shine + 0.7 * one.ending), tint, 0.75 * (0.35 + 0.65 * one.clear) * one.shine)
        spot(at, right, up, 0.27 * far * (0.8 + 0.3 * one.shine + (0.2 + 0.6 * one.clear) * one.ending), WHITE, (0.12 + 0.4 * one.ending) * one.shine)
    }

    /** Draws a soft dark spot on the floor under a player, which shows how high they are. */
    private fun drawSpot(g: Match, camera: FloatArray, at: Vec) {
        val feet = at.z - 0.5 * g.rules.height
        val drop = Shooting.distanceToWall(g.arena.blocks, Vec(at.x, at.y, feet + 0.3), Vec(0.0, 0.0, -1.0), 6.0) ?: return
        val size = (0.75 + 0.1 * drop).toFloat()
        glow(Mat4.times(camera, Mat4.times(Mat4.move(at.x, at.y, feet + 0.3 - drop + 0.03), Mat4.scale(size))), WHITE, (1.2 - 0.15 * drop).coerceIn(0.2, 1.0).toFloat())
        stencils.spot.draw()
    }

    /** Gets ready to hang pictures that face the eye. */
    private fun beginSigns(camera: FloatArray) {
        signProgram.use()
        signProgram.matrix("uCamera", camera)
        signProgram.set("uPicture", 0)
        glBindVertexArray(emptyArray)
        glEnable(GL_BLEND)
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(false)
    }

    private fun endSigns() {
        glBindVertexArray(0)
        glDepthMask(true)
        glDisable(GL_BLEND)
    }

    /** Hangs a picture with the middle of its lower edge at a place. */
    private fun hang(sign: Sign, at: Vec, height: Double, alpha: Float, right: Vec, up: Vec) {
        bind(0, GL_TEXTURE_2D, sign.id)
        val r = right * (height * sign.shape); val u = up * height
        signProgram.set("uCentre", at.x.toFloat(), at.y.toFloat(), at.z.toFloat())
        signProgram.set("uRight", r.x.toFloat(), r.y.toFloat(), r.z.toFloat())
        signProgram.set("uUp", u.x.toFloat(), u.y.toFloat(), u.z.toFloat())
        signProgram.set("uTint", alpha, alpha, alpha, alpha)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
    }

    /** Marks everything that matters on the view from above, as large as is easy to see. */
    private fun drawMarks(g: Match, camera: FloatArray, above: AboveView, right: Vec, up: Vec, now: Double) {
        val s = g.view!!.after; val before = g.view!!.before; val share = g.view!!.share
        val dp = above.metresPerHeight / screenHeight  // in metres
        val used = HashSet<String>()
        fun sign(key: String, make: () -> Sign) = signs.getOrPut(key, make).also { used.add(key) }
        fun mark(sign: Sign, at: Vec, size: Double, alpha: Float = 1f, turned: Double = 0.0, lift: Double = 0.0) {
            val a = Math.toRadians(turned)
            val r = right * kotlin.math.cos(a) + up * kotlin.math.sin(a); val u = up * kotlin.math.cos(a) - right * kotlin.math.sin(a)
            hang(sign, at + up * lift - u * (0.5 * size), size, alpha, r, u)
        }
        beginSigns(camera)
        glDisable(GL_DEPTH_TEST)
        val capture = s.rounds?.capture
        for ((i, at) in g.arena.capturePoints.withIndex()) {
            val team = capture?.takeIf { (it.point ?: 0) == i && (now * 4).toInt() % 2 == 0 }?.team
            mark(sign("point $i $team") { marks.point(Words.point(i)!!, team) }, at, 26 * dp)
        }
        if (g.arena.capturePoints.isEmpty()) for (team in 0..1) hang(sign("base $team") { marks.word("BASE", teamLight(team)) }, g.arena.base(team), 15 * dp, 1f, right, up)

        val carriers = s.flags.mapNotNull { it.carriedBy }.toSet()
        for (f in s.flags) if (f.carriedBy == null) {
            val was = before.flags.firstOrNull { it.key == f.key }?.at ?: f.at
            val at = if ((was - f.at).length() > TELEPORT_DISTANCE) f.at else was.mix(f.at, share)
            mark(marks.flag, at, 23 * dp, if (f.backIn > 0.0 || carriers.isNotEmpty()) 0.4f else 1f, lift = 8 * dp)
        }
        // Those who matter most last, so that they are on top.
        val order = g.players.sortedBy { (if (it.state.alive) 1 else 0) + (if (it.state.pid in carriers) 1 else 0) }
        val size = max(20 * dp, 1.6)
        for (p in order) {
            val team = p.state.team.coerceIn(0, 1)
            if (!p.state.alive) { mark(marks.out[team], p.at, 0.7 * size, 0.7f); continue }
            if (p.state.pid in carriers) mark(marks.halo, p.at, 1.55 * size)
            mark(marks.robots[team], p.at, size, turned = p.yaw - g.camera!!.yaw)
            if (p.state.pid in carriers) mark(marks.flag, p.at, 21 * dp, lift = 0.75 * size + 9 * dp)
        }
        // Names go below, unless something else is there already.
        class Place(val x: Double, val y: Double, val wide: Double, val high: Double, val pid: Int)
        fun place(at: Vec, wide: Double, high: Double, pid: Int) =
            Place(at.x * right.x + at.y * right.y, at.x * up.x + at.y * up.y + at.z * up.z, wide, high, pid)
        val taken = order.filter { it.state.alive }.mapTo(ArrayList()) { place(it.at, 0.8 * size, 0.8 * size, it.state.pid) }
        for (p in order.reversed()) if (p.state.alive) {
            val name = sign("map ${p.state.name}") { marks.word(p.state.name, if (p.state.human) FRIEND_LIGHT else Color.WHITE) }
            val high = 13 * dp
            val at = p.at - up * (0.45 * size * (if (p.state.pid in carriers) 1.5 else 1.0) + high)
            val here = place(at + up * (0.5 * high), high * name.shape, high, p.state.pid)
            if (taken.any { it.pid != here.pid && abs(it.x - here.x) < 0.47 * (it.wide + here.wide) && abs(it.y - here.y) < 0.4 * (it.high + here.high) }) continue
            taken.add(here)
            hang(name, at, high, 1f, right, up)
        }
        forgetSigns(used)
        endSigns()
    }

    /** Lets go of names that are no longer on the screen, once there are many. */
    private fun forgetSigns(used: Set<String>) {
        if (signs.size > 40) signs.entries.removeAll { (name, sign) -> (name !in used).also { if (it) sign.delete() } }
    }

    private fun drawSigns(scene: SceneShapes, g: Match, camera: FloatArray, eye: Vec, right: Vec, up: Vec) {
        beginSigns(camera)
        for ((at, letter) in scene.letters) hang(letter, at + Vec(0.0, 0.0, 6.5), 3.0, 1f, right, up)
        // Your own team's names show through walls. If you only watch, everyone's do.
        glDisable(GL_DEPTH_TEST)
        val names = HashSet<String>()
        if (g.filming.on) {
            for (p in g.players) {
                val far = (p.at - eye).length()
                if (p.state.pid !in g.filming.show!!.cast || !p.state.alive || far > FILM_NAMES) continue
                val friend = g is Game && p.state.human && p.state.team == g.team
                val key = "show ${p.state.team} ${p.state.name}"
                names.add(key)
                val sign = signs.getOrPut(key) { Sign(p.state.name, if (friend) FRIEND_LIGHT else teamLight(p.state.team), 44f, true, if (friend) 8f else 0f) }
                // They stand close together, so a long name gets smaller.
                hang(sign, p.at + Vec(0.0, 0.0, 1.22), minOf(0.3, 1.5 / sign.shape), 1f, right, up)
            }
            forgetSigns(names)
            return endSigns()
        }
        if (g.flying) return endSigns()  // those beside you would fill the picture
        for (p in g.players) {
            if ((g is Game && p.state.team != g.team) || p.state.pid == g.pid || !p.state.alive || p.state.pid == g.followed) continue
            val key = if (g is Game) p.state.name else "${p.state.team} ${p.state.name}"
            names.add(key)
            val far = (p.at - eye).length()
            // People are bigger, and as clear from afar as from nearby.
            val friend = g is Game && p.state.human
            val alpha = if (friend) 1f else ((90.0 - far) / 40.0).coerceIn(0.0, 0.9).toFloat()
            if (alpha <= 0f) continue
            val sign = signs.getOrPut(key) { Sign(p.state.name, if (friend) FRIEND_LIGHT else if (g is Game) 0 else teamLight(p.state.team), 44f, true, if (friend) 8f else 0f) }
            hang(sign, p.at + Vec(0.0, 0.0, 1.35), max(0.45, (if (friend) 0.05 else 0.034) * far), alpha, right, up)
        }
        forgetSigns(names)
        endSigns()
    }

    // ---------- Enemies whom teammates see ----------
    private val spottedAlpha = HashMap<Int, Double>()
    private val spottedAt = HashMap<Int, Vec>()

    /** Marks them over everything else, where you cannot see them yourself. */
    private fun drawSpotted(g: Match, camera: FloatArray, eye: Vec, dt: Double, aspect: Double, wanted: Boolean) {
        val marked = if (wanted && g is Game) Spotted.of(g.view!!.after, g.players, g.team, eye, g.arena.blocks).associateBy { it.pid } else emptyMap()
        if (marked.isEmpty() && spottedAlpha.isEmpty()) return
        val dp = 2.0 / screenHeight
        val mark = marks.spotted[if (g is Game) 1 - g.team.coerceIn(0, 1) else 0]
        beginSigns(still)
        glDisable(GL_DEPTH_TEST)
        for (pid in marked.keys + spottedAlpha.keys) {
            marked[pid]?.let { spottedAt[pid] = it.at }
            val at = spottedAt.getValue(pid)
            val w = camera[3] * at.x + camera[7] * at.y + camera[11] * at.z + camera[15]
            val x = (camera[0] * at.x + camera[4] * at.y + camera[8] * at.z + camera[12]) / w
            val y = (camera[1] * at.x + camera[5] * at.y + camera[9] * at.z + camera[13]) / w
            val inView = w > 0.05 && abs(x) < 0.97 && abs(y) < 0.95
            // Faint around the crosshair, so that they never hide whom you aim at. They come up and go rather than blink.
            val free = 0.3 + 0.7 * ((kotlin.math.hypot(x * aspect, y) - 0.06) / 0.2).coerceIn(0.0, 1.0)
            val want = if (inView) (marked[pid]?.strength ?: 0.0) * free else 0.0
            val alpha = (spottedAlpha[pid] ?: 0.0).let { it + (want - it) * (1.0 - exp(-12.0 * dt)) }
            if (alpha < 0.02 && pid !in marked) { spottedAlpha.remove(pid); spottedAt.remove(pid); continue }
            spottedAlpha[pid] = alpha
            if (inView && alpha >= 0.02) pin(mark, x, y, 36 * dp * (18.0 / max(1.0, w)).coerceIn(0.75, 1.2), 0.0, alpha.toFloat(), aspect)
        }
        endSigns()
    }

    // ---------- The commander's hints ----------
    private val pointer = Pointer()
    private val still = Mat4.identity()
    private var hintAlpha = 0.0

    /** Draws where to go over everything else, or an arrow towards it. Makes no new objects, as it is there most of the time. */
    private fun drawHint(guide: Guide, camera: FloatArray, from: Camera, now: Double, dt: Double, aspect: Double) {
        val dp = 2.0 / screenHeight  // the screen is 2 high
        pointer.find(camera, from.eye, from.yaw, aspect, guide.x, guide.y, guide.z, hintEdge, 26 * dp / aspect, 26 * dp)
        // Fade, rather than blink when the crosshair sweeps over it.
        val want = 0.95 * guide.clear * pointer.clearOfCrosshair(aspect, screenHeight)
        hintAlpha += (want - hintAlpha) * (1.0 - exp(-14.0 * dt))
        val alpha = hintAlpha.toFloat()
        if (alpha < 0.02f) return
        beginSigns(still)
        glDisable(GL_DEPTH_TEST)
        val age = now - guide.since
        val pulse = if (age < PULSE_SECONDS) 1.0 + 0.45 * kotlin.math.sin(Math.PI * age / PULSE_SECONDS) else 1.0
        val size = (if (guide.watching) 26 else 32) * dp * pulse
        val x = pointer.x; val y = pointer.y
        if (!pointer.onScreen) pin(marks.hintArrow, x, y, 1.75 * size, pointer.angle, alpha, aspect)
        pin(marks.hints[guide.icon.ordinal], x, y, size, 0.0, alpha, aspect)
        if (!guide.watching) {
            // The metres, digit by digit. Below it, but above an arrow to the side, as the buttons are below those.
            val metres = Math.round(guide.distance).toInt().coerceIn(0, 999)
            val high = 15 * dp; val count = if (metres >= 100) 3 else if (metres >= 10) 2 else 1
            val step = 0.47 * high; val off = 0.5 * size + 0.6 * high
            val row = if (pointer.onScreen) y - off else if (abs(pointer.angle) > 50.0) y + off + 0.15 * size else y - off
            var at = x - 0.5 * step * (count + 0.5)
            var place = if (count == 3) 100 else if (count == 2) 10 else 1
            while (place > 0) {
                pin(marks.digits[metres / place % 10], at, row, high, 0.0, alpha, aspect, x)
                at += step; place /= 10
            }
            pin(marks.digits[10], at + 0.5 * step, row, high, 0.0, alpha, aspect, x)
        }
        endSigns()
    }

    /**
     * Pins a picture on the screen around a place, turned to the left by some degrees. [x] and [y]
     * are as [Pointer] gives them; anything further from [origin] is in heights of the screen.
     */
    private fun pin(sign: Sign, x: Double, y: Double, high: Double, turned: Double, alpha: Float, aspect: Double, origin: Double = x) {
        bind(0, GL_TEXTURE_2D, sign.id)
        val a = Math.toRadians(turned); val c = kotlin.math.cos(a); val s = kotlin.math.sin(a)
        val wide = high * sign.shape
        val upX = -s * high / aspect; val upY = c * high
        val middle = origin + (x - origin) / aspect
        signProgram.set("uCentre", (middle - 0.5 * upX).toFloat(), (y - 0.5 * upY).toFloat(), 0f)
        signProgram.set("uRight", (c * wide / aspect).toFloat(), (s * wide).toFloat(), 0f)
        signProgram.set("uUp", upX.toFloat(), upY.toFloat(), 0f)
        signProgram.set("uTint", alpha, alpha, alpha, alpha)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
    }

    private val crosshair = GlowMesh()
    private var shownGap = 0.012

    private fun drawCrosshair(climb: Double, spread: Double, now: Double, aspect: Double, fov: Double) {
        val y = tan(Math.toRadians(climb)) / tan(Math.toRadians(fov / 2))
        crosshair.clear()
        fun bar(x0: Double, y0: Double, x1: Double, y1: Double, color: FloatArray) =
            crosshair.quad(listOf(Vec(x0 / aspect, y0 + y, 0.0), Vec(x1 / aspect, y0 + y, 0.0), Vec(x1 / aspect, y1 + y, 0.0), Vec(x0 / aspect, y1 + y, 0.0)), color)
        // The marks are as far apart as a shot may stray.
        val gap = max(0.012, tan(Math.toRadians(spread)) / tan(Math.toRadians(fov / 2)))
        shownGap += (gap - shownGap) * 0.3
        for ((grow, color) in listOf(0.0025 to DARK, 0.0 to WHITE)) {
            val w = 0.0025 + grow; val a = shownGap - grow; val b = shownGap + 0.024 + grow
            bar(-w, -w, w, w, color)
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
        const val PULSE_SECONDS = 0.5
        const val PATIENCE = 10.0  // seconds to wait for the pictures
        const val FLASH_SECONDS = 0.45
        const val FILM_FOV = 62.0  // degrees from the bottom to the top of the picture in the show, whatever you play with
        const val FILM_NAMES = 11.0  // metres from which to show names in it
        val WHITE = floatArrayOf(1f, 1f, 1f)
        val BLACK = floatArrayOf(0f, 0f, 0f)
        val RIM = floatArrayOf(0.92f, 0.96f, 1f)
        val SMOKE_PAINT = floatArrayOf(0.80f, 0.82f, 0.86f)
        val SENSOR_PAINT = floatArrayOf(0.35f, 0.95f, 0.60f)
        val SENSOR_FOOT = floatArrayOf(0.20f, 0.21f, 0.25f)
        val SENSOR_LIT = floatArrayOf(1f, 0.95f, 0.6f)
        val SENSOR_DARK = floatArrayOf(0.12f, 0.12f, 0.14f)
        val SHELL = floatArrayOf(1f, 0.5f, 0.12f)
        val FLASH = floatArrayOf(1f, 0.85f, 0.55f)
        val DARK = floatArrayOf(0f, 0f, 0f, 0.6f)
        val HIT = floatArrayOf(1f, 0.25f, 0.12f)
    }
}
