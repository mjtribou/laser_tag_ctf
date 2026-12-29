package ctf.lasertag.core

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.tan

/** Behind a robot. You can look around it, and after a while the view goes back behind it. */
class FollowView {
    private var pid: Int? = null
    private var yaw = 0.0
    private var pitch = 0.0
    private var room = 0.0
    private var lift = 0.0  // degrees that it looks down more, to see over a wall right behind
    private var turnedAt = Double.NEGATIVE_INFINITY

    fun camera(now: Double, dt: Double, p: ShownPlayer, turnYaw: Double, turnPitch: Double, blocks: Blocks): Camera {
        val restPitch = REST_PITCH + 0.4 * p.pitch
        val new = p.state.pid != pid
        if (new) {
            pid = p.state.pid
            yaw = p.yaw; pitch = restPitch
            turnedAt = Double.NEGATIVE_INFINITY
        }
        if (turnYaw != 0.0 || turnPitch != 0.0) turnedAt = now
        yaw += turnYaw
        pitch = (pitch + turnPitch).coerceIn(-85.0, 60.0)
        // Go back slowly at first. Someone who is out no longer turns, so stay as it is.
        val eager = ((now - turnedAt - HOLD) / EASE).coerceIn(0.0, 1.0)
        if (p.state.alive && eager > 0.0) {
            val share = 1.0 - exp(-4.0 * eager * dt)
            yaw = lerpDegrees(yaw, p.yaw, share)
            pitch += (restPitch - pitch) * share
        }
        yaw = yaw.mod(360.0)
        // Get out of a wall at once, but go back out gently.
        // Look on both sides too, or the corner of a wall may cover half the picture.
        val right = Vec(Math.cos(Math.toRadians(yaw)), sin(Math.toRadians(yaw)), 0.0)
        fun roomAt(lift: Double) = listOf(-WIDTH, 0.0, WIDTH).minOf { Watching.roomBehind(p.at + right * it, yaw, down(lift), blocks) }
        var needed = 0.0
        if (roomAt(0.0) < ENOUGH) {
            val rooms = LIFTS.map { it to roomAt(it) }
            needed = (rooms.firstOrNull { it.second >= ENOUGH } ?: rooms.maxBy { it.second }).first
        }
        lift = if (new) needed else lift + (needed - lift) * (1.0 - exp(-6.0 * dt))
        val pitch = down(lift)
        val most = roomAt(lift)
        room = if (new || most < room) most else room + (most - room) * (1.0 - exp(-5.0 * dt))
        return Camera(Watching.shoulder(p.at) + Watching.back(yaw, pitch) * room, yaw, pitch)
    }

    private fun down(lift: Double) = max(-85.0, pitch - lift)

    companion object {
        const val HOLD = 2.5  // seconds after you turned it
        private const val EASE = 1.5
        private const val WIDTH = 0.4  // metres to each side to keep clear, which is within the robot
        private const val ENOUGH = 2.2  // metres from the robot to see it well
        private val LIFTS = listOf(0.0, 15.0, 30.0, 45.0, 60.0, 72.0)
        private const val REST_PITCH = -10.0
    }
}

/** The whole arena from above, tilted a little. The red base is on the left, or nearest to you in arenas that fit better that way. */
class AboveView(private val arena: Arena) {
    private var shape = 0.0
    private var whole = 100.0  // how far away to be to see everything
    private var middle = Vec.ZERO
    private var focus = Vec.ZERO
    private var yaw = 0.0
    /** How many times closer than the whole arena. */
    var zoom = 1.0
        private set
    private val distance get() = whole / zoom

    /**
     * Moves and zooms with your fingers. Places on the screen are measured in heights of the
     * screen from its middle, to the right and up. [grow] is how much further apart two fingers are now.
     */
    fun move(right: Double, up: Double, grow: Double, atRight: Double, atUp: Double) {
        // Keep whatever is under the fingers there.
        val under = onGround(atRight - right, atUp - up)
        zoom = (zoom * grow).coerceIn(1.0, MOST_ZOOM)
        val now = onGround(atRight, atUp)
        focus = Vec(focus.x + under.x - now.x, focus.y + under.y - now.y, middle.z)
        keepInside()
    }

    fun camera(aspect: Double): Camera {
        if (shape != aspect) { yaw = 0.0; fit(aspect); shape = aspect; keepInside() }
        return Camera(focus + Watching.back(yaw, PITCH) * distance, yaw, PITCH)
    }

    /** From where to listen: over the middle of the picture, but near enough to hear something. */
    fun listener() = Camera(focus + Watching.back(yaw, PITCH) * min(distance, 25.0), yaw, PITCH)

    /** Returns how much of the ground, in metres, is as long as the screen is high. */
    val metresPerHeight get() = 2.0 * distance * tan(Math.toRadians(FOV / 2))

    private fun onGround(right: Double, up: Double): Vec {
        // The ray through this place on the screen, down to the height of the focus.
        val wide = 2.0 * tan(Math.toRadians(FOV / 2))
        val tilt = Math.toRadians(PITCH)
        val turn = Math.toRadians(yaw)
        val ahead = Math.cos(tilt) - up * wide * sin(tilt)
        val ray = Vec(right * wide * Math.cos(turn) - ahead * sin(turn), right * wide * sin(turn) + ahead * Math.cos(turn), sin(tilt) + up * wide * Math.cos(tilt))
        val eye = focus + Watching.back(yaw, PITCH) * distance
        val far = (focus.z - eye.z) / min(-0.05, ray.z)
        return eye + ray * far
    }

    /** Zoomed out, everything is on the screen, so there is nowhere to go. */
    private fun keepInside() {
        val free = 1.0 - 1.0 / zoom
        fun keep(v: Double, middle: Double, size: Double) = middle + (v - middle).coerceIn(-0.5 * size * free, 0.5 * size * free)
        focus = Vec(keep(focus.x, middle.x, arena.sizeX), keep(focus.y, middle.y, arena.sizeY), middle.z)
    }

    private fun fit(aspect: Double) {
        val b = arena.blocks
        val x = 0.5 * arena.sizeX; val y = 0.5 * arena.sizeY
        val low = min(0.0, b.lowZ * b.cube); val high = max(1.0, (b.lowZ + b.sizeZ) * b.cube)
        val corners = listOf(-x, x).flatMap { cx -> listOf(-y, y).flatMap { cy -> listOf(low, high).map { Vec(cx, cy, it) } } }
        // Try places to look at, and take the one from which everything fits from nearest by.
        // Turn it only if that helps, as the bases are easier to tell apart side by side.
        whole = Double.MAX_VALUE
        for (turned in listOf(0.0, -90.0)) {
            val ahead = Vec.forward(Math.toRadians(turned), 0.0)
            val places = (-30..30).map { ahead * (it / 40.0 * (if (turned == 0.0) arena.sizeY else arena.sizeX)) }
            val needed = places.map { at ->
                var near = 1.0; var far = 2000.0
                repeat(30) {
                    val d = 0.5 * (near + far)
                    if (fits(corners, at, turned, d, aspect)) far = d else near = d
                }
                far
            }
            val least = needed.min()
            if (least >= whole * (if (turned != 0.0) 0.93 else 1.0)) continue
            // In a wide arena several places do. The one in the middle of those leaves the same above and below.
            val good = places.indices.filter { needed[it] < 1.01 * least }
            val best = good[good.size / 2]
            whole = needed[best]; middle = places[best]; yaw = turned
        }
    }

    private fun fits(corners: List<Vec>, at: Vec, yaw: Double, distance: Double, aspect: Double): Boolean {
        val m = Mat4.times(Mat4.perspective(FOV, aspect, 1.0, 5000.0), Mat4.view(at + Watching.back(yaw, PITCH) * distance, yaw, PITCH))
        return corners.all { c ->
            val w = m[3] * c.x + m[7] * c.y + m[11] * c.z + m[15]
            val p = Mat4.apply(m, c)
            w > 1.0 && abs(p.x / w) <= SIDES && p.y / w <= TOP && p.y / w >= -BOTTOM
        }
    }

    companion object {
        const val FOV = 35.0  // narrow, so that the far side is not much smaller than the near one
        const val PITCH = -65.0
        const val MOST_ZOOM = 8.0
        // How much of the screen to use, from the middle outwards. The score is at the top.
        private const val SIDES = 0.95
        private const val TOP = 0.68
        private const val BOTTOM = 0.94
    }
}

/** Flies anywhere, through walls too. */
class FreeView(private val arena: Arena) {
    private var at: Camera? = null

    fun begin(from: Camera?) { if (from != null) at = from.copy(pitch = from.pitch.coerceIn(-89.0, 89.0)) }

    fun camera(dt: Double, strafe: Double, forward: Double, lift: Double, turnYaw: Double, turnPitch: Double): Camera {
        val was = at ?: Camera(Vec(0.0, -0.5 * arena.sizeY, 12.0), 0.0, -20.0)
        val yaw = (was.yaw + turnYaw).mod(360.0)
        val pitch = (was.pitch + turnPitch).coerceIn(-89.0, 89.0)
        val ahead = Vec.forward(Math.toRadians(yaw), Math.toRadians(pitch))
        val right = Vec(Math.cos(Math.toRadians(yaw)), Math.sin(Math.toRadians(yaw)), 0.0)
        val eye = was.eye + (ahead * forward + right * strafe + Vec(0.0, 0.0, lift)) * (SPEED * dt)
        val x = 0.5 * arena.sizeX + AROUND; val y = 0.5 * arena.sizeY + AROUND
        return Camera(Vec(eye.x.coerceIn(-x, x), eye.y.coerceIn(-y, y), eye.z.coerceIn(-10.0, HIGHEST)), yaw, pitch).also { at = it }
    }

    companion object {
        const val SPEED = 14.0  // metres a second, twice as fast as a robot
        private const val AROUND = 40.0
        private const val HIGHEST = 120.0
    }
}
