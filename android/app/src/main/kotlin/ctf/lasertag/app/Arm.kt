package ctf.lasertag.app

import ctf.lasertag.core.Mat4
import ctf.lasertag.core.Model
import ctf.lasertag.core.Vec
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/** Your own arm with the blaster, which moves as in render/view_model.py. */
class Arm(private val robot: Model) {
    private val shoulder = robot.find("Shoulder.R")
    private val blaster = robot.find("Blaster")
    private val rest = robot.pose(Mat4.identity())[shoulder].copyOf().also { it[12] = 0f; it[13] = 0f; it[14] = 0f }
    val nodes = robot.nodes.indices.filter { robot.isUnder(it, shoulder) }
    val places = Array(robot.nodes.size) { Mat4.identity() }

    private var kick = 0.0
    private var shine = 0.0
    private var carried = Vec.ZERO  // the velocity the arm has caught up with
    private var shift = Vec.ZERO  // right, forward, up
    private var lagYaw = 0.0
    private var lagPitch = 0.0
    private var lastYaw = Double.NaN
    private var lastPitch = 0.0

    fun fire() {
        kick = min(1.4, kick + 1.0)
        shine = LIGHT_TIME
    }

    fun hide() { lastYaw = Double.NaN; kick = 0.0; shine = 0.0 }

    /** How much the last shot still lights it up. */
    val glare: Float get() = (max(0.0, shine) / LIGHT_TIME).let { (it * it).toFloat() }
    /** Where the blaster goes, and how far in front of that the shots come out. */
    val tip: FloatArray get() = places[blaster]
    var ahead = Vec.ZERO
    val muzzle: Vec get() = Mat4.apply(tip, ahead)

    fun update(dtIn: Double, eye: Vec, yaw: Double, pitch: Double, velocity: Vec) {
        val dt = dtIn.coerceIn(1e-4, 0.1)
        if (lastYaw.isNaN()) { lastYaw = yaw; lastPitch = pitch; carried = velocity; shift = Vec.ZERO }
        // Trail a little behind quick turns.
        val ease = 1.0 - exp(-12.0 * dt)
        lagYaw += ((-TURN_LAG * ((yaw - lastYaw + 180.0).mod(360.0) - 180.0) / dt).coerceIn(-3.5, 3.5) - lagYaw) * ease
        lagPitch += ((-TURN_LAG * (pitch - lastPitch) / dt).coerceIn(-3.5, 3.5) - lagPitch) * ease
        lastYaw = yaw; lastPitch = pitch
        // Lag behind changes of velocity. At a constant one the arm catches up and is still.
        val behind = carried - velocity
        carried = velocity + behind * exp(-8.0 * dt)
        val turn = Math.toRadians(yaw)
        var want = Vec(behind.x * cos(turn) + behind.y * sin(turn), -behind.x * sin(turn) + behind.y * cos(turn), behind.z) * 0.014
        if (want.length() > 0.045) want *= 0.045 / want.length()
        shift += (want - shift) * (1.0 - exp(-20.0 * dt))
        kick *= exp(-14.0 * dt)
        shine -= dt

        val camera = Mat4.times(Mat4.move(eye), Mat4.turn(yaw, pitch, 0.0))
        val at = Vec(0.27, 0.12, -0.25) + shift - Vec(0.0, 0.12 * kick, 0.0)
        val root = Mat4.times(
            camera, Mat4.times(Mat4.move(at), Mat4.turn(4.0 + lagYaw, 3.0 + lagPitch + 1.2 * kick + 40.0 * (shift.z - shift.y), 40.0 * shift.x)),
        )
        for (n in nodes) places[n] = if (n == shoulder) Mat4.times(root, rest) else Mat4.times(places[robot.nodes[n].parent], robot.nodes[n].local)
    }

    private companion object {
        const val TURN_LAG = 0.012
        const val LIGHT_TIME = 0.1
    }
}
