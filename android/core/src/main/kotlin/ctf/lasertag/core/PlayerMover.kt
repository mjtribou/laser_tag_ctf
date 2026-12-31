package ctf.lasertag.core

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

private const val MAX_FALL_SPEED = 55.0
private const val TINY = 1e-6

/** Everything that decides where a player's next move takes them. */
data class MoverState(
    var x: Double = 0.0, var y: Double = 0.0, var z: Double = 0.0,
    var vx: Double = 0.0, var vy: Double = 0.0, var vz: Double = 0.0,
    var onGround: Boolean = true, var warped: Boolean = false,
) {
    val spot get() = Vec(x, y, z)
}

/** The server's settings that this app works with. They come with its welcome. */
class Rules(private val given: Map<String, Any?>) {
    fun get(name: String, default: Double): Double = given.num(name, default)

    val runSpeed = get("run_speed", 7.0)
    val jumpSpeed = get("jump_speed", 3.0)
    val radius = get("player_radius", 0.5)
    val height = get("player_height", 2.0)
    val fireRate = get("rapid_fire_rate_hz", 10.0)
    val magazine = get("shots_per_mag", 20.0).toInt()
    val reloadSeconds = get("reload_seconds", 1.5)
    val laserRange = get("laser_range_m", 80.0)
    val grenadeRadius = get("grenade_radius", 5.0)
    val grenadeCharge = get("grenade_max_charge", 1.5)
    val pellets = get("pellets", 1.0).toInt().coerceIn(1, 40)

    private val others = HashMap<Blaster, Rules>()
    /** Returns the rules for whoever has a [blaster], which the server lists by how they differ. Older servers have only one. */
    fun of(blaster: Blaster): Rules = others.getOrPut(blaster) { Rules(given + given["blasters"].asMap()[blaster.key].asMap()) }
    private val byGadget = HashMap<Gadget, Rules>()
    /** The same for whoever throws a [gadget]. */
    fun of(gadget: Gadget): Rules = byGadget.getOrPut(gadget) { Rules(given + given["gadgets"].asMap()[gadget.key].asMap()) }
    val severalGadgets get() = given["gadgets"].asMap().size > 1
    /** Whether there is anything to choose from. */
    val severalBlasters get() = given["blasters"].asMap().size > 1
}

/**
 * How players move. This has to give the same answers as game/player_movement.py, which the
 * server uses, so change the two together. The tests compare them.
 */
class PlayerMover(private val blocks: Blocks, rules: Rules) {
    val radius = rules.radius
    val height = rules.height
    private val cube = blocks.cube
    private val gravity = rules.get("gravity", 9.81)
    private val jumpSpeed = rules.get("jump_speed", 3.0)
    private val stepHeight = rules.get("step_height", 0.4)
    private val run = rules.get("run_speed", 7.0)
    private val walk = rules.get("walk_speed", 4.5)
    private val crouch = rules.get("crouch_speed", 2.5)

    // Metres per second gained each second: speeding up, letting go, turning back.
    private val onFloor: DoubleArray
    private val inAir: DoubleArray

    init {
        val ground = rules.get("acceleration_mps2", 20.0)
        val air = rules.get("air_acceleration_mps2", max(5.0, 0.5 * ground))
        onFloor = doubleArrayOf(ground, rules.get("decel_release_mps2", 0.5 * ground), rules.get("decel_counter_mps2", 1.6 * ground))
        inAir = doubleArrayOf(air, rules.get("air_decel_release_mps2", 0.5 * air), rules.get("air_decel_counter_mps2", 1.2 * air))
    }

    // The columns a player stands in, filled in by columns().
    private var columnI = IntArray(64)
    private var columnJ = IntArray(64)
    private var columnCount = 0

    // The answers of clearOfWalls().
    private var clearX = 0.0
    private var clearY = 0.0

    fun step(at: MoverState, strafe: Double, forward: Double, yaw: Double, dt: Double, jump: Boolean, walk: Boolean, crouch: Boolean) {
        accelerate(at, strafe, forward, yaw, dt, walk, crouch)
        var grounded = at.onGround
        if (jump && grounded) {
            at.vz = jumpSpeed
            grounded = false
        }
        // Short steps, so nobody passes through a corner however fast they go.
        val distance = hypot(at.vx, at.vy) * dt
        val pieces = max(1, ceil(distance / (0.5 * radius)).toInt())
        repeat(pieces) { goAcross(at, at.vx * dt / pieces, at.vy * dt / pieces, grounded) }
        goUpOrDown(at, dt, grounded)
    }

    private fun accelerate(at: MoverState, strafeIn: Double, forwardIn: Double, yaw: Double, dt: Double, walking: Boolean, crouching: Boolean) {
        val speed = if (crouching) crouch else if (walking) walk else run
        var strafe = strafeIn; var forward = forwardIn
        val effort = hypot(strafe, forward)
        if (effort > 1.0) { strafe /= effort; forward /= effort }
        val sin = sin(yaw); val cos = cos(yaw)
        val wantX = (cos * strafe - sin * forward) * speed
        val wantY = (sin * strafe + cos * forward) * speed

        val rates = if (at.onGround) onFloor else inAir
        val gain = if (effort <= TINY) rates[1] else if (at.vx * wantX + at.vy * wantY < 0.0) rates[2] else rates[0]
        val dx = wantX - at.vx; val dy = wantY - at.vy
        val change = hypot(dx, dy)
        val share = if (change > TINY) min(1.0, gain * dt / change) else 1.0
        at.vx += dx * share
        at.vy += dy * share
        val now = hypot(at.vx, at.vy)
        if (now > speed) {
            at.vx *= speed / now
            at.vy *= speed / now
        }
    }

    // ---------- Sideways ----------
    private fun goAcross(at: MoverState, dx: Double, dy: Double, grounded: Boolean) {
        val feet = at.z - 0.5 * height
        if (grounded && stepHeight >= cube) {
            // Blocks low enough to step onto do not get in the way.
            if (clearOfWalls(at.x + dx, at.y + dy, feet + stepHeight, null)) {
                val x = clearX; val y = clearY
                val floor = floorBetween(x, y, feet + stepHeight, feet + TINY)
                if (!floor.isNaN() && !blocked(x, y, floor)) {
                    at.x = x; at.y = y
                    at.z = floor + 0.5 * height
                    return
                }
            }
        }
        if (clearOfWalls(at.x + dx, at.y + dy, feet, at)) {
            at.x = clearX; at.y = clearY
        } else if (blocked(at.x, at.y, feet)) {
            at.z = wayOut(at.x, at.y, feet) + 0.5 * height
        } else {
            at.vx = 0.0; at.vy = 0.0
        }
    }

    /** Finds the grid columns the player stands in, wholly or partly. */
    private fun columns(x: Double, y: Double) {
        val r = radius - TINY
        columnCount = 0
        for (i in floor((x - r) / cube).toInt()..floor((x + r) / cube).toInt()) {
            val dx = max(max(i * cube - x, 0.0), x - (i + 1) * cube)
            for (j in floor((y - r) / cube).toInt()..floor((y + r) / cube).toInt()) {
                val dy = max(max(j * cube - y, 0.0), y - (j + 1) * cube)
                if (dx * dx + dy * dy < r * r) {
                    if (columnCount == columnI.size) {
                        columnI = columnI.copyOf(2 * columnCount)
                        columnJ = columnJ.copyOf(2 * columnCount)
                    }
                    columnI[columnCount] = i
                    columnJ[columnCount++] = j
                }
            }
        }
    }

    /** Finds the columns that have a wall in them for a player with their feet at this height. */
    private fun walls(x: Double, y: Double, feet: Double): Int {
        columns(x, y)
        val low = floor(feet / cube + TINY).toInt()
        val high = ceil((feet + height) / cube - TINY).toInt()
        var found = 0
        for (c in 0 until columnCount) {
            val i = columnI[c]; val j = columnJ[c]
            for (k in low until high) if (blocks.solid(i, j, k)) {
                columnI[found] = i
                columnJ[found++] = j
                break
            }
        }
        columnCount = found
        return found
    }

    private fun blocked(x: Double, y: Double, feet: Double) = walls(x, y, feet) > 0

    /** Finds the nearest spot touching no walls. Returns false if there is none. Takes away speed into them. */
    private fun clearOfWalls(startX: Double, startY: Double, feet: Double, motion: MoverState?): Boolean {
        val c = cube; val r = radius
        var x = startX; var y = startY
        repeat(4) {
            val walls = walls(x, y, feet)
            if (walls == 0) {
                clearX = x; clearY = y
                return true
            }
            // Flat faces first. A row of blocks then acts as one wall, with no edges to catch on.
            val corners = ArrayList<DoubleArray>(4)
            for (w in 0 until walls) {
                val left = columnI[w] * c; val near = columnJ[w] * c
                val inX = left < x && x < left + c; val inY = near < y && y < near + c
                if (inX && inY) return false
                if (inX) {
                    val side = if (y <= near) -1.0 else 1.0
                    y = if (side < 0) near - r else near + c + r
                    stopInto(motion, 0.0, side)
                } else if (inY) {
                    val side = if (x <= left) -1.0 else 1.0
                    x = if (side < 0) left - r else left + c + r
                    stopInto(motion, side, 0.0)
                } else {
                    corners.add(doubleArrayOf(if (x <= left) left else left + c, if (y <= near) near else near + c))
                }
            }
            for ((cornerX, cornerY) in corners) {
                val dx = x - cornerX; val dy = y - cornerY
                val away = hypot(dx, dy)
                if (TINY < away && away < r - TINY) {
                    x = cornerX + dx / away * r
                    y = cornerY + dy / away * r
                    stopInto(motion, dx / away, dy / away)
                }
            }
        }
        if (blocked(x, y, feet)) return false
        clearX = x; clearY = y
        return true
    }

    private fun stopInto(motion: MoverState?, nx: Double, ny: Double) {
        if (motion == null) return
        val into = motion.vx * nx + motion.vy * ny
        if (into < 0.0) {
            motion.vx -= into * nx
            motion.vy -= into * ny
        }
    }

    /** Returns the first height with room, for a player who ended up inside a block. */
    private fun wayOut(x: Double, y: Double, feet: Double): Double {
        var layer = floor(feet / cube + TINY).toInt() + 1
        while (blocked(x, y, layer * cube)) layer++
        return layer * cube
    }

    // ---------- Up and down ----------
    private fun goUpOrDown(at: MoverState, dt: Double, grounded: Boolean) {
        val rise = at.vz * dt - 0.5 * gravity * dt * dt
        at.vz = max(-MAX_FALL_SPEED, at.vz - gravity * dt)
        at.onGround = false
        val feet = at.z - 0.5 * height
        if (rise > 0.0) {
            val ceiling = ceilingBetween(at.x, at.y, feet + height, feet + height + rise)
            if (!ceiling.isNaN()) {
                at.z = ceiling - 0.5 * height
                at.vz = 0.0
            } else {
                at.z += rise
            }
            return
        }
        // Follow the floor down small steps rather than falling off them.
        val reach = if (grounded && stepHeight >= cube) max(-rise, stepHeight) else -rise
        val floor = floorBetween(at.x, at.y, feet, feet - reach)
        if (!floor.isNaN()) {
            at.z = floor + 0.5 * height
            at.vz = 0.0
            at.onGround = true
        } else {
            at.z += rise
        }
    }

    private fun anySolid(layer: Int): Boolean {
        for (c in 0 until columnCount) if (blocks.solid(columnI[c], columnJ[c], layer)) return true
        return false
    }

    /** Returns the highest floor from [high] down to [low], or NaN. */
    private fun floorBetween(x: Double, y: Double, high: Double, low: Double): Double {
        columns(x, y)
        var layer = floor(high / cube + TINY).toInt()
        while (layer * cube >= low - TINY) {
            if (anySolid(layer - 1)) return layer * cube
            layer--
        }
        return Double.NaN
    }

    private fun ceilingBetween(x: Double, y: Double, low: Double, high: Double): Double {
        columns(x, y)
        var layer = ceil(low / cube - TINY).toInt()
        while (layer * cube < high) {
            if (anySolid(layer)) return layer * cube
            layer++
        }
        return Double.NaN
    }
}

// ---------- Launch pads and portals ----------
const val PAD_RADIUS = 0.7
const val PORTAL_RADIUS = 0.7
private const val PORTAL_CLEAR = 1.5
private const val FLOOR_REACH = 0.5

/** The moving parts of an arena. Matches game/arena_features.py. */
class ArenaFeatures(arena: Arena, playerHeight: Double) {
    private val pads = arena.pads
    private val ends = arena.portals.flatMap { listOf(it.a to it.b, it.b to it.a) }
    private val halfHeight = 0.5 * playerHeight

    private fun on(at: MoverState, spot: Vec, radius: Double) =
        hypot(at.x - spot.x, at.y - spot.y) <= radius && abs(at.z - halfHeight - spot.z) <= FLOOR_REACH

    /** Launches or warps a player who has just moved. */
    fun apply(at: MoverState) {
        if (at.onGround) for (pad in pads) if (on(at, pad.pos, PAD_RADIUS)) {
            at.vz = pad.speed
            at.onGround = false
            break
        }
        // Someone running out of a portal must get well clear before it takes them back.
        val radius = if (at.warped) PORTAL_CLEAR else PORTAL_RADIUS
        for ((here, there) in ends) if (on(at, here, radius)) {
            if (!at.warped) {
                at.warped = true
                at.x = there.x; at.y = there.y; at.z = there.z + halfHeight + 0.05
            }
            return
        }
        at.warped = false
    }
}
