package ctf.lasertag.core

import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.sin

/**
 * The ground of an arena from above: where robots can walk, and how high up. Matches game/floor_plan.py.
 *
 * [floors] has the height of the highest floor in each column, in cells, or [WALL], from [lowX] and [lowY] on.
 */
class FloorPlan private constructor(val lowX: Int, val lowY: Int, val width: Int, val height: Int, val cube: Double, private val floors: IntArray) {
    fun floor(x: Int, y: Int) = floors[y * width + x]
    val lowest = floors.filter { it != WALL }.min()
    val highest = floors.max()

    companion object {
        const val WALL = -128  // where nobody can walk
        private const val HEADROOM = 2  // cells

        fun of(arena: Arena) = of(
            arena.blocks, listOf(arena.redBase, arena.blueBase) + arena.flagStands + arena.capturePoints + arena.portals.flatMap { listOf(it.a, it.b) },
        )

        /** Walks everywhere from [starts], up one cube at a time and down any drop, and draws what that covers. */
        fun of(blocks: Blocks, starts: List<Vec>): FloorPlan {
            val cube = blocks.cube
            fun free(x: Int, y: Int, z: Int) = (0 until HEADROOM).none { blocks.solid(x, y, z + it) }
            fun down(x: Int, y: Int, from: Int): Blocks.Cell? {
                var z = from
                while (z > blocks.lowZ) { if (blocks.solid(x, y, z - 1)) return Blocks.Cell(x, y, z); z-- }
                return null
            }
            val todo = ArrayDeque<Blocks.Cell>()
            for (s in starts) {
                val x = floor(s.x / cube).toInt(); val y = floor(s.y / cube).toInt(); val z = floor(s.z / cube + 0.1).toInt()
                (0..3).firstOrNull { free(x, y, z + it) }?.let { up -> down(x, y, z + up)?.let(todo::add) }
            }
            val seen = HashSet<Blocks.Cell>()
            while (todo.isNotEmpty()) {
                val here = todo.removeFirst()
                if (!seen.add(here)) continue
                val (x, y, z) = here
                for (side in 0..3) {
                    val i = x + Faces.NORMALS[side][0]; val j = y + Faces.NORMALS[side][1]
                    if (free(i, j, z)) down(i, j, z)?.let(todo::add)
                    else if (free(i, j, z + 1) && free(x, y, z + 1)) down(i, j, z + 1)?.let(todo::add)
                }
            }
            require(seen.isNotEmpty()) { "nobody can walk anywhere in this arena" }
            val lowX = seen.minOf { it.x }; val lowY = seen.minOf { it.y }
            val width = seen.maxOf { it.x } - lowX + 1; val height = seen.maxOf { it.y } - lowY + 1
            val floors = IntArray(width * height) { WALL }
            for (c in seen) { val i = (c.y - lowY) * width + c.x - lowX; floors[i] = maxOf(floors[i], c.z) }
            return FloorPlan(lowX, lowY, width, height, cube, floors)
        }
    }
}

/** An enemy whom your team sees, or did [age] seconds ago, when they were at [x] and [y], and at the height [z] if the server says so. */
class Sighting(val pid: Int, val x: Double, val y: Double, val age: Double, val z: Double? = null)

/** Someone on the mini map, or a flag if there is no [team]. [yaw] is null where you cannot tell. A [friend] is a person on your side. */
data class MapMark(val x: Double, val y: Double, val team: Int?, val yaw: Double?, val you: Boolean = false, val strength: Float = 1f, val carried: Boolean = false, val friend: Boolean = false)

/** The middle of the round map, and which way is up there, in degrees. */
data class MapView(val x: Double, val y: Double, val yaw: Double)

/** All there is to draw: the ground, the capture [points] and who is where. */
data class MiniMapView(val plan: FloorPlan, val points: List<Vec>, val marks: List<MapMark>, val view: MapView, val discs: List<MapDisc> = emptyList())

/** Smoke, or if there is a [team] how far one of its sensors reaches, in metres. */
data class MapDisc(val x: Double, val y: Double, val radius: Double, val team: Int?, val sees: Boolean = false)

/** A place on the drawn map, in pixels, or the nearest on its edge if it is not [onMap]. */
class MapSpot(val x: Float, val y: Float, val onMap: Boolean)

/** How the ground lies on the screen. Heights go down there. */
sealed class MapFrame(val width: Float, val height: Float, /** In pixels. */ val metre: Float) {
    abstract fun place(x: Double, y: Double): MapSpot
    /** Which way something points on the map that looks along [yaw], in degrees to the left. */
    abstract fun turn(yaw: Double): Float

    /** The whole arena, which always lies the same way round: with A at the top in the towns. */
    class Whole(private val plan: FloorPlan, private val scale: Float) : MapFrame(plan.width * scale, plan.height * scale, (scale / plan.cube).toFloat()) {
        override fun place(x: Double, y: Double) = MapSpot(
            ((x / plan.cube - plan.lowX) * scale).toFloat().coerceIn(0f, width), (height - (y / plan.cube - plan.lowY) * scale).toFloat().coerceIn(0f, height), true,
        )
        override fun turn(yaw: Double) = yaw.toFloat()
    }

    /** A circle with [view] in the middle and what is ahead at the top, up to [reach] metres away. */
    class Around(private val view: MapView, private val reach: Double, private val radius: Float) : MapFrame(2 * radius, 2 * radius, (radius / reach).toFloat()) {
        private val c = cos(Math.toRadians(view.yaw)); private val s = sin(Math.toRadians(view.yaw))

        override fun place(x: Double, y: Double): MapSpot {
            val dx = x - view.x; val dy = y - view.y
            val right = dx * c + dy * s; val ahead = dy * c - dx * s
            val far = hypot(right, ahead) / reach
            val size = radius / reach / maxOf(1.0, far)
            return MapSpot((radius + right * size).toFloat(), (radius - ahead * size).toFloat(), far <= 1.0)
        }
        override fun turn(yaw: Double) = (yaw - view.yaw).toFloat()
    }
}

object MiniMap {
    /** Returns the smoke, and the sensors of a [team], or all of them if it is null. */
    fun discs(s: Snapshot, team: Int?): List<MapDisc> =
        s.smoke.filter { it.of - it.age > 0.5 }.map { MapDisc(it.at.x, it.at.y, it.radius, null) } +
            s.sensors.filter { team == null || it.team == team }.map { MapDisc(it.at.x, it.at.y, it.reach, it.team, it.sees) }

    const val FADES = 3.0  // seconds after which an enemy nobody sees any more is gone

    /**
     * Returns what to show, with the flags last. Matches render/mini_map.py.
     *
     * [team] is null for those who only watch the match: they see everyone. [you] is yourself or
     * whom you watch. If you are [playing], [view] is where you are, which the server hears of later.
     */
    fun marks(s: Snapshot, shown: List<ShownPlayer>, team: Int?, you: Int?, view: MapView, playing: Boolean): List<MapMark> {
        val seen = s.seen.filter { it.age < FADES }.associateBy { it.pid }
        val now = shown.associateBy { it.state.pid }
        val out = ArrayList<MapMark>()
        for (p in s.players) {
            if (!p.alive) continue
            val at = now[p.pid]?.at ?: p.at
            if (playing && p.pid == you) out.add(MapMark(view.x, view.y, p.team, view.yaw, true))
            else if (team == null || p.team == team) out.add(MapMark(at.x, at.y, p.team, now[p.pid]?.yaw ?: p.yaw, p.pid == you, friend = p.human && team != null))
            else seen[p.pid]?.let {
                val fresh = it.age < 0.25
                out.add(MapMark(if (fresh) at.x else it.x, if (fresh) at.y else it.y, p.team, null, strength = (1.0 - it.age / FADES).coerceAtLeast(0.15).toFloat()))
            }
        }
        for (f in s.flags) {
            val carrier = s.player(f.carriedBy)
            // One that an enemy carries is where they are, which you may not know.
            val known = carrier == null || team == null || carrier.team == team || (seen[carrier.pid]?.age ?: FADES) < 0.5
            if (!known || f.backIn > 0.0) continue
            val yours = playing && carrier != null && carrier.pid == you
            val at = carrier?.let { now[it.pid]?.at } ?: f.at
            out.add(MapMark(if (yours) view.x else at.x, if (yours) view.y else at.y, null, null, carried = carrier != null))
        }
        return out.sortedBy { if (it.team == null) 3 else if (it.you) 2 else if (it.friend) 1 else 0 }
    }
}
