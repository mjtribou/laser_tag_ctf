package ctf.lasertag.core

import java.io.File
import java.util.Random
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Plays on a real server without a screen, with the code that the app uses, and reports how it went.
 * Runs about at random, jumps, shoots at whoever is in sight, and throws grenades.
 */
fun main(args: Array<String>) {
    val (host, port, length) = args
    val maps = File(System.getProperty("game")).resolve("configs/maps")
    val client = GameClient(host, port.toInt(), "Headless") { name -> maps.resolve("$name.json").takeIf { it.exists() }?.let { Arena.parse(it.readText(), name) } }
    client.start()
    val controls = Controls(); val random = Random(3)
    var session: Session? = null; var game: Game? = null
    val end = seconds() + length.toDouble()
    var last = seconds(); var nextChange = 0.0
    var frames = 0; var predicted = 0; var distance = 0.0; var before: Vec? = null; var worstJump = 0.0
    val fired = HashSet<Int>(); var ownHits = 0; var lastBanner = ""; var wasAlive = false; var outs = 0
    val server = ArrayList<String>()
    while (seconds() < end) {
        Thread.sleep(8)
        val now = seconds(); val dt = now - last; last = now
        val s = client.session
        if (s == null || s.closed) { println("status ${client.status}"); Thread.sleep(200); continue }
        if (s !== session) {
            session = s; game = Game(s, controls)
            println("joined ${s.arena.name} as ${s.pid}, team ${s.team}")
        }
        val g = game!!
        val eye = g.eye(); val view = g.view
        val enemies = if (eye == null || view == null) emptyList() else g.players.filter { p ->
            p.state.team != s.team && p.state.alive && (p.at - eye).let { d ->
                Shooting.distanceToWall(s.arena.blocks, eye, d * (1 / d.length()), d.length()) == null
            }
        }
        val target = enemies.minByOrNull { (it.at - eye!!).length() }
        if (now > nextChange) {
            nextChange = now + 0.3 + random.nextDouble()
            controls.forward = if (random.nextInt(5) == 0) -0.5 else 1.0
            controls.strafe = listOf(-1.0, -0.4, 0.0, 0.0, 0.7)[random.nextInt(5)]
            if (random.nextInt(3) == 0) controls.pressJump() else controls.jump = false
            controls.crouch = random.nextInt(8) == 0
            if (target == null) controls.turn(random.nextGaussian() * 60, -g.pitch)
            controls.grenade = !controls.grenade && random.nextInt(6) == 0
        }
        controls.fire = target != null
        if (target != null) {
            val d = target.at - eye!!
            controls.turn(((Math.toDegrees(atan2(-d.x, d.y)) - g.yaw + 180).mod(360.0) - 180), Math.toDegrees(atan2(d.z, hypot(d.x, d.y))) - g.pitch - g.climb)
        }
        g.update(now, dt)
        frames++
        if (g.predictor.active) predicted++
        g.shots.filter { it.owner == s.pid }.forEach { fired.add(fired.size); if (it.hit) ownHits++ }
        val me = g.me
        if (me != null && before != null && g.alive && wasAlive) {
            val step = (me - before).length(); distance += step
            if (step < 5) worstJump = maxOf(worstJump, step / maxOf(dt, 0.004))
        }
        if (wasAlive && !g.alive) outs++
        wasAlive = g.alive
        before = me
        val hud = g.hud(now)
        val banner = hud.banner.firstOrNull() ?: ""
        if (banner != lastBanner) { println("banner: ${hud.banner}"); lastBanner = banner }
        for (line in hud.news + hud.tags) { val text = line.joinToString("") { it.text }; if (text !in server) { server.add(text); println("  $text") } }
    }
    val g = game ?: run { println("never joined: ${client.status}"); return client.leave() }
    val me = g.timeline.latest?.player(g.pid)
    println(
        "RESULT frames=$frames predicted=$predicted moved=%.0fm corrections=${g.predictor.corrections} fastest=%.1fm/s shots=${fired.size} "
            .format(distance, worstJump) +
            "tags=${me?.tags} outs=${me?.outs} (seen $outs) ping=${me?.ping}ms delay=%.0fms arenaSeemsWrong=${g.arenaSeemsWrong}".format(1000 * g.timeline.delay),
    )
    client.leave()
}
