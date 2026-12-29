package ctf.lasertag.core

import java.io.File
import java.util.Random
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Plays on a real server without a screen, with the code that the app uses, and reports how it went.
 * Runs roughly towards the enemy, jumps, shoots at whoever is in sight, and throws grenades. With "watch"
 * after the other arguments it only watches, and changes the view now and then. With "tap" it
 * fires as someone who taps does: the shot comes 0.12 s after aiming, with the view turned away.
 * With "hear=FILE" at the end, it writes what there was to hear to a WAV file.
 */
fun main(all: Array<String>) {
    val (host, port, length) = all
    val recording = all.last().takeIf { it.startsWith("hear=") }?.let { Recording(File(it.substring(5))) }
    val args = all.filter { !it.startsWith("hear=") }
    if (args.getOrNull(3) == "watch") return watch(host, port.toInt(), length.toDouble(), recording)
    val maps = File(System.getProperty("game")).resolve("configs/maps")
    val tapping = args.getOrNull(3) == "tap"
    var tap: Aim? = null; var nextTap = 0.0; var tapped = 0
    val client = GameClient(host, port.toInt(), Visit("Headless", note = ::println)) { (name) -> maps.resolve("$name.json").takeIf { it.exists() }?.let { Arena.parse(it.readText(), name) } }
    client.start()
    val controls = Controls(); val random = Random(3)
    var session: Session? = null; var game: Game? = null
    val end = seconds() + length.toDouble()
    var last = seconds(); var nextChange = 0.0
    var frames = 0; var predicted = 0; var distance = 0.0; var before: Vec? = null; var worstJump = 0.0
    val fired = HashSet<Int>(); var ownHits = 0; var lastBanner = ""; var wasAlive = false; var outs = 0
    val server = ArrayList<String>(); var lastOrders = "none"; var hinted = 0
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
            if (target == null) {
                // Roughly towards the nearest enemy, so that there is something to shoot at.
                val near = g.me?.let { me -> g.players.filter { it.state.team != s.team && it.state.alive }.minByOrNull { (it.at - me).length() }?.let { it.at - me } }
                val turn = near?.let { (Math.toDegrees(atan2(-it.x, it.y)) - g.yaw + 180).mod(360.0) - 180 } ?: 0.0
                controls.turn(turn + random.nextGaussian() * 60, -g.pitch)
            }
            controls.grenade = !controls.grenade && random.nextInt(6) == 0
        }
        controls.fire = target != null && !tapping
        tap?.takeIf { now - it.time > 0.12 }?.let { controls.tap(it); tap = null; tapped++ }
        if (target != null) {
            val d = target.at - eye!!
            controls.turn(((Math.toDegrees(atan2(-d.x, d.y)) - g.yaw + 180).mod(360.0) - 180), Math.toDegrees(atan2(d.z, hypot(d.x, d.y))) - g.pitch - g.climb)
            if (tapping && now > nextTap) { tap = controls.aim(now); nextTap = now + 0.7; controls.turn(25.0, 0.0) }
        }
        g.update(now, dt)
        recording?.update(now, dt, g)
        frames++
        if (g.predictor.active) predicted++
        g.shots.filter { it.owner == s.pid }.forEach { fired.add(fired.size); if (g.players.any { p -> p.state.team != s.team && hypot(p.at.x - it.to.x, p.at.y - it.to.y) < 1.2 && kotlin.math.abs(p.at.z - it.to.z) < 1.5 }) ownHits++ }
        val me = g.me
        if (me != null && before != null && g.alive && wasAlive) {
            val step = (me - before).length(); distance += step
            if (step < 5) worstJump = maxOf(worstJump, step / maxOf(dt, 0.004))
        }
        if (wasAlive && !g.alive) outs++
        wasAlive = g.alive
        before = me
        val hud = g.hud(now)
        val orders = hud.orders?.let { "${it.number} ${it.icon} ${it.text}" + (if (it.grenade) ", grenade" else "") + (if (it.low) ", low" else "") + "; ${it.plan}" } ?: "none"
        if (orders != lastOrders) { println("hint: $orders" + (if (g.guide.marked) " at %.0f m, %s s".format(g.guide.distance, hud.orders?.soon) else "")); lastOrders = orders }
        if (hud.orders != null) { hinted++; if (!g.alive) println("a hint while out!") }
        val banner = hud.banner.firstOrNull() ?: ""
        if (banner != lastBanner) { println("banner: ${hud.banner}"); lastBanner = banner }
        for (line in hud.news + hud.tags) { val text = line.joinToString("") { it.text }; if (text !in server) { server.add(text); println("  $text") } }
    }
    val g = game ?: run { println("never joined: ${client.status}"); return client.leave() }
    val me = g.timeline.latest?.player(g.pid)
    println(
        "RESULT frames=$frames hinted=$hinted predicted=$predicted moved=%.0fm corrections=${g.predictor.corrections} fastest=%.1fm/s shots=${fired.size} atEnemies=$ownHits taps=$tapped "
            .format(distance, worstJump) +
            "tags=${me?.tags} outs=${me?.outs} (seen $outs) ping=${me?.ping}ms delay=%.0fms arenaSeemsWrong=${g.arenaSeemsWrong}".format(1000 * g.timeline.delay),
    )
    recording?.save()
    client.leave()
}

/** Mixes a match as the app does, but into a file. */
private class Recording(private val file: File) {
    private val game = File(System.getProperty("game"))
    private val sounds = Sounds { game.resolve("sounds/$it").readBytes() }
    private val mixer = Mixer(48000, sounds.rate)
    private val listening = Listening(sounds, Noises(game.resolve("configs/noises.json").readText()), mixer)
    private val out = java.io.ByteArrayOutputStream()
    private val heard = java.util.TreeMap<String, Int>()
    private var due = 0.0; private var cost = 0L; private var mixing = 0L; private var worst = 0L; private var frames = 0; private var peak = 0f

    fun update(now: Double, dt: Double, m: Match) {
        for (n in m.noises) heard.merge(n.kind, 1, Int::plus)
        val begun = System.nanoTime()
        listening.update(now, m)
        val took = System.nanoTime() - begun
        cost += took; frames++
        if (frames > 500) worst = maxOf(worst, took)
        due += dt * 48000
        val piece = FloatArray(2 * Mixer.PIECE)
        val from = System.nanoTime()
        while (due >= Mixer.PIECE) {
            due -= Mixer.PIECE
            mixer.mix(piece, Mixer.PIECE)
            for (v in piece) { peak = maxOf(peak, kotlin.math.abs(v)); val i = (v * 32767).toInt(); out.write(i); out.write(i shr 8) }
        }
        mixing += System.nanoTime() - from
    }

    fun save() {
        val head = java.nio.ByteBuffer.allocate(44).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        head.put("RIFF".toByteArray()).putInt(36 + out.size()).put("WAVEfmt ".toByteArray()).putInt(16).putShort(1).putShort(2).putInt(48000).putInt(192000).putShort(4).putShort(16)
        head.put("data".toByteArray()).putInt(out.size())
        file.writeBytes(head.array() + out.toByteArray())
        println("SOUND $heard; %.3f ms a frame, at worst %.2f; mixing takes %.1f %% of a core; peak %.2f, dropped ${mixer.dropped}".format(cost / 1e6 / frames, worst / 1e6, 100.0 * mixing / 1e9 / (out.size() / 192000.0), peak))
    }
}

private fun watch(host: String, port: Int, length: Double, recording: Recording?) {
    val maps = File(System.getProperty("game")).resolve("configs/maps")
    val client = GameClient(host, port, Visit("Headless", watch = true, note = ::println)) { (name) -> maps.resolve("$name.json").takeIf { it.exists() }?.let { Arena.parse(it.readText(), name) } }
    client.start()
    val controls = Controls(); val watch = WatchControls(); val random = Random(3)
    var session: Session? = null; var on: Spectator? = null
    val begun = seconds(); var last = begun; var changedAt = begun; var nextTouch = begun + 60
    var frames = 0; var blind = 0; var joined = 0; var changes = 0; var shortest = 999.0
    var following: String? = null; var banner = ""; var said = ""
    while (seconds() < begun + length) {
        Thread.sleep(8)
        val now = seconds(); val dt = now - last; last = now
        val s = client.session
        val status = client.status.javaClass.simpleName
        if (status != said) { println("%6.1f %s".format(now - begun, client.status)); said = status }
        if (s == null || s.closed) continue
        if (s !== session) { session = s; on = Spectator(s, controls, watch); joined++ }
        val v = on!!
        v.update(now, dt)
        recording?.update(now, dt, v)
        if (v.view == null) continue
        frames++
        if (v.camera == null) blind++
        val hud = v.hud(now); val plate = hud.watching!!
        if (plate.way == Way.FOLLOW && plate.name != following) {
            println("%6.1f %s %s %s".format(now - begun, if (plate.auto) "auto" else "picked", plate.name, plate.note))
            if (following != null) { changes++; shortest = minOf(shortest, now - changedAt) }
            following = plate.name; changedAt = now
        }
        hud.banner.firstOrNull().let { if (it != null && it != banner) println("%6.1f   ${hud.banner}".format(now - begun)); banner = it ?: "" }
        if (now > nextTouch) {
            nextTouch = now + 10
            when (random.nextInt(4)) {
                0 -> watch.nextWay()
                1 -> { watch.pick(if (random.nextBoolean()) 1 else -1); changedAt = -999.0 }
                2 -> if (!watch.auto) watch.toggleAuto()
                else -> { controls.turn(60.0, 5.0); watch.move(0.1, 0.1, 1.3, 0.2, 0.0) }
            }
            println("%6.1f   way ${watch.way} auto ${watch.auto}".format(now - begun))
        }
    }
    println("RESULT frames=$frames without a camera=$blind joined=$joined changes=$changes shortest=%.1fs".format(shortest))
    recording?.save()
    client.leave()
}
