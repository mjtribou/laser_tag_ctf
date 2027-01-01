package ctf.lasertag.app

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.media.AudioManager
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import ctf.lasertag.core.LastMatch
import ctf.lasertag.core.Lobby
import ctf.lasertag.core.LobbyState
import ctf.lasertag.core.NameWords
import ctf.lasertag.core.Rating
import ctf.lasertag.core.Secret
import ctf.lasertag.core.Standing
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** The ladder: how you stand, and the way into a match against robots that are about as good as you are. */
class LadderActivity : Activity() {
    private lateinit var settings: Settings
    private lateinit var page: LinearLayout
    private var lobby: Lobby? = null
    private var state: LobbyState = LobbyState.Connecting
    private var secret: Secret? = null
    private var young = false

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        settings = Settings(this)
        volumeControlStream = AudioManager.STREAM_MUSIC
        page = LinearLayout(this).apply { gravity = Gravity.CENTER; setPadding(dp(28f), dp(14f), dp(28f), dp(14f)) }
        val scroll = ScrollView(this).apply { isFillViewport = true; addView(page) }
        scroll.setOnApplyWindowInsetsListener { v, insets ->
            @Suppress("DEPRECATION") v.setPadding(insets.systemWindowInsetLeft, insets.systemWindowInsetTop, insets.systemWindowInsetRight, insets.systemWindowInsetBottom)
            insets
        }
        setContentView(scroll)
    }

    override fun onResume() {
        super.onResume()
        settings = Settings(this)  // they may have changed during a match
        Speaker.of(this).run { playMusic("menu"); resume() }
        // The connection stays open during a match, so that friends stay together.
        if (lobby == null || state is LobbyState.Lost) enter() else draw()
    }

    override fun onPause() {
        Speaker.of(this).pause()
        super.onPause()
    }

    override fun onDestroy() {
        lobby?.close()
        lobby = null
        super.onDestroy()
    }

    /** Goes to the lobby with the account of this phone, or one that is made now. */
    private fun enter() {
        lobby?.close()
        val mine = secret ?: Secret.of(settings.ladderCode) ?: Secret.new()
        secret = mine
        state = LobbyState.Connecting
        draw()
        val (host, port) = settings.ladder
        lateinit var here: Lobby
        here = Lobby(host, port, mine) { now -> runOnUiThread { if (lobby === here) changed(now) } }
        lobby = here
        here.start()
    }

    private fun changed(now: LobbyState) {
        state = now
        if (now is LobbyState.Home) settings.ladderCode = secret!!.code  // there is an account that it belongs to
        if (now is LobbyState.Forgotten) { settings.ladderCode = null; secret = null; finish(); return }
        draw()
        if (now is LobbyState.Ready) startActivity(
            Intent(this, PlayActivity::class.java).putExtra(PlayActivity.TICKET, now.go.ticket).putExtra(PlayActivity.PORT, now.go.port))
    }

    // ---------- What it shows ----------
    private fun draw() {
        page.removeAllViews()
        when (val s = state) {
            is LobbyState.Connecting -> say("Looking for the ladder…")
            is LobbyState.New -> welcome(s.names)
            is LobbyState.Home -> home(s)
            is LobbyState.Ready -> say("Your match is going on", "Back to the match") { lobby?.play() }
            is LobbyState.Lost -> say(s.why, "Try again") { enter() }
            is LobbyState.Forgotten -> {}
        }
    }

    private fun say(what: String, press: String? = null, then: () -> Unit = {}) {
        val parts = listOfNotNull(
            label(what, 20f, Color.WHITE).apply { gravity = Gravity.CENTER },
            press?.let { button(it, BLUE, then) }, button("Back", GRAY) { finish() })
        page.addView(column(*parts.toTypedArray()), LinearLayout.LayoutParams(dp(340f), WRAP_CONTENT))
    }

    private fun half(v: View, start: Int = 0) = page.addView(v, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginStart = start })

    private fun welcome(names: NameWords) {
        val choices = column()
        fun offer() {
            choices.removeAllViews()
            for (two in names.some(6).distinct().chunked(2)) choices.addView(LinearLayout(this).apply {
                for (n in two) addView(button(n, BLUE) { lobby?.begin(n, young) }, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { setMargins(dp(4f), dp(4f), dp(4f), dp(4f)) })
            })
        }
        offer()
        half(column(label("Who are you?", 24f, Color.WHITE), label("Choose a name. You can change it later.", 15f), choices, button("Other names", GRAY) { offer() }))
        half(column(
            tick("I am new to games like this, or under 9: start with easy robots", young) { young = it },
            button("I have a code", GRAY) { askForCode() }, button("Back", GRAY) { finish() }), dp(32f))
    }

    private fun home(s: LobbyState.Home) {
        val you = s.you
        val gained = s.last?.let { it.after.total - it.before.total } ?: 0
        val about = when {
            s.last == null -> if (you.rounds == 0) "Your first match finds out how good you are" else "${you.rounds} rounds played, ${you.won} won"
            gained > 0 -> if (s.last!!.after.number > s.last!!.before.number) "Welcome to ${you.league}!" else if (gained == 1) "You got a star!" else "You got $gained stars!"
            else -> "Last match: ${s.last!!.won} rounds won, ${s.last!!.lost} lost"
        }
        half(column(
            Badge(this, you),
            label(you.name, 22f, Color.WHITE).apply { gravity = Gravity.CENTER },
            label(about, 15f, if (gained > 0) GOLD else Color.LTGRAY).apply { gravity = Gravity.CENTER },
            *listOfNotNull(if (settings.showRatings) you.rating?.let { label(ratingLine(it, s.last), 15f).apply { gravity = Gravity.CENTER } } else null).toTypedArray(),
        ))
        val party = s.party
        val busy = s.waiting || party?.busy == true
        val play = button(if (s.waiting) "Getting the robots ready…" else if (party != null && party.members.size > 1) "Play together" else "Play", if (busy) GRAY else GREEN) { lobby?.play() }
            .apply { textSize = 26f; isEnabled = !busy; minHeight = dp(84f); id = R.id.play }
        val parts = mutableListOf<View>()
        s.notice?.let { parts += label(it, 15f, RED_LIGHT) }
        parts += play
        if (party == null) parts += pair(button("Play with friends", BLUE) { lobby?.makeParty() }, button("Join friends", BLUE) { askForParty() })
        else {
            parts += label("Friends can join with ${party.code}", 18f, Color.WHITE)
            parts += label(party.members.joinToString("\n") { if (it.you) "${it.name} (you)" else it.name }, 15f)
            parts += button("Leave the group", GRAY) { lobby?.leaveParty() }
        }
        parts += tick("Easier matches, for young or new players", you.young) { lobby?.setYoung(it) }
        parts += pair(button("Account", GRAY) { account() }.apply { textSize = 14f }, button("Back", GRAY) { finish() }.apply { textSize = 14f })
        half(column(*parts.toTypedArray()), dp(32f))
    }

    /** Tells the player's rating, and how the last match changed it. */
    private fun ratingLine(now: Rating, last: LastMatch?): String {
        val before = last?.before?.rating?.value; val after = last?.after?.rating?.value
        return "MMR $now" + if (before == null || after == null) "" else "  (%+d)".format(after - before)
    }

    private fun pair(a: View, b: View) = LinearLayout(this).apply {
        addView(a, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        addView(b, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginStart = dp(10f) })
    }

    // ---------- Questions ----------
    private fun ask(title: String, hint: String, then: (String) -> Unit) {
        val field = EditText(this).apply {
            this.hint = hint
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            imeOptions = EditorInfo.IME_ACTION_DONE or EditorInfo.IME_FLAG_NO_FULLSCREEN
        }
        AlertDialog.Builder(this).setTitle(title).setView(field).setPositiveButton("OK") { _, _ -> then(field.text.toString()) }.setNegativeButton("Back", null).show()
    }

    private fun askForParty() = ask("The code of your friends' group", "Four letters") { lobby?.joinParty(it) }

    private fun askForCode() = ask("The code of your account", "ABCD-EFGH-JKLM-NPQR") {
        val given = Secret.of(it)
        if (given == null) AlertDialog.Builder(this).setMessage("A code has 16 letters and digits. Please look at it again.").setPositiveButton("OK", null).show()
        else { secret = given; enter() }
    }

    private fun account() {
        val choices = arrayOf("Another name", "Show the code of this account", "Use another account", "Delete this account")
        AlertDialog.Builder(this).setTitle("Account").setItems(choices) { _, which ->
            when (which) {
                0 -> newName()
                1 -> AlertDialog.Builder(this).setTitle(secret?.code)
                    .setMessage("Write this down to play as the same player on another phone, or on a new one. Anyone who has it can play as you.").setPositiveButton("OK", null).show()
                2 -> askForCode()
                3 -> AlertDialog.Builder(this).setTitle("Delete this account?").setMessage("Its league and stars are gone for good.")
                    .setPositiveButton("Delete") { _, _ -> lobby?.forget() }.setNegativeButton("Keep", null).show()
            }
        }.show()
    }

    private fun newName() {
        val names = lobby?.names?.some(8)?.distinct()?.toTypedArray() ?: return
        AlertDialog.Builder(this).setTitle("Choose a name").setItems(names) { _, i -> lobby?.rename(names[i]) }.setNeutralButton("Others") { _, _ -> newName() }.setNegativeButton("Back", null).show()
    }

    private companion object {
        val BLUE = Color.rgb(38, 100, 220)
        val GREEN = Color.rgb(24, 128, 72)
        val GRAY = Color.rgb(58, 56, 96)
        val GOLD = Color.rgb(255, 205, 80)
    }
}

/** A league's badge with the stars in it, and how far the next star is. */
private class Badge(context: Context, private val s: Standing) : View(context) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val color = COLORS[s.number.coerceIn(0, COLORS.size - 1)]

    init { contentDescription = "${s.league}, ${s.stars} of ${s.of} stars" }

    override fun onMeasure(w: Int, h: Int) = setMeasuredDimension(MeasureSpec.getSize(w), context.dp(178f))

    private fun star(x: Float, y: Float, r: Float) = Path().apply {
        for (i in 0 until 10) {
            val a = -PI / 2 + i * PI / 5; val d = if (i % 2 == 0) r else r * 0.45f
            val px = x + (d * cos(a)).toFloat(); val py = y + (d * sin(a)).toFloat()
            if (i == 0) moveTo(px, py) else lineTo(px, py)
        }
        close()
    }

    override fun onDraw(c: Canvas) {
        val u = context.dp(100f) / 100f; val x = width / 2f
        val shield = Path().apply {
            moveTo(x - 58 * u, 10 * u); lineTo(x, 3 * u); lineTo(x + 58 * u, 10 * u); lineTo(x + 58 * u, 78 * u)
            quadTo(x + 50 * u, 116 * u, x, 136 * u); quadTo(x - 50 * u, 116 * u, x - 58 * u, 78 * u); close()
        }
        paint.style = Paint.Style.FILL; paint.color = Color.rgb(Color.red(color) / 4, Color.green(color) / 4, Color.blue(color) / 4); c.drawPath(shield, paint)
        paint.style = Paint.Style.STROKE; paint.strokeWidth = 5 * u; paint.color = color; c.drawPath(shield, paint)
        paint.style = Paint.Style.FILL; paint.textAlign = Paint.Align.CENTER; paint.isFakeBoldText = true; paint.textSize = 20 * u
        c.drawText(s.league, x, 44 * u, paint)
        for (i in 0 until s.of) {
            paint.color = if (i < s.stars) Color.rgb(255, 205, 80) else Color.argb(70, 255, 255, 255)
            c.drawPath(star(x + (i - (s.of - 1) / 2f) * 34 * u, 80 * u, 15 * u), paint)
        }
        val wide = 110 * u; val top = 152 * u
        paint.color = Color.argb(60, 255, 255, 255); c.drawRoundRect(x - wide, top, x + wide, top + 10 * u, 5 * u, 5 * u, paint)
        paint.color = color; c.drawRoundRect(x - wide, top, x - wide + (2 * wide * s.progress.toFloat()).coerceAtLeast(10 * u), top + 10 * u, 5 * u, 5 * u, paint)
    }

    private companion object {
        val COLORS = intArrayOf(
            Color.rgb(214, 140, 84), Color.rgb(196, 206, 220), Color.rgb(255, 200, 70), Color.rgb(110, 226, 214), Color.rgb(120, 176, 255), Color.rgb(206, 140, 255), Color.rgb(255, 120, 110))
    }
}
