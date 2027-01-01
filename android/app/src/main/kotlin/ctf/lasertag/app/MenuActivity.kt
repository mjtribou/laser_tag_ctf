package ctf.lasertag.app

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.media.AudioManager
import android.os.Build
import android.os.Bundle
import android.text.InputFilter
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowInsets
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import ctf.lasertag.core.FoundServer
import ctf.lasertag.core.ServerFinder

/** Where to play and under which name. */
class MenuActivity : Activity() {
    private lateinit var settings: Settings
    private lateinit var host: EditText
    private lateinit var port: EditText
    private lateinit var name: EditText
    private lateinit var code: EditText
    private lateinit var list: LinearLayout
    private var finder: ServerFinder? = null
    private var found: List<FoundServer>? = null  // null while nobody has had time to answer
    private var chosen = false  // by hand, so leave it alone

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        settings = Settings(this)
        volumeControlStream = AudioManager.STREAM_MUSIC

        host = field("Server address", settings.host, InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
        port = field("Port", settings.port.toString(), InputType.TYPE_CLASS_NUMBER)
        name = field("Your name", settings.name, InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS or InputType.TYPE_TEXT_FLAG_CAP_WORDS)
        name.filters = arrayOf(InputFilter.LengthFilter(32))
        code = field("Join code", settings.code, InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS)
        code.hint = "If it asks for one"
        code.filters = arrayOf(InputFilter.LengthFilter(64))
        code.imeOptions = EditorInfo.IME_ACTION_DONE or EditorInfo.IME_FLAG_NO_FULLSCREEN

        list = column()
        val where = LinearLayout(this).apply {
            addView(column(label("Server address"), host), LinearLayout.LayoutParams(0, WRAP_CONTENT, 3f))
            addView(column(label("Port"), port), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginStart = dp(12f) })
        }
        val who = LinearLayout(this).apply {
            addView(column(label("Your name"), name), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(column(label("Join code"), code), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginStart = dp(12f) })
        }
        val start = LinearLayout(this).apply {
            addView(button("Play", Color.rgb(38, 100, 220)) { play(false) }.apply { id = R.id.play }, LinearLayout.LayoutParams(0, WRAP_CONTENT, 3f))
            addView(button("Watch", Color.rgb(58, 56, 96)) { play(true) }.apply { id = R.id.watch }, LinearLayout.LayoutParams(0, WRAP_CONTENT, 2f).apply { marginStart = dp(12f) })
        }
        val join = column(
            label("LASER TAG", 28f, Color.WHITE),
            button("Ladder: play against robots", Color.rgb(150, 92, 12)) { climb() }.apply { id = R.id.ladder },
            button("Your robot", Color.rgb(58, 56, 96)) { keepName(); startActivity(Intent(this, RobotActivity::class.java)) }.apply { id = R.id.robot },
            label("Servers"), list,
            who, start,
            label("Or fill in where to play"), where,
        )
        val choices = column(
            label("Settings", 18f, Color.WHITE), *playSettings(settings).toTypedArray(),
            slider("Graphics", 0, 2, settings.quality, { Settings.QUALITIES[it] }) { settings.quality = it },
            button("Share log", Color.rgb(40, 39, 66)) { shareLog() }.apply { id = R.id.share; textSize = 14f },
        )
        val both = LinearLayout(this).apply {
            setPadding(dp(24f), dp(12f), dp(24f), dp(16f))
            addView(join, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(choices, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginStart = dp(36f) })
        }
        val scroll = ScrollView(this).apply { isFillViewport = true; addView(both) }
        scroll.setOnApplyWindowInsetsListener { v, insets -> keepClear(v, insets); insets }
        setContentView(LinearLayout(this).apply { gravity = Gravity.CENTER; addView(scroll, LinearLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT)) })
    }

    override fun onResume() {
        super.onResume()
        Speaker.of(this).run { playMusic("menu"); resume() }
        found = null
        showServers()
        finder = ServerFinder(settings.servers, { servers -> runOnUiThread { if (servers.isNotEmpty() || found != null) { found = servers; chooseOnlyOne(); showServers() } } }).also { it.start() }
        list.postDelayed(noneYet, 4000)
    }

    override fun onPause() {
        finder?.stop()
        finder = null
        list.removeCallbacks(noneYet)
        Speaker.of(this).pause()
        super.onPause()
    }

    // ---------- The list of servers ----------
    private val noneYet = Runnable { if (found == null) { found = emptyList(); showServers() } }

    private fun isChosen(s: FoundServer) = host.text.toString().trim().equals(s.host, ignoreCase = true) && port.text.toString() == s.port.toString()

    private fun choose(s: FoundServer) {
        host.setText(s.host)
        port.setText(s.port.toString())
        host.error = null
    }

    /** With a single server around, and none where we would go otherwise, there is nothing to choose. */
    private fun chooseOnlyOne() {
        val only = found?.singleOrNull() ?: return
        if (!chosen && !host.hasFocus() && !isChosen(only)) choose(only)
    }

    private fun showServers() {
        list.removeAllViews()
        val servers = found
        if (servers.isNullOrEmpty()) {
            list.addView(label(if (servers == null) "Looking for servers…" else "None found on this network", 15f, Color.GRAY).apply { setPadding(0, dp(6f), 0, dp(6f)) })
            return
        }
        for (s in servers) {
            val row = button("${s.name}   ${s.about}", if (isChosen(s)) Color.rgb(34, 66, 130) else Color.rgb(40, 39, 66)) { chosen = true; choose(s); showServers() }
            row.apply { textSize = 15f; gravity = Gravity.START or Gravity.CENTER_VERTICAL; isSelected = isChosen(s); minHeight = dp(44f); minimumHeight = dp(44f); maxLines = 1 }
            list.addView(row, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(6f) })
        }
    }

    @Suppress("DEPRECATION")
    private fun keepClear(v: View, insets: WindowInsets) {
        var left = insets.systemWindowInsetLeft; var right = insets.systemWindowInsetRight
        if (Build.VERSION.SDK_INT >= 28) insets.displayCutout?.let { left = maxOf(left, it.safeInsetLeft); right = maxOf(right, it.safeInsetRight) }
        v.setPadding(left, insets.systemWindowInsetTop, right, insets.systemWindowInsetBottom)
    }

    private fun field(hint: String, value: String, type: Int) = EditText(this).apply {
        this.hint = hint
        contentDescription = hint
        inputType = type
        isSingleLine = true
        setText(value)
        setTextColor(Color.WHITE)
        setHintTextColor(Color.GRAY)
        imeOptions = EditorInfo.IME_ACTION_NEXT or EditorInfo.IME_FLAG_NO_FULLSCREEN
    }

    /** Lets the player send the app's notes to someone, to find out what went wrong. */
    private fun shareLog() {
        // Android refuses to pass on much more than this.
        val send = Intent(Intent.ACTION_SEND).setType("text/plain")
            .putExtra(Intent.EXTRA_SUBJECT, "Laser tag log").putExtra(Intent.EXTRA_TEXT, notes(this).read(100_000))
        startActivity(Intent.createChooser(send, "Share log"))
    }

    private fun keepName() { settings.name = name.text.toString().trim().ifEmpty { "Player" } }

    private fun climb() {
        val typed = host.text.toString().trim()
        if (typed.isNotEmpty()) settings.host = Settings.split(typed, settings.port).first
        if (settings.ladder.first.isEmpty()) { host.error = "The address of the computer that runs the game"; return }
        startActivity(Intent(this, LadderActivity::class.java))
    }

    private fun play(watch: Boolean) {
        val given = port.text.toString().toIntOrNull()?.takeIf { it in 1..65535 }
        if (given == null) { port.error = "A number from 1 to 65535"; return }
        val (address, number) = Settings.split(host.text.toString(), given)
        if (address.isEmpty()) { host.error = "The address of the computer that runs the game"; return }
        settings.host = address
        settings.port = number
        settings.code = code.text.toString().trim()
        settings.joining()
        keepName()
        host.setText(address)
        port.setText(number.toString())
        startActivity(Intent(this, PlayActivity::class.java).putExtra(PlayActivity.WATCH, watch))
    }
}
