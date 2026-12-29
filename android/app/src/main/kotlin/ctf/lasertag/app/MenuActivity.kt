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

/** Where to play and under which name. */
class MenuActivity : Activity() {
    private lateinit var settings: Settings
    private lateinit var host: EditText
    private lateinit var port: EditText
    private lateinit var name: EditText
    private lateinit var code: EditText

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
            label("LASER TAG", 28f, Color.WHITE), label("Capture the flag", 14f),
            where, who,
            start,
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
    }

    override fun onPause() {
        Speaker.of(this).pause()
        super.onPause()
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

    private fun play(watch: Boolean) {
        val given = port.text.toString().toIntOrNull()?.takeIf { it in 1..65535 }
        if (given == null) { port.error = "A number from 1 to 65535"; return }
        val (address, number) = Settings.split(host.text.toString(), given)
        if (address.isEmpty()) { host.error = "The address of the computer that runs the game"; return }
        settings.host = address
        settings.port = number
        settings.code = code.text.toString().trim()
        settings.name = name.text.toString().trim().ifEmpty { "Player" }
        host.setText(address)
        port.setText(number.toString())
        startActivity(Intent(this, PlayActivity::class.java).putExtra(PlayActivity.WATCH, watch))
    }
}
