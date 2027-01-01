package ctf.lasertag.app

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView

// Small helpers for building the menus.

fun Context.dp(v: Float): Int = (v * resources.displayMetrics.density + 0.5f).toInt()

fun Context.label(text: String, size: Float = 14f, color: Int = Color.LTGRAY) = TextView(this).apply {
    this.text = text
    textSize = size
    setTextColor(color)
}

fun Context.button(text: String, color: Int, press: () -> Unit) = Button(this).apply {
    this.text = text
    isAllCaps = false
    textSize = 17f
    setTextColor(Color.WHITE)
    background = GradientDrawable().apply { cornerRadius = dp(8f).toFloat(); setColor(color) }
    setPadding(dp(20f), dp(10f), dp(20f), dp(10f))
    setOnClickListener { press() }
}

fun Context.column(vararg views: View) = LinearLayout(this).apply {
    orientation = LinearLayout.VERTICAL
    for (v in views) addView(v, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(6f) })
}

fun Context.tick(text: String, on: Boolean, change: (Boolean) -> Unit) = CheckBox(this).apply {
    this.text = text
    isChecked = on
    setTextColor(Color.WHITE)
    buttonTintList = ColorStateList.valueOf(BLUE_LIGHT)
    setOnCheckedChangeListener { _, now -> change(now) }
}

/** A slider with what it is for and its value beside it. */
fun Context.slider(name: String, low: Int, high: Int, value: Int, words: (Int) -> String, change: (Int) -> Unit): View {
    val text = label("$name: ${words(value)}")
    val bar = SeekBar(this).apply {
        max = high - low
        progress = value - low
        contentDescription = name
        setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(bar: SeekBar, now: Int, byHand: Boolean) {
                text.text = "$name: ${words(now + low)}"
                if (byHand) change(now + low)
            }
            override fun onStartTrackingTouch(bar: SeekBar) {}
            override fun onStopTrackingTouch(bar: SeekBar) {}
        })
    }
    return LinearLayout(this).apply {
        gravity = Gravity.CENTER_VERTICAL
        addView(text, LinearLayout.LayoutParams(dp(160f), WRAP_CONTENT))
        addView(bar, LinearLayout.LayoutParams(0, dp(36f), 1f))
    }
}

/** The settings for sound. They work at once. */
private fun Context.soundSettings(s: Settings): List<View> {
    val speaker = Speaker.of(this)
    val sliders = listOf(
        slider("Effects", 0, 100, s.effectsVolume, { "$it" }) { s.effectsVolume = it; speaker.settingsChanged() },
        slider("Music", 0, 100, s.musicVolume, { "$it" }) { s.musicVolume = it; speaker.settingsChanged() },
        slider("Made for", 0, 2, s.listenWith, { Settings.LISTEN_WITH[it] }) { s.listenWith = it; speaker.settingsChanged() },
    )
    fun see() { for (v in sliders) v.alpha = if (s.sound) 1f else 0.4f }
    see()
    return listOf(tick("Sound", s.sound) { s.sound = it; see(); speaker.settingsChanged() }) + sliders
}

/** The settings that can be changed both before and during a game. */
fun Context.playSettings(s: Settings): List<View> {
    val left = tick("Second fire button on the left", s.leftFire) { s.leftFire = it }
    fun usable(v: View, on: Boolean) { v.isEnabled = on; v.alpha = if (on) 1f else 0.4f }
    val show = tick("Show fire buttons", s.showFire) { s.showFire = it; usable(left, s.fireButtons) }
    fun see() { usable(show, s.tapFire); usable(left, s.fireButtons) }
    see()
    val reach = slider("Map shows", 10, 60, s.mapReach, { "$it m" }) { s.mapReach = it }
    usable(reach, s.miniMap == 1)
    return listOf(
        slider("Turning speed", 0, 100, s.sensitivity, { "$it" }) { s.sensitivity = it },
        slider("Field of view", 70, 115, s.fieldOfView, { "$it°" }) { s.fieldOfView = it },
        tick("Swap up and down", s.invertPitch) { s.invertPitch = it },
        tick("Tap to fire", s.tapFire) { s.tapFire = it; see() },
        show,
        left,
        slider("Mini map", 0, 1, s.miniMap, { Settings.MINI_MAPS[it] }) { s.miniMap = it; usable(reach, it == 1) },
        reach,
        tick("Commander hints", s.hints) { s.hints = it },
        tick("Mark enemies that teammates see", s.enemyMarks) { s.enemyMarks = it },
        tick("Vibrate", s.vibrate) { s.vibrate = it },
        tick("Show ratings (MMR) of players and robots", s.showRatings) { s.showRatings = it },
        tick("Show frame rate and ping", s.showRate) { s.showRate = it },
    ) + soundSettings(s)
}

val RED_LIGHT = Color.rgb(255, 92, 70)
val BLUE_LIGHT = Color.rgb(92, 155, 255)
