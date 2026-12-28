package ctf.lasertag.core

import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.Future

/** The app's own notes on how things went, to find out later what was wrong. The oldest are dropped. */
class Notes(private val file: File, private val most: Int = 200_000) {
    private val writer = Executors.newSingleThreadExecutor { Thread(it, "notes").apply { isDaemon = true } }
    private val time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.ROOT)

    /** Notes something down, without waiting for the file. Must not say where a server is. */
    fun add(text: String): Future<*> {
        val at = System.currentTimeMillis()
        return writer.submit {
            try {
                file.appendText("${time.format(Date(at))} ${text.replace('\n', ' ').take(500)}\n")
                if (file.length() > most) file.writeText(newest(3 * most / 4))
            } catch (_: IOException) {
                // Better no notes than no game.
            }
        }
    }

    /** Returns the newest notes, up to about [size] letters. */
    fun read(size: Int = most): String = writer.submit<String> { newest(size) }.get()

    private fun newest(size: Int): String {
        val all = try { file.readText() } catch (_: IOException) { "" }
        return if (all.length <= size) all else all.takeLast(size).substringAfter('\n')
    }
}
