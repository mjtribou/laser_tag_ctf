package ctf.lasertag.core

import java.io.IOException
import java.io.InputStream
import java.util.zip.DataFormatException
import java.util.zip.Inflater

/**
 * Reads lines from a server that packs them into one zlib stream, flushed after every line.
 *
 * Hands over a line as soon as it is there. The readers in java.io do not: they wait for more
 * to unpack first, and so are always one update behind. Servers that do not pack are read too.
 */
class PackedLines(private val from: InputStream) {
    private val unzip = Inflater()
    private var packed: Boolean? = null  // not known before the first byte
    private val raw = ByteArray(16384)
    private var data = ByteArray(65536)  // unpacked but not handed over yet, from start to end
    private var start = 0
    private var end = 0
    private var looked = 0  // no line ends before here

    val isPacked get() = packed == true

    /** Returns the next line, or null at the end of the stream. */
    fun readLine(): String? {
        while (true) {
            while (looked < end) {
                if (data[looked++] != '\n'.code.toByte()) continue
                return String(data, start, looked - 1 - start, Charsets.UTF_8).also { start = looked }
            }
            if (!more()) return null
        }
    }

    private fun more(): Boolean {
        makeRoom()
        if (packed == true) {
            if (unpack()) return true
            if (unzip.finished()) return false
        }
        val count = from.read(raw)
        if (count < 0) return false
        // Every zlib stream begins with an 8 in the lower half of its first byte, and no message does.
        if (packed == null && count > 0) packed = raw[0].toInt() and 15 == 8
        if (packed != true) {
            raw.copyInto(data, end, 0, count)
            end += count
        } else {
            unzip.setInput(raw, 0, count)
            unpack()
        }
        return true
    }

    private fun unpack(): Boolean {
        val count = try {
            unzip.inflate(data, end, data.size - end)
        } catch (e: DataFormatException) {
            throw IOException("The connection was garbled")
        }
        end += count
        return count > 0
    }

    private fun makeRoom() {
        if (data.size - end >= raw.size) return
        if (start == 0 && data.size > LONGEST) throw IOException("The server sent too much at once")
        val into = if (end - start > data.size / 2) ByteArray(2 * data.size) else data
        data.copyInto(into, 0, start, end)
        data = into
        end -= start; looked -= start; start = 0
    }

    /** Frees what the unpacking needs outside of the usual memory. */
    fun close() = unzip.end()

    private companion object { const val LONGEST = 8_000_000 }
}
