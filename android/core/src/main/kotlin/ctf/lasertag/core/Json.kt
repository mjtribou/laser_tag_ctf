package ctf.lasertag.core

/** Reads and writes JSON the way the server's Python does, which includes NaN and Infinity. */
object Json {
    class Bad(message: String) : Exception(message)

    fun parse(text: String): Any? = Reader(text).document()

    @Suppress("UNCHECKED_CAST")
    fun parseObject(text: String): Map<String, Any?> =
        parse(text) as? Map<String, Any?> ?: throw Bad("not an object")

    fun write(value: Any?): String = StringBuilder().also { put(it, value) }.toString()

    private fun put(out: StringBuilder, value: Any?) {
        when (value) {
            null -> out.append("null")
            is Boolean, is Int, is Long -> out.append(value)
            is Number -> value.toDouble().let { out.append(if (it.isFinite()) it.toString() else "null") }
            is String -> quote(out, value)
            is Map<*, *> -> {
                out.append('{')
                var first = true
                for ((k, v) in value) {
                    if (!first) out.append(',')
                    first = false
                    quote(out, k.toString())
                    out.append(':')
                    put(out, v)
                }
                out.append('}')
            }
            is Iterable<*> -> {
                out.append('[')
                var first = true
                for (v in value) {
                    if (!first) out.append(',')
                    first = false
                    put(out, v)
                }
                out.append(']')
            }
            else -> throw IllegalArgumentException("cannot write ${value::class}")
        }
    }

    private fun quote(out: StringBuilder, text: String) {
        out.append('"')
        for (c in text) when {
            c == '"' || c == '\\' -> out.append('\\').append(c)
            c < ' ' || c > '~' -> out.append("\\u").append(c.code.toString(16).padStart(4, '0'))
            else -> out.append(c)
        }
        out.append('"')
    }

    private class Reader(private val text: String) {
        private var at = 0

        fun document(): Any? {
            val value = value(0)
            space()
            if (at != text.length) bad("something after the end")
            return value
        }

        private fun bad(why: String): Nothing = throw Bad("$why at $at")

        private fun space() {
            while (at < text.length && text[at].let { it == ' ' || it == '\n' || it == '\r' || it == '\t' }) at++
        }

        private fun expect(c: Char) {
            if (at >= text.length || text[at] != c) bad("expected '$c'")
            at++
        }

        private fun value(depth: Int): Any? {
            if (depth > 64) bad("too deep")
            space()
            if (at >= text.length) bad("ended early")
            return when (text[at]) {
                '{' -> obj(depth)
                '[' -> list(depth)
                '"' -> string()
                't' -> word("true", true)
                'f' -> word("false", false)
                'n' -> word("null", null)
                'N' -> word("NaN", Double.NaN)
                'I' -> word("Infinity", Double.POSITIVE_INFINITY)
                else -> number()
            }
        }

        private fun word(word: String, value: Any?): Any? {
            if (!text.startsWith(word, at)) bad("unknown word")
            at += word.length
            return value
        }

        private fun obj(depth: Int): Map<String, Any?> {
            val out = LinkedHashMap<String, Any?>()
            expect('{')
            space()
            if (at < text.length && text[at] == '}') { at++; return out }
            while (true) {
                space()
                val key = string()
                space()
                expect(':')
                out[key] = value(depth + 1)
                space()
                if (at < text.length && text[at] == ',') { at++; continue }
                expect('}')
                return out
            }
        }

        private fun list(depth: Int): List<Any?> {
            val out = ArrayList<Any?>()
            expect('[')
            space()
            if (at < text.length && text[at] == ']') { at++; return out }
            while (true) {
                out.add(value(depth + 1))
                space()
                if (at < text.length && text[at] == ',') { at++; continue }
                expect(']')
                return out
            }
        }

        private fun string(): String {
            expect('"')
            val start = at
            while (at < text.length && text[at] != '"' && text[at] != '\\') at++
            if (at < text.length && text[at] == '"') return text.substring(start, at++)
            val out = StringBuilder(text.substring(start, at))
            while (true) {
                if (at >= text.length) bad("string without an end")
                val c = text[at++]
                if (c == '"') return out.toString()
                if (c != '\\') { out.append(c); continue }
                if (at >= text.length) bad("string without an end")
                when (val e = text[at++]) {
                    'n' -> out.append('\n')
                    't' -> out.append('\t')
                    'r' -> out.append('\r')
                    'b' -> out.append('\b')
                    'f' -> out.append('\u000c')
                    'u' -> {
                        if (at + 4 > text.length) bad("short \\u")
                        out.append((text.substring(at, at + 4).toIntOrNull(16) ?: bad("bad \\u")).toChar())
                        at += 4
                    }
                    else -> out.append(e)
                }
            }
        }

        private fun number(): Double {
            if (text.startsWith("-Infinity", at)) { at += 9; return Double.NEGATIVE_INFINITY }
            val start = at
            while (at < text.length && text[at].let { it in '0'..'9' || it == '-' || it == '+' || it == '.' || it == 'e' || it == 'E' }) at++
            return text.substring(start, at).toDoubleOrNull() ?: bad("not a number")
        }
    }
}

// ---------- Taking things out of parsed JSON, whatever shape they turn out to be ----------
@Suppress("UNCHECKED_CAST")
internal fun Any?.asMap(): Map<String, Any?> = this as? Map<String, Any?> ?: emptyMap()
internal fun Any?.asList(): List<Any?> = this as? List<Any?> ?: emptyList()
internal fun Map<String, Any?>.num(key: String, default: Double = 0.0): Double = (this[key] as? Double) ?: default
internal fun Map<String, Any?>.int(key: String, default: Int = 0): Int = (this[key] as? Double)?.toInt() ?: default
internal fun Map<String, Any?>.intOrNull(key: String): Int? = (this[key] as? Double)?.toInt()
internal fun Map<String, Any?>.bool(key: String, default: Boolean = false): Boolean = (this[key] as? Boolean) ?: default
internal fun Map<String, Any?>.text(key: String, default: String = ""): String = (this[key] as? String) ?: default
internal fun Any?.asPoint(): Vec? = (this as? List<*>)?.takeIf { it.size == 3 && it.all { v -> v is Double } }
    ?.let { Vec(it[0] as Double, it[1] as Double, it[2] as Double) }
