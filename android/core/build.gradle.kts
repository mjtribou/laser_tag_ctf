// The game's rules, networking and prediction. No Android in here, so it can be tested on a computer.
plugins {
    id("org.jetbrains.kotlin.jvm")
}

kotlin { jvmToolchain(17) }

dependencies { testImplementation("junit:junit:4.13.2") }

val gameRoot = (findProperty("laserTag.game") as String?)?.let { file(it) } ?: rootDir.parentFile
val python = (findProperty("laserTag.python") as String?) ?: "python3"
val expected = layout.buildDirectory.dir("expected")

// What the game's own Python code does, for the tests to compare with.
val askPython by tasks.registering(Exec::class) {
    val script = rootDir.resolve("tools/what_python_does.py")
    inputs.files(script, fileTree(gameRoot) { include("game/**/*.py", "configs/**/*.json") })
    outputs.dir(expected)
    commandLine(python, script.path, gameRoot.path, expected.get().asFile.path)
}

tasks.test {
    dependsOn(askPython)
    inputs.dir(expected)  // or the tests would be skipped after a change to the game
    inputs.dir(gameRoot.resolve("configs"))
    systemProperty("expected", expected.get().asFile.path)
    systemProperty("game", gameRoot.path)
    testLogging { events("passed", "failed", "skipped"); showStandardStreams = true }
}

// Plays on a real server without a screen: gradlew :core:headless --args="HOST PORT SECONDS"
tasks.register<JavaExec>("headless") {
    classpath = sourceSets.test.get().runtimeClasspath
    mainClass.set("ctf.lasertag.core.HeadlessKt")
    systemProperty("game", gameRoot.path)
}
