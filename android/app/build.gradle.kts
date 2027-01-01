import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val gameRoot = (findProperty("laserTag.game") as String?)?.let { file(it) } ?: rootDir.parentFile

// Your own server can be filled in for you: put laserTag.server=ADDRESS in local.properties.
val local = Properties().apply {
    rootProject.file("local.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}
// If it has moved, laserTag.formerServer=OLD_ADDRESS,OTHER_NAME_FOR_IT moves those along who never chose another.
fun address(name: String) = ((findProperty(name) as String?) ?: local.getProperty(name) ?: "").replace(Regex("[^\\w.:,-]"), "")

// The arenas, models and textures come straight from the game, so that they are never out of step with it.
abstract class CopyGameFiles : DefaultTask() {
    @get:InputFiles @get:PathSensitive(PathSensitivity.RELATIVE) abstract val files: ConfigurableFileCollection
    @get:Internal abstract val root: DirectoryProperty
    @get:OutputDirectory abstract val output: DirectoryProperty
    @get:Inject abstract val system: FileSystemOperations

    @TaskAction fun run() {
        system.sync {
            from(root) {
                include("configs/maps/*.json", "configs/themes.json", "configs/defaults.json", "configs/noises.json")
                include("sounds/*")
                include("models/robot_textured.glb", "models/hats.glb", "models/flag.glb", "models/grenade.glb", "models/blasters.glb")
                include("models/textures/*.jpg", "models/textures/*.png")
            }
            into(output)
        }
    }
}
val copyGameFiles by tasks.registering(CopyGameFiles::class) {
    root.set(gameRoot)
    files.from(gameRoot.resolve("configs"), gameRoot.resolve("models"), gameRoot.resolve("sounds"))
}

android {
    namespace = "ctf.lasertag.app"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "ctf.lasertag.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 24
        versionName = "2.13"
        buildConfigField("String", "SERVER", "\"${address("laserTag.server")}\"")
        buildConfigField("String", "CODE", "\"${address("laserTag.code")}\"")
        buildConfigField("String", "FORMER_SERVER", "\"${address("laserTag.formerServer")}\"")
    }
    buildFeatures { buildConfig = true }
    buildTypes {
        release {
            isMinifyEnabled = false
            // For your own phone, not for a shop, so the key that this computer made for itself will do.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += listOf("glb", "ogg") }
    lint { abortOnError = true }
}

androidComponents {
    onVariants { it.sources.assets?.addGeneratedSourceDirectory(copyGameFiles, CopyGameFiles::output) }
}

dependencies { implementation(project(":core")) }
