import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
    id("org.openapi.generator")
}

android {
    namespace = "com.example.courseassistant"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.courseassistant"
        // java.time в сгенерированном клиенте требует API 26 без десугаринга.
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        // Адрес сервера меняется без правки кода: gradle assembleDebug -PSERVER_URL=http://1.2.3.4
        val serverUrl = (findProperty("SERVER_URL") as String?) ?: "http://157.22.189.108"
        buildConfigField("String", "SERVER_URL", "\"${serverUrl.trimEnd('/')}\"")
    }

    buildToolsVersion = "35.0.0"

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    sourceSets {
        // В сборку идут только источники сгенерированного клиента; свой build.gradle
        // генератор тоже пишет, но он не используется.
        getByName("main") {
            kotlin.srcDir(layout.buildDirectory.dir("generated/openapi/src/main/kotlin"))
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.09.03")
    implementation(composeBom)
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-compose:1.9.2")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.6")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.6")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    // Зависимости сгенерированного клиента (library jvm-okhttp4 + kotlinx-serialization).
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.6.3")
    debugImplementation("androidx.compose.ui:ui-tooling")
    testImplementation("junit:junit:4.13.2")
}

openApiGenerate {
    generatorName.set("kotlin")
    inputSpec.set(rootProject.file("../../openapi/openapi.yaml").path)
    outputDir.set(layout.buildDirectory.dir("generated/openapi").get().asFile.path)
    packageName.set("com.example.courseassistant.api")
    apiPackage.set("com.example.courseassistant.api.apis")
    modelPackage.set("com.example.courseassistant.api.models")
    library.set("jvm-okhttp4")
    configOptions.set(
        mapOf(
            "sourceFolder" to "src/main/kotlin",
            "serializationLibrary" to "kotlinx_serialization",
            "enumPropertyNaming" to "original",
        ),
    )
    globalProperties.set(
        mapOf(
            "modelTests" to "false",
            "apiTests" to "false",
            "modelDocs" to "false",
            "apiDocs" to "false",
        ),
    )
}

// Клиент должен быть перегенерирован до компиляции Kotlin — иначе изменения контракта
// доехали бы в приложение только со второго запуска. Задачи Android регистрируются позже
// разбора сценария, поэтому настраиваем их по типу, а не по имени.
tasks.withType<org.jetbrains.kotlin.gradle.tasks.KotlinCompile>().configureEach {
    dependsOn("openApiGenerate")
}

// Адрес бэкенда для тестов клиента передаётся в тестовую JVM: gradle test -Dw7t1.baseUrl=http://…
tasks.withType<Test>().configureEach {
    systemProperty("w7t1.baseUrl", System.getProperty("w7t1.baseUrl") ?: "http://127.0.0.1:8080")
}
