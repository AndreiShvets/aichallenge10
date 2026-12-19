plugins {
    id("com.android.application") version "8.7.3" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.0.21" apply false
    id("org.jetbrains.kotlin.plugin.serialization") version "2.0.21" apply false
    // Клиент API генерируется из контракта — тот же openapi/openapi.yaml, что и для веба.
    id("org.openapi.generator") version "7.10.0" apply false
}
