plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.eiqaz.tts"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.eiqaz.tts"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    packaging {
        // مكتبات .so تُستخرج من الـAAR مباشرة (الأسرع على الجهاز)
        jniLibs {
            useLegacyPackaging = false
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    androidResources {
        // نماذج ONNX بلا ضغط داخل الـAPK — نسخ أول تشغيل أسرع بكثير
        noCompress += "onnx"
    }
}

dependencies {
    // نفس إصدار JVM الذي اشتُقّت عليه اختبارات التكافؤ (android artifact لا
    // يملك 1.20.1 — أقرب مطابقة لمتطلب الحزمة onnxruntime==1.20.1)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
