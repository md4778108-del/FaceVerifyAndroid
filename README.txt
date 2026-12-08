Face Verify (Android) - open this folder in Android Studio.

1. Copy mobilefacenet.tflite into app/src/main/assets/
2. Let Gradle sync (needs internet once)
3. Build > Build Bundle(s) / APK(s) > Build APK(s)
   APK: app/build/outputs/apk/debug/app-debug.apk
4. Test with several people and adjust THRESHOLD in MainActivity.kt

Build on GitHub instead of your PC:
1. Create a private GitHub repository and upload everything in this folder
   (including the hidden .github folder) plus app/src/main/assets/mobilefacenet.tflite
2. Open the Actions tab > "Build APK" > Run workflow
3. When it finishes, download "face-verify-apk" from the run page and unzip it
