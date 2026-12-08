package com.example.faceverify

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Rect
import android.net.Uri
import android.os.Bundle
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import com.example.faceverify.databinding.ActivityMainBinding
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.concurrent.Executors
import kotlin.math.sqrt

private const val MODEL_FILE = "mobilefacenet.tflite"
private const val INPUT_SIZE = 112
private const val THRESHOLD = 0.60f   // cosine similarity needed for MATCH (higher = stricter)
private const val BLINKS_NEEDED = 2

class MainActivity : AppCompatActivity() {

    private lateinit var b: ActivityMainBinding
    private var interpreter: Interpreter? = null
    private var embeddingSize = 192
    private val executor = Executors.newSingleThreadExecutor()

    private val detector by lazy {
        FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .build()
        )
    }

    private var refEmbedding: FloatArray? = null
    private var blinks = 0
    private var eyeClosed = false
    private var finished = true

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            uri?.let { loadId(it) }
        }

    private val askCamera =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else status("Camera permission is required.")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityMainBinding.inflate(layoutInflater)
        setContentView(b.root)

        try {
            val fd = assets.openFd(MODEL_FILE)
            val buffer = FileInputStream(fd.fileDescriptor).channel
                .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            interpreter = Interpreter(buffer).also {
                embeddingSize = it.getOutputTensor(0).shape().last()
            }
        } catch (e: Exception) {
            status("Model missing: put $MODEL_FILE in app/src/main/assets/ and rebuild.")
            b.btnId.isEnabled = false
        }

        b.btnId.setOnClickListener { pickImage.launch("image/*") }
        b.btnCamera.setOnClickListener {
            val ok = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
            if (ok) startCamera() else askCamera.launch(Manifest.permission.CAMERA)
        }
    }

    // ---------- ID photo ----------

    private fun loadId(uri: Uri) {
        val bmp = readBitmap(uri)
        if (bmp == null) {
            status("Could not open that photo.")
            return
        }
        detector.process(InputImage.fromBitmap(bmp, 0))
            .addOnSuccessListener { faces ->
                if (faces.size != 1) {
                    status("ID photo must contain exactly one clear face.")
                    return@addOnSuccessListener
                }
                refEmbedding = embed(cropFace(bmp, faces[0].boundingBox))
                b.idImage.setImageBitmap(bmp)
                b.btnCamera.isEnabled = true
                status("ID loaded. Tap 'Start camera check'.")
            }
            .addOnFailureListener { status("Face detection failed on the ID photo.") }
    }

    private fun readBitmap(uri: Uri): Bitmap? {
        val opts = BitmapFactory.Options().apply { inSampleSize = 2 }
        val raw = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: return null
        val orientation = contentResolver.openInputStream(uri)?.use {
            ExifInterface(it).getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
            )
        } ?: ExifInterface.ORIENTATION_NORMAL
        val degrees = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        return rotate(raw, degrees)
    }

    // ---------- Camera + liveness ----------

    private fun startCamera() {
        blinks = 0
        eyeClosed = false
        finished = false
        status("Look at the camera and blink twice.")

        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build()
                .also { it.setSurfaceProvider(b.preview.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            analysis.setAnalyzer(executor) { analyze(it) }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    @androidx.annotation.OptIn(ExperimentalGetImage::class)
    private fun analyze(proxy: ImageProxy) {
        val media = proxy.image
        if (media == null || finished) {
            proxy.close()
            return
        }
        val input = InputImage.fromMediaImage(media, proxy.imageInfo.rotationDegrees)
        detector.process(input)
            .addOnSuccessListener { faces ->
                if (!finished && faces.size == 1) handleFace(faces[0], proxy)
            }
            .addOnCompleteListener { proxy.close() }
    }

    private fun handleFace(face: Face, proxy: ImageProxy) {
        val left = face.leftEyeOpenProbability ?: return
        val right = face.rightEyeOpenProbability ?: return
        val open = (left + right) / 2f

        if (open < 0.3f) {
            eyeClosed = true
        } else if (open > 0.6f && eyeClosed) {
            eyeClosed = false
            blinks++
            status("Blinks detected: $blinks/$BLINKS_NEEDED")
        }

        if (blinks >= BLINKS_NEEDED && open > 0.6f) {
            finished = true
            val ref = refEmbedding ?: return
            val frame = rotate(proxy.toBitmap(), proxy.imageInfo.rotationDegrees.toFloat())
            val live = embed(cropFace(frame, face.boundingBox))
            val score = ref.indices.sumOf { (ref[it] * live[it]).toDouble() }.toFloat()
            val verdict = if (score >= THRESHOLD) "MATCH" else "NO MATCH"
            status("$verdict  (similarity %.2f, needs %.2f)".format(score, THRESHOLD))
            ProcessCameraProvider.getInstance(this).get().unbindAll()
        }
    }

    // ---------- Face embedding ----------

    private fun embed(face: Bitmap): FloatArray {
        val scaled = Bitmap.createScaledBitmap(face, INPUT_SIZE, INPUT_SIZE, true)
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        scaled.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        val input = ByteBuffer.allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3)
            .order(ByteOrder.nativeOrder())
        for (p in pixels) {
            input.putFloat((((p shr 16) and 0xFF) - 127.5f) / 128f)
            input.putFloat((((p shr 8) and 0xFF) - 127.5f) / 128f)
            input.putFloat(((p and 0xFF) - 127.5f) / 128f)
        }
        val out = Array(1) { FloatArray(embeddingSize) }
        interpreter?.run(input, out)

        val v = out[0]
        val norm = sqrt(v.sumOf { (it * it).toDouble() }).toFloat().coerceAtLeast(1e-6f)
        return FloatArray(v.size) { v[it] / norm }
    }

    private fun cropFace(src: Bitmap, box: Rect): Bitmap {
        val mx = (box.width() * 0.1f).toInt()
        val my = (box.height() * 0.1f).toInt()
        val l = (box.left - mx).coerceAtLeast(0)
        val t = (box.top - my).coerceAtLeast(0)
        val r = (box.right + mx).coerceAtMost(src.width)
        val bt = (box.bottom + my).coerceAtMost(src.height)
        return Bitmap.createBitmap(src, l, t, (r - l).coerceAtLeast(1), (bt - t).coerceAtLeast(1))
    }

    private fun rotate(src: Bitmap, degrees: Float): Bitmap {
        if (degrees == 0f) return src
        val m = Matrix().apply { postRotate(degrees) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    private fun status(msg: String) = runOnUiThread { b.status.text = msg }

    override fun onDestroy() {
        super.onDestroy()
        interpreter?.close()
        executor.shutdown()
    }
}
