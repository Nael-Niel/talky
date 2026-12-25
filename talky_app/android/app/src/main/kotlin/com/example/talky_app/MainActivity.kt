package com.example.talky_app

import android.content.Context
import android.graphics.Bitmap
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import io.flutter.FlutterInjector
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Executors

class MainActivity : FlutterActivity() {
    private val lightSensorChannel = "talky/light_sensor"
    private val visionChannel = "talky/vision"
    private val handModelAssetPath = "assets/model/hand_landmarker.task"
    private val poseModelAssetPath = "assets/model/pose_landmarker_lite.task"

    private var sensorManager: SensorManager? = null
    private var lightListener: SensorEventListener? = null

    private val mainHandler = Handler(Looper.getMainLooper())
    private val visionExecutor = Executors.newSingleThreadExecutor()

    @Volatile
    private var handLandmarker: HandLandmarker? = null

    @Volatile
    private var poseLandmarker: PoseLandmarker? = null

    private var currentNumHands: Int = 2
    private var lastHandTsMs: Long = 0L
    private var lastPoseTsMs: Long = 0L

    private var pixelBuf: IntArray = IntArray(0)
    private var reusableBitmap: Bitmap? = null
    private var bitmapW: Int = 0
    private var bitmapH: Int = 0

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, lightSensorChannel)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    val manager = getSystemService(Context.SENSOR_SERVICE) as? SensorManager
                    val lightSensor = manager?.getDefaultSensor(Sensor.TYPE_LIGHT)
                    if (manager == null || lightSensor == null) {
                        events?.error(
                            "UNAVAILABLE",
                            "Sensor cahaya (lux) tidak tersedia di perangkat ini",
                            null
                        )
                        return
                    }

                    unregisterLightSensor()
                    sensorManager = manager
                    val listener = object : SensorEventListener {
                        override fun onSensorChanged(event: SensorEvent?) {
                            val lux = event?.values?.firstOrNull()?.toDouble()
                            if (lux != null) {
                                events?.success(lux)
                            }
                        }

                        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
                            // Tidak diperlukan untuk pembacaan lux sederhana.
                        }
                    }
                    lightListener = listener
                    manager.registerListener(listener, lightSensor, SensorManager.SENSOR_DELAY_UI)
                }

                override fun onCancel(arguments: Any?) {
                    unregisterLightSensor()
                }
            })

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, visionChannel)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "init" -> {
                        val numHands = (call.argument<Int>("numHands") ?: 2).coerceIn(1, 2)
                        val loader = FlutterInjector.instance().flutterLoader()
                        val handAssetKey = loader.getLookupKeyForAsset(handModelAssetPath)
                        val poseAssetKey = loader.getLookupKeyForAsset(poseModelAssetPath)
                        visionExecutor.execute {
                            try {
                                initVision(numHands, handAssetKey, poseAssetKey)
                                mainHandler.post { result.success(true) }
                            } catch (e: Exception) {
                                mainHandler.post {
                                    result.error(
                                        "VISION_INIT_FAILED",
                                        e.message ?: "Gagal inisialisasi MediaPipe Vision",
                                        null
                                    )
                                }
                            }
                        }
                    }

                    "detectFrame" -> {
                        val yBytes = call.argument<ByteArray>("yBytes")
                        val uBytes = call.argument<ByteArray>("uBytes")
                        val vBytes = call.argument<ByteArray>("vBytes")
                        val width = call.argument<Int>("width")
                        val height = call.argument<Int>("height")
                        val yRowStride = call.argument<Int>("yRowStride")
                        val uvRowStride = call.argument<Int>("uvRowStride")
                        val uvPixelStride = call.argument<Int>("uvPixelStride")
                        val rotation = call.argument<Int>("rotation") ?: 0
                        val runPose = call.argument<Boolean>("runPose") ?: false

                        if (yBytes == null || uBytes == null || vBytes == null ||
                            width == null || height == null ||
                            yRowStride == null || uvRowStride == null || uvPixelStride == null
                        ) {
                            result.success(null)
                            return@setMethodCallHandler
                        }

                        visionExecutor.execute {
                            val hLandmarker = handLandmarker
                            if (hLandmarker == null) {
                                mainHandler.post { result.success(null) }
                                return@execute
                            }
                            try {
                                val out = detectFrameInternal(
                                    hLandmarker = hLandmarker,
                                    pLandmarker = poseLandmarker,
                                    yBytes = yBytes,
                                    uBytes = uBytes,
                                    vBytes = vBytes,
                                    width = width,
                                    height = height,
                                    yRowStride = yRowStride,
                                    uvRowStride = uvRowStride,
                                    uvPixelStride = uvPixelStride,
                                    rotation = rotation,
                                    runPose = runPose
                                )
                                mainHandler.post { result.success(out) }
                            } catch (_: Exception) {
                                mainHandler.post { result.success(null) }
                            }
                        }
                    }

                    "resetSession" -> {
                        val numHands = (call.argument<Int>("numHands") ?: currentNumHands).coerceIn(1, 2)
                        val loader = FlutterInjector.instance().flutterLoader()
                        val handAssetKey = loader.getLookupKeyForAsset(handModelAssetPath)
                        val poseAssetKey = loader.getLookupKeyForAsset(poseModelAssetPath)
                        visionExecutor.execute {
                            try {
                                closeVisionResources(recycleBitmap = false)
                                initVision(numHands, handAssetKey, poseAssetKey)
                                mainHandler.post { result.success(true) }
                            } catch (_: Exception) {
                                mainHandler.post { result.success(false) }
                            }
                        }
                    }

                    "close" -> {
                        visionExecutor.execute {
                            closeVisionResources(recycleBitmap = true)
                            mainHandler.post { result.success(null) }
                        }
                    }

                    else -> result.notImplemented()
                }
            }
    }

    private fun initVision(numHands: Int, handAssetKey: String, poseAssetKey: String) {
        if (handLandmarker != null && currentNumHands != numHands) {
            try {
                handLandmarker?.close()
            } catch (_: Exception) {
            }
            handLandmarker = null
        }
        currentNumHands = numHands
        if (handLandmarker == null) {
            handLandmarker = createHandLandmarker(handAssetKey, numHands)
            lastHandTsMs = 0L
        }
        if (poseLandmarker == null) {
            poseLandmarker = try {
                createPoseLandmarker(poseAssetKey)
            } catch (_: Exception) {
                null
            }
            lastPoseTsMs = 0L
        }
    }

    private fun createHandLandmarker(assetKey: String, numHands: Int): HandLandmarker {
        fun buildWith(delegate: Delegate): HandLandmarker {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath(assetKey)
                .setDelegate(delegate)
                .build()
            val options = HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.VIDEO)
                .setNumHands(numHands)
                .setMinHandDetectionConfidence(0.65f)
                .setMinHandPresenceConfidence(0.50f)
                .setMinTrackingConfidence(0.50f)
                .build()
            return HandLandmarker.createFromOptions(applicationContext, options)
        }
        return try {
            buildWith(Delegate.GPU)
        } catch (_: Exception) {
            buildWith(Delegate.CPU)
        }
    }

    private fun createPoseLandmarker(assetKey: String): PoseLandmarker {
        fun buildWith(delegate: Delegate): PoseLandmarker {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath(assetKey)
                .setDelegate(delegate)
                .build()
            val options = PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.VIDEO)
                .setNumPoses(1)
                .setMinPoseDetectionConfidence(0.45f)
                .setMinPosePresenceConfidence(0.45f)
                .setMinTrackingConfidence(0.45f)
                .build()
            return PoseLandmarker.createFromOptions(applicationContext, options)
        }
        return try {
            buildWith(Delegate.GPU)
        } catch (_: Exception) {
            buildWith(Delegate.CPU)
        }
    }

    private fun detectFrameInternal(
        hLandmarker: HandLandmarker,
        pLandmarker: PoseLandmarker?,
        yBytes: ByteArray,
        uBytes: ByteArray,
        vBytes: ByteArray,
        width: Int,
        height: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        rotation: Int,
        runPose: Boolean
    ): DoubleArray {
        val dstW = (width / 2).coerceAtLeast(1)
        val dstH = (height / 2).coerceAtLeast(1)
        val neededPixels = dstW * dstH
        if (pixelBuf.size != neededPixels) {
            pixelBuf = IntArray(neededPixels)
        }
        var bmp = reusableBitmap
        if (bmp == null || bmp.isRecycled || bitmapW != dstW || bitmapH != dstH) {
            bmp?.recycle()
            bmp = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
            reusableBitmap = bmp
            bitmapW = dstW
            bitmapH = dstH
        }

        // Direct 2x downscaled YUV420 -> ARGB_8888 conversion (zero JPEG encode/decode).
        yuv420ToArgbDownscaled2x(
            yBytes = yBytes,
            uBytes = uBytes,
            vBytes = vBytes,
            width = width,
            height = height,
            dstW = dstW,
            dstH = dstH,
            yRowStride = yRowStride,
            uvRowStride = uvRowStride,
            uvPixelStride = uvPixelStride,
            outPixels = pixelBuf
        )
        bmp.setPixels(pixelBuf, 0, dstW, 0, 0, dstW, dstH)

        val mpImage = BitmapImageBuilder(bmp).build()
        val imageOptions = ImageProcessingOptions.builder()
            .setRotationDegrees(rotation)
            .build()
        val out = DoubleArray(136)

        try {
            val nowMs = SystemClock.uptimeMillis()
            val handTs = maxOf(nowMs, lastHandTsMs + 1L)
            lastHandTsMs = handTs

            val handResult = hLandmarker.detectForVideo(mpImage, imageOptions, handTs)
            val hands = handResult.landmarks()
            val handCount = hands.size.coerceAtMost(2)
            out[0] = handCount.toDouble()
            for (h in 0 until handCount) {
                val lmList = hands[h]
                if (lmList.size < 21) continue
                val offset = 1 + h * 64
                out[offset] = 0.0
                for (i in 0 until 21) {
                    val lm = lmList[i]
                    val base = offset + 1 + i * 3
                    out[base] = lm.x().toDouble()
                    out[base + 1] = lm.y().toDouble()
                    out[base + 2] = lm.z().toDouble()
                }
            }

            if (runPose && pLandmarker != null) {
                try {
                    val poseTs = maxOf(SystemClock.uptimeMillis(), lastPoseTsMs + 1L)
                    lastPoseTsMs = poseTs
                    val poseResult = pLandmarker.detectForVideo(mpImage, imageOptions, poseTs)
                    val poses = poseResult.landmarks()
                    if (poses.isNotEmpty() && poses[0].size > 12) {
                        val plm = poses[0]
                        val p0 = plm[0]
                        val p11 = plm[11]
                        val p12 = plm[12]
                        out[129] = 1.0
                        out[130] = p0.x().toDouble()
                        out[131] = p0.y().toDouble()
                        out[132] = p11.x().toDouble()
                        out[133] = p11.y().toDouble()
                        out[134] = p12.x().toDouble()
                        out[135] = p12.y().toDouble()
                    }
                } catch (_: Exception) {
                    // Pose opsional: abaikan error transien
                }
            }
        } finally {
            mpImage.close()
        }

        return out
    }

    private fun yuv420ToArgbDownscaled2x(
        yBytes: ByteArray,
        uBytes: ByteArray,
        vBytes: ByteArray,
        width: Int,
        height: Int,
        dstW: Int,
        dstH: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        outPixels: IntArray
    ) {
        val ySize = yBytes.size
        val uSize = uBytes.size
        val vSize = vBytes.size
        var outIdx = 0

        for (dy in 0 until dstH) {
            val sy = (dy shl 1).coerceAtMost(height - 1)
            val yRowOffset = sy * yRowStride
            val uvRowOffset = dy * uvRowStride

            for (dx in 0 until dstW) {
                val sx = (dx shl 1).coerceAtMost(width - 1)
                val yIdx = yRowOffset + sx
                val uvIdx = uvRowOffset + dx * uvPixelStride

                val yVal = if (yIdx >= 0 && yIdx < ySize) (yBytes[yIdx].toInt() and 0xFF) else 0
                val uVal = if (uvIdx >= 0 && uvIdx < uSize) (uBytes[uvIdx].toInt() and 0xFF) - 128 else 0
                val vVal = if (uvIdx >= 0 && uvIdx < vSize) (vBytes[uvIdx].toInt() and 0xFF) - 128 else 0

                val c = (yVal - 16).coerceAtLeast(0)
                val yScaled = 298 * c
                var r = (yScaled + 409 * vVal + 128) shr 8
                var g = (yScaled - 100 * uVal - 208 * vVal + 128) shr 8
                var b = (yScaled + 516 * uVal + 128) shr 8

                if (r < 0) r = 0 else if (r > 255) r = 255
                if (g < 0) g = 0 else if (g > 255) g = 255
                if (b < 0) b = 0 else if (b > 255) b = 255

                outPixels[outIdx++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
    }

    private fun closeVisionResources(recycleBitmap: Boolean) {
        try {
            handLandmarker?.close()
        } catch (_: Exception) {
        }
        handLandmarker = null

        try {
            poseLandmarker?.close()
        } catch (_: Exception) {
        }
        poseLandmarker = null

        lastHandTsMs = 0L
        lastPoseTsMs = 0L

        if (recycleBitmap) {
            reusableBitmap?.recycle()
            reusableBitmap = null
            bitmapW = 0
            bitmapH = 0
            pixelBuf = IntArray(0)
        }
    }

    private fun unregisterLightSensor() {
        lightListener?.let { listener ->
            sensorManager?.unregisterListener(listener)
        }
        lightListener = null
    }

    override fun onDestroy() {
        unregisterLightSensor()
        closeVisionResources(recycleBitmap = true)
        visionExecutor.shutdown()
        super.onDestroy()
    }
}
