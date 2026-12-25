package com.example.talky_app

import android.content.Context
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.Looper
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import io.flutter.FlutterInjector
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors

class MainActivity : FlutterActivity() {
    private val lightSensorChannel = "talky/light_sensor"
    private val poseLandmarkerChannel = "talky/pose_landmarker"
    private val poseModelAssetPath = "assets/model/pose_landmarker_lite.task"

    private var sensorManager: SensorManager? = null
    private var lightListener: SensorEventListener? = null

    private val mainHandler = Handler(Looper.getMainLooper())
    private val poseExecutor = Executors.newSingleThreadExecutor()
    @Volatile
    private var poseLandmarker: PoseLandmarker? = null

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

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, poseLandmarkerChannel)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "init" -> {
                        if (poseLandmarker != null) {
                            result.success(true)
                            return@setMethodCallHandler
                        }
                        val assetKey = FlutterInjector.instance().flutterLoader()
                            .getLookupKeyForAsset(poseModelAssetPath)
                        poseExecutor.execute {
                            try {
                                if (poseLandmarker == null) {
                                    poseLandmarker = createPoseLandmarker(assetKey)
                                }
                                mainHandler.post { result.success(true) }
                            } catch (e: Exception) {
                                mainHandler.post {
                                    result.error(
                                        "POSE_INIT_FAILED",
                                        e.message ?: "Gagal inisialisasi PoseLandmarker",
                                        null
                                    )
                                }
                            }
                        }
                    }

                    "detectPose" -> {
                        val yBytes = call.argument<ByteArray>("yBytes")
                        val uBytes = call.argument<ByteArray>("uBytes")
                        val vBytes = call.argument<ByteArray>("vBytes")
                        val width = call.argument<Int>("width")
                        val height = call.argument<Int>("height")
                        val yRowStride = call.argument<Int>("yRowStride")
                        val uvRowStride = call.argument<Int>("uvRowStride")
                        val uvPixelStride = call.argument<Int>("uvPixelStride")
                        val rotation = call.argument<Int>("rotation") ?: 0

                        if (yBytes == null || uBytes == null || vBytes == null ||
                            width == null || height == null ||
                            yRowStride == null || uvRowStride == null || uvPixelStride == null
                        ) {
                            result.success(null)
                            return@setMethodCallHandler
                        }

                        poseExecutor.execute {
                            val landmarker = poseLandmarker
                            if (landmarker == null) {
                                mainHandler.post { result.success(null) }
                                return@execute
                            }
                            try {
                                val detected = detectPoseFromYuv(
                                    landmarker = landmarker,
                                    yBytes = yBytes,
                                    uBytes = uBytes,
                                    vBytes = vBytes,
                                    width = width,
                                    height = height,
                                    yRowStride = yRowStride,
                                    uvRowStride = uvRowStride,
                                    uvPixelStride = uvPixelStride,
                                    rotation = rotation
                                )
                                mainHandler.post { result.success(detected) }
                            } catch (_: Exception) {
                                mainHandler.post { result.success(null) }
                            }
                        }
                    }

                    "close" -> {
                        poseExecutor.execute {
                            closePoseLandmarker()
                            mainHandler.post { result.success(null) }
                        }
                    }

                    else -> result.notImplemented()
                }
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
                .setRunningMode(RunningMode.IMAGE)
                .setNumPoses(1)
                .setMinPoseDetectionConfidence(0.45f)
                .setMinPosePresenceConfidence(0.45f)
                .build()
            return PoseLandmarker.createFromOptions(applicationContext, options)
        }
        return try {
            buildWith(Delegate.GPU)
        } catch (_: Exception) {
            buildWith(Delegate.CPU)
        }
    }

    private fun detectPoseFromYuv(
        landmarker: PoseLandmarker,
        yBytes: ByteArray,
        uBytes: ByteArray,
        vBytes: ByteArray,
        width: Int,
        height: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        rotation: Int
    ): List<Double>? {
        val nv21 = convertYuvToNv21(
            yBytes = yBytes,
            uBytes = uBytes,
            vBytes = vBytes,
            width = width,
            height = height,
            yRowStride = yRowStride,
            uvRowStride = uvRowStride,
            uvPixelStride = uvPixelStride
        )
        val yuvImage = YuvImage(nv21, ImageFormat.NV21, width, height, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, width, height), 80, out)
        val jpegBytes = out.toByteArray()
        val bitmap = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size) ?: return null
        val mpImage = BitmapImageBuilder(bitmap).build()
        try {
            val imageOptions = ImageProcessingOptions.builder()
                .setRotationDegrees(rotation)
                .build()
            val poseResult = landmarker.detect(mpImage, imageOptions)
            val landmarksList = poseResult.landmarks()
            if (landmarksList.isEmpty()) return null
            val lm = landmarksList[0]
            if (lm.size <= 12) return null
            val p0 = lm[0]
            val p11 = lm[11]
            val p12 = lm[12]
            return listOf(
                p0.x().toDouble(),
                p0.y().toDouble(),
                p11.x().toDouble(),
                p11.y().toDouble(),
                p12.x().toDouble(),
                p12.y().toDouble()
            )
        } finally {
            mpImage.close()
            bitmap.recycle()
        }
    }

    private fun convertYuvToNv21(
        yBytes: ByteArray,
        uBytes: ByteArray,
        vBytes: ByteArray,
        width: Int,
        height: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int
    ): ByteArray {
        val nv21 = ByteArray(width * height * 3 / 2)
        var yIndex = 0
        for (y in 0 until height) {
            val rowStart = y * yRowStride
            if (rowStart + width <= yBytes.size) {
                System.arraycopy(yBytes, rowStart, nv21, yIndex, width)
            } else if (rowStart < yBytes.size) {
                val copyLen = yBytes.size - rowStart
                System.arraycopy(yBytes, rowStart, nv21, yIndex, copyLen)
            }
            yIndex += width
        }

        var uvIndex = width * height
        val uvHeight = height / 2
        val uvWidth = width / 2
        for (y in 0 until uvHeight) {
            val rowStart = y * uvRowStride
            for (x in 0 until uvWidth) {
                val srcIdx = rowStart + x * uvPixelStride
                if (uvIndex + 1 >= nv21.size) break
                val vVal = if (srcIdx < vBytes.size) vBytes[srcIdx] else 128.toByte()
                val uVal = if (srcIdx < uBytes.size) uBytes[srcIdx] else 128.toByte()
                nv21[uvIndex++] = vVal
                nv21[uvIndex++] = uVal
            }
        }
        return nv21
    }

    private fun closePoseLandmarker() {
        try {
            poseLandmarker?.close()
        } catch (_: Exception) {
        }
        poseLandmarker = null
    }

    private fun unregisterLightSensor() {
        lightListener?.let { listener ->
            sensorManager?.unregisterListener(listener)
        }
        lightListener = null
    }

    override fun onDestroy() {
        unregisterLightSensor()
        closePoseLandmarker()
        poseExecutor.shutdown()
        super.onDestroy()
    }
}
