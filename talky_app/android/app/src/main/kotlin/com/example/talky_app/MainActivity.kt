package com.example.talky_app

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel

class MainActivity : FlutterActivity() {
    private val lightSensorChannel = "talky/light_sensor"
    private var sensorManager: SensorManager? = null
    private var lightListener: SensorEventListener? = null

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
    }

    private fun unregisterLightSensor() {
        lightListener?.let { listener ->
            sensorManager?.unregisterListener(listener)
        }
        lightListener = null
    }

    override fun onDestroy() {
        unregisterLightSensor()
        super.onDestroy()
    }
}
