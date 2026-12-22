import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

enum LuxCategory {
  redup('Redup', Color(0xFFFF8A65)),
  agakRedup('Agak Redup', Color(0xFFFFD54F)),
  normal('Normal', Color(0xFF81C784)),
  terang('Terang', Color(0xFF4FC3F7));

  const LuxCategory(this.label, this.color);

  final String label;
  final Color color;
}

LuxCategory classifyLux(double lux) {
  final safeLux = (!lux.isFinite || lux < 0) ? 0.0 : lux;
  if (safeLux < 50) return LuxCategory.redup;
  if (safeLux < 100) return LuxCategory.agakRedup;
  if (safeLux <= 500) return LuxCategory.normal;
  return LuxCategory.terang;
}

String formatLuxLabel(double lux) {
  final safeLux = (!lux.isFinite || lux < 0) ? 0.0 : lux;
  final category = classifyLux(safeLux);
  final valueText =
      safeLux < 10 ? safeLux.toStringAsFixed(1) : safeLux.round().toString();
  return '$valueText lux • ${category.label}';
}

class LightSensorReading {
  const LightSensorReading({
    this.lux,
    this.unavailable = false,
  });

  static const LightSensorReading empty = LightSensorReading();
  static const LightSensorReading notAvailable =
      LightSensorReading(unavailable: true);

  final double? lux;
  final bool unavailable;
}

class LightSensorService {
  static const EventChannel _channel = EventChannel('talky/light_sensor');

  static bool get isSupportedPlatform =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  static Stream<double> luxStream() {
    if (!isSupportedPlatform) {
      return const Stream<double>.empty();
    }
    return _channel
        .receiveBroadcastStream()
        .map((event) => (event as num).toDouble());
  }
}
