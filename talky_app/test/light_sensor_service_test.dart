import 'package:flutter_test/flutter_test.dart';
import 'package:talky_app/light_sensor_service.dart';

void main() {
  group('classifyLux', () {
    test('classifies boundary values accurately', () {
      expect(classifyLux(0), LuxCategory.redup);
      expect(classifyLux(49.9), LuxCategory.redup);
      expect(classifyLux(50), LuxCategory.agakRedup);
      expect(classifyLux(99.9), LuxCategory.agakRedup);
      expect(classifyLux(100), LuxCategory.normal);
      expect(classifyLux(500), LuxCategory.normal);
      expect(classifyLux(500.1), LuxCategory.terang);
      expect(classifyLux(1200), LuxCategory.terang);
    });

    test('treats negative and non-finite values as redup', () {
      expect(classifyLux(-5), LuxCategory.redup);
      expect(classifyLux(double.nan), LuxCategory.redup);
      expect(classifyLux(double.infinity), LuxCategory.redup);
    });
  });

  group('formatLuxLabel', () {
    test('formats values below 10 with one decimal', () {
      expect(formatLuxLabel(0), '0.0 lux • Redup');
      expect(formatLuxLabel(4.26), '4.3 lux • Redup');
    });

    test('formats values 10 and above as rounded integer', () {
      expect(formatLuxLabel(49.6), '50 lux • Redup');
      expect(formatLuxLabel(50), '50 lux • Agak Redup');
      expect(formatLuxLabel(215.4), '215 lux • Normal');
      expect(formatLuxLabel(680.8), '681 lux • Terang');
    });

    test('falls back safely for negative and NaN values', () {
      expect(formatLuxLabel(-12), '0.0 lux • Redup');
      expect(formatLuxLabel(double.nan), '0.0 lux • Redup');
    });
  });

  group('classifyLuma, formatLumaLabel & isLowLightReading', () {
    test('classifies luma boundaries accurately', () {
      expect(classifyLuma(-5), LuxCategory.redup);
      expect(classifyLuma(54.9), LuxCategory.redup);
      expect(classifyLuma(55), LuxCategory.agakRedup);
      expect(classifyLuma(84.9), LuxCategory.agakRedup);
      expect(classifyLuma(85), LuxCategory.normal);
      expect(classifyLuma(215), LuxCategory.normal);
      expect(classifyLuma(215.1), LuxCategory.terang);
      expect(classifyLuma(300), LuxCategory.terang);
    });

    test('formats luma label cleanly', () {
      expect(formatLumaLabel(40.2), 'Luma 40 • Redup');
      expect(formatLumaLabel(128.6), 'Luma 129 • Normal');
      expect(formatLumaLabel(double.nan), 'Luma 0 • Redup');
    });

    test('detects low light from either lux or luma', () {
      expect(isLowLightReading(), isFalse);
      expect(isLowLightReading(lux: 150, luma: 120), isFalse);
      expect(isLowLightReading(lux: 49, luma: 120), isTrue);
      expect(isLowLightReading(lux: 150, luma: 54), isTrue);
      expect(isLowLightReading(lux: 50, luma: 55), isFalse);
    });
  });
}
