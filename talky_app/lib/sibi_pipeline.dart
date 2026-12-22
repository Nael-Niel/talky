import 'jz_detector.dart';
import 'sibi_classifier.dart';
import 'sibi_normalizer.dart';

/// Pipeline terpadu pengenalan alfabet (26 huruf A-Z).
/// Menggabungkan pengenalan gerak dinamis (J/R untuk BISINDO atau J/Z untuk SIBI)
/// dan model MLP statis (126 fitur 2-tangan atau 63 fitur 1-tangan).
class SibiPipeline {
  final SibiClassifier mlpClassifier;
  final JzDetector jzDetector;

  SibiPipeline({
    required this.mlpClassifier,
    required this.jzDetector,
  });

  static int _dynamicClassIndex(String letter) {
    if (letter == 'J') return 24;
    if (letter == 'Z') return 25;
    if (letter == 'R') return 26;
    return 24;
  }

  /// Memproses hanya jalur gerak dinamis (J/R/Z) tanpa memanggil MLP statis.
  PredictionResult? processDynamicOnly({
    required List<Landmark3D>? rawLandmarks,
    required double frameWidth,
    required double frameHeight,
    double? nowSec,
  }) {
    if (rawLandmarks == null || rawLandmarks.length != 21) {
      return null;
    }

    final detectedJz = jzDetector.update(
      rawLandmarks,
      frameWidth,
      frameHeight,
      nowSec: nowSec,
    );
    if (detectedJz != null) {
      return PredictionResult(
        letter: detectedJz,
        confidence: 1.0,
        classIndex: _dynamicClassIndex(detectedJz),
        top3: [MapEntry(detectedJz, 1.0)],
        isDynamic: true,
        isFreshTrigger: true,
      );
    }

    final activeJz = jzDetector.current(nowSec: nowSec);
    if (activeJz != null) {
      return PredictionResult(
        letter: activeJz,
        confidence: 1.0,
        classIndex: _dynamicClassIndex(activeJz),
        top3: [MapEntry(activeJz, 1.0)],
        isDynamic: true,
        isFreshTrigger: false,
      );
    }

    final drawingPose = jzDetector.activeDrawingPose(nowSec: nowSec);
    if (drawingPose != null) {
      return PredictionResult(
        letter: drawingPose,
        confidence: 0.0,
        classIndex: _dynamicClassIndex(drawingPose),
        isDrawing: true,
      );
    }

    return null;
  }

  /// Memproses satu frame landmark 1-tangan dari kamera (dinamis + fallback MLP statis).
  /// [rawLandmarks] dipakai untuk pelacakan gerak J/Z/R (selaras dengan koordinat tampilan).
  /// [modelLandmarks] (opsional) dipakai untuk normalisasi MLP statis; bila null memakai [rawLandmarks].
  PredictionResult? processFrame({
    required List<Landmark3D>? rawLandmarks,
    List<Landmark3D>? modelLandmarks,
    required double frameWidth,
    required double frameHeight,
    double? nowSec,
    String handedness = 'Left',
  }) {
    if (rawLandmarks == null || rawLandmarks.length != 21) {
      return null;
    }

    final dynamicRes = processDynamicOnly(
      rawLandmarks: rawLandmarks,
      frameWidth: frameWidth,
      frameHeight: frameHeight,
      nowSec: nowSec,
    );
    if (dynamicRes != null) {
      return dynamicRes;
    }

    final targetPts = modelLandmarks ?? rawLandmarks;
    if (mlpClassifier.inputSize == 126) {
      final features126 = SibiNormalizer.normalizeTwoHands([
        DetectedHand(landmarks: targetPts, handedness: handedness),
      ]);
      if (features126 == null) return null;
      return mlpClassifier.predictWithHandGate(features126, handCount: 1);
    }

    final normalized63 = SibiNormalizer.normalize(targetPts);
    if (normalized63 == null) {
      return null;
    }
    return mlpClassifier.predict(normalized63);
  }
}
