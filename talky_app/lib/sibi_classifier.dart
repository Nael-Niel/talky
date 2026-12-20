import 'dart:convert';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'sibi_normalizer.dart';
import 'tflite_runner.dart';

class PredictionResult {
  final String letter;
  final double confidence;
  final int classIndex;
  final List<MapEntry<String, double>> top3;

  PredictionResult({
    required this.letter,
    required this.confidence,
    required this.classIndex,
    this.top3 = const [],
  });

  @override
  String toString() {
    final atas = top3
        .map((e) => '${e.key} ${(e.value * 100).toStringAsFixed(1)}%')
        .join('  |  ');
    return 'Huruf: $letter (${(confidence * 100).toStringAsFixed(1)}%)\n3 teratas: $atas';
  }
}

class _Layer {
  final List<List<double>> w; // [keluaran][masukan]
  final List<double> b;
  final bool relu;
  _Layer(this.w, this.b, this.relu);
}

/// Classifier Abjad Talky:
/// - Di Android/iOS memakai `tflite_flutter` (`assets/model/talky_mlp.tflite` + `labels.txt`),
///   otomatis membaca dimensi input `[1, 63]` (SIBI 1 tangan) maupun `[1, 126]` (BISINDO 2 tangan).
/// - Di Web / test fallback memakai bobot JSON pure Dart (`assets/model/model_weights.json`).
class SibiClassifier {
  static const Set<String> _bisindoTwoHandLetters = {
    'A', 'B', 'D', 'F', 'G', 'H', 'K', 'M', 'N', 'P', 'Q', 'S', 'T', 'W', 'X', 'Y',
  };
  static const Set<String> _bisindoOneHandLetters = {
    'C', 'E', 'I', 'L', 'O', 'R', 'U', 'V', 'Z',
  };

  static bool isTwoHandLetter(String letter) =>
      _bisindoTwoHandLetters.contains(letter);

  final TfliteModelRunner _tflite = TfliteModelRunner();
  List<String> _labels = [];
  List<_Layer> _layers = [];
  int _inputSize = 63;
  Future<void>? _initFuture;

  bool get isReady =>
      _labels.isNotEmpty && (_tflite.isReady || _layers.isNotEmpty);
  int get inputSize => _inputSize;
  int get numClasses => _labels.length;
  List<String> get labels => List.unmodifiable(_labels);

  Future<void> init({
    String modelAssetPath = 'assets/model/talky_mlp.tflite',
    String labelsAssetPath = 'assets/model/labels.txt',
    String weightsAssetPath = 'assets/model/model_weights.json',
  }) {
    _initFuture ??= _initInternal(
      modelAssetPath: modelAssetPath,
      labelsAssetPath: labelsAssetPath,
      weightsAssetPath: weightsAssetPath,
    );
    return _initFuture!;
  }

  Future<void> _initInternal({
    required String modelAssetPath,
    required String labelsAssetPath,
    required String weightsAssetPath,
  }) async {
    if (!kIsWeb && TfliteModelRunner.isSupportedOnDevice) {
      await _tflite.init(modelAssetPath, threads: 2);
      final labelsRaw = await rootBundle.loadString(labelsAssetPath);
      _labels = labelsRaw
          .split('\n')
          .map((line) => line.trim())
          .where((line) => line.isNotEmpty)
          .toList();
      if (_tflite.inputShape.length >= 2) {
        _inputSize = _tflite.inputShape[1];
      }
      return;
    }

    final raw = await rootBundle.loadString(weightsAssetPath);
    final data = jsonDecode(raw) as Map<String, dynamic>;

    _labels = (data['labels'] as List).cast<String>();
    _layers = (data['layers'] as List).map((l) {
      final w = (l['w'] as List)
          .map((row) =>
              (row as List).map((v) => (v as num).toDouble()).toList())
          .toList();
      final b = (l['b'] as List).map((v) => (v as num).toDouble()).toList();
      return _Layer(w, b, l['relu'] as bool);
    }).toList();
    if (_layers.isNotEmpty && _layers.first.w.isNotEmpty) {
      _inputSize = _layers.first.w.first.length;
    }
  }

  /// Prediksi untuk vektor fitur 63 (SIBI) atau 126 (BISINDO) sesuai ukuran input model.
  PredictionResult? predict(List<double> features, {int? handCount}) {
    if (!isReady || features.length != _inputSize) return null;

    List<double> probs;
    if (_tflite.isReady) {
      final out = _tflite.run2D(features, _labels.length);
      if (out == null || out.length != _labels.length) return null;
      probs = out;
    } else {
      var x = features;
      for (final layer in _layers) {
        final out = List<double>.filled(layer.b.length, 0.0);
        for (var j = 0; j < out.length; j++) {
          final row = layer.w[j];
          var sum = layer.b[j];
          for (var i = 0; i < x.length; i++) {
            sum += row[i] * x[i];
          }
          out[j] = (layer.relu && sum < 0) ? 0.0 : sum;
        }
        x = out;
      }

      final maxV = x.reduce(max);
      final exps = x.map((v) => exp(v - maxV)).toList();
      final total = exps.reduce((a, b) => a + b);
      probs = exps.map((e) => e / total).toList();
    }

    // Terapkan Hand-Count Gate jika model aktif adalah BISINDO 2 tangan (126 fitur)
    final gated = List<double>.from(probs);
    if (_inputSize == 126 && handCount != null && handCount > 0) {
      for (var i = 0; i < _labels.length; i++) {
        final label = _labels[i];
        if (handCount == 1 && _bisindoTwoHandLetters.contains(label)) {
          gated[i] = 0.0;
        } else if (handCount >= 2 && _bisindoOneHandLetters.contains(label)) {
          gated[i] = 0.0;
        }
      }
      // Pada pose 2 tangan (mis. D, P, B), kelas 1-tangan kadang mencuri 20-40% probabilitas;
      // re-normalisasi hanya bila massa probabilitas 2-tangan cukup kuat (>= 0.40).
      if (handCount >= 2) {
        final sumGated = gated.reduce((a, b) => a + b);
        if (sumGated >= 0.40) {
          for (var i = 0; i < gated.length; i++) {
            gated[i] /= sumGated;
          }
        }
      }
    }

    final idx = List<int>.generate(gated.length, (i) => i)
      ..sort((a, b) => gated[b].compareTo(gated[a]));
    final best = idx.first;
    if (gated[best] <= 0.0) return null;

    var letter = _labels[best];
    var conf = gated[best];
    var classIdx = best;

    // Disambiguasi geometris C terbuka vs O tertutup pada prediksi 1 tangan
    if (_inputSize == 126 &&
        (handCount == null || handCount == 1) &&
        letter == 'O') {
      final cIdx = _labels.indexOf('C');
      if (cIdx >= 0) {
        final rightPart = features.sublist(0, 63);
        final hasRight = rightPart.any((v) => v != 0.0);
        final hand63 = hasRight ? rightPart : features.sublist(63, 126);
        if (SibiNormalizer.isOpenCShape(hand63)) {
          letter = 'C';
          classIdx = cIdx;
          conf = max(conf, 0.85);
        }
      }
    }

    return PredictionResult(
      letter: letter,
      confidence: conf,
      classIndex: classIdx,
      top3: idx.take(3).map((i) => MapEntry(_labels[i], gated[i])).toList(),
    );
  }

  void close() {
    _tflite.close();
  }
}
