import 'dart:convert';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'tflite_runner.dart';

class KataPredictionResult {
  final String word;
  final String displayWord;
  final double confidence;
  final double secondConfidence;
  final int classIndex;
  final List<MapEntry<String, double>> top3;

  const KataPredictionResult({
    required this.word,
    required this.displayWord,
    required this.confidence,
    required this.secondConfidence,
    required this.classIndex,
    this.top3 = const [],
  });

  double get margin => confidence - secondConfidence;
}

class _ConvBlock {
  final List<List<List<double>>> w; // [outC][kernelSize][inC]
  final List<double> b; // [outC]
  final List<double> bnScale; // [outC]
  final List<double> bnOffset; // [outC]

  _ConvBlock(this.w, this.b, this.bnScale, this.bnOffset);
}

class _DenseLayer {
  final List<List<double>> w; // [out][in]
  final List<double> b; // [out]
  final bool relu;

  _DenseLayer(this.w, this.b, this.relu);
}

/// Classifier 1D-CNN untuk 19 kata sapaan dasar:
/// - Di Android/iOS memakai `tflite_flutter` (`assets/model/talky_kata_1dcnn.tflite` + `labels_kata.txt`).
/// - Di Chrome Web / unit test memakai bobot JSON pure Dart (`assets/model/kata_weights.json`).
/// Input: [1, 30, 132], Output: [1, 19].
class KataClassifier {
  final TfliteModelRunner _tflite = TfliteModelRunner();
  List<String> _labels = [];
  List<_ConvBlock> _convBlocks = [];
  List<_DenseLayer> _denseLayers = [];
  int _sequenceLength = 30;
  int _featureCount = 132;
  Future<void>? _initFuture;

  bool get isReady =>
      _labels.isNotEmpty &&
      (_tflite.isReady || (_convBlocks.isNotEmpty && _denseLayers.isNotEmpty));
  int get sequenceLength => _sequenceLength;
  int get featureCount => _featureCount;
  List<String> get labels => List.unmodifiable(_labels);

  Future<void> init({
    String modelAssetPath = 'assets/model/talky_kata_1dcnn.tflite',
    String labelsAssetPath = 'assets/model/labels_kata.txt',
    String weightsAssetPath = 'assets/model/kata_weights.json',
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
      final labelsRaw = await rootBundle.loadString(labelsAssetPath);
      _labels = labelsRaw
          .split('\n')
          .map((line) => line.trim())
          .where((line) => line.isNotEmpty)
          .toList();
      await _tflite.init(modelAssetPath, threads: 2);
      if (_tflite.inputShape.length >= 3) {
        _sequenceLength = _tflite.inputShape[1];
        _featureCount = _tflite.inputShape[2];
      }
      return;
    }

    final raw = await rootBundle.loadString(weightsAssetPath);
    final data = jsonDecode(raw) as Map<String, dynamic>;
    _labels = (data['labels'] as List).cast<String>();
    _sequenceLength = (data['seqLen'] as num?)?.toInt() ?? 30;
    _featureCount = (data['features'] as num?)?.toInt() ?? 132;

    _convBlocks = (data['convBlocks'] as List).map((blk) {
      final w = (blk['w'] as List)
          .map((oc) => (oc as List)
              .map((k) =>
                  (k as List).map((v) => (v as num).toDouble()).toList())
              .toList())
          .toList();
      final b = (blk['b'] as List).map((v) => (v as num).toDouble()).toList();
      final bnScale =
          (blk['bnScale'] as List).map((v) => (v as num).toDouble()).toList();
      final bnOffset =
          (blk['bnOffset'] as List).map((v) => (v as num).toDouble()).toList();
      return _ConvBlock(w, b, bnScale, bnOffset);
    }).toList();

    _denseLayers = (data['denseLayers'] as List).map((l) {
      final w = (l['w'] as List)
          .map((row) =>
              (row as List).map((v) => (v as num).toDouble()).toList())
          .toList();
      final b = (l['b'] as List).map((v) => (v as num).toDouble()).toList();
      return _DenseLayer(w, b, l['relu'] as bool);
    }).toList();
  }

  List<double> _runPureDart(List<List<double>> seq) {
    var x = seq; // [T, C]

    for (final blk in _convBlocks) {
      final tLen = x.length;
      final inC = x.first.length;
      final outC = blk.b.length;
      final kSize = blk.w.first.length;
      final pad = kSize ~/ 2;

      // Conv1D (padding='same') + ReLU + BatchNorm (mul + add)
      final convOut = List<List<double>>.generate(
        tLen,
        (_) => List<double>.filled(outC, 0.0),
      );

      for (var t = 0; t < tLen; t++) {
        for (var oc = 0; oc < outC; oc++) {
          var sum = blk.b[oc];
          final kernelOc = blk.w[oc];
          for (var k = 0; k < kSize; k++) {
            final srcT = t + k - pad;
            if (srcT < 0 || srcT >= tLen) continue;
            final xRow = x[srcT];
            final kRow = kernelOc[k];
            for (var ic = 0; ic < inC; ic++) {
              sum += kRow[ic] * xRow[ic];
            }
          }
          final reluVal = sum < 0.0 ? 0.0 : sum;
          convOut[t][oc] = reluVal * blk.bnScale[oc] + blk.bnOffset[oc];
        }
      }

      // MaxPooling1D(pool_size=2, strides=2, padding='valid')
      final poolLen = tLen ~/ 2;
      final pooled = List<List<double>>.generate(
        poolLen,
        (p) {
          final a = convOut[p * 2];
          final b = convOut[p * 2 + 1];
          return List<double>.generate(outC, (c) => max(a[c], b[c]));
        },
      );
      x = pooled;
    }

    // GlobalAveragePooling1D
    final tOut = x.length;
    final cOut = x.first.length;
    var vec = List<double>.filled(cOut, 0.0);
    for (var t = 0; t < tOut; t++) {
      final row = x[t];
      for (var c = 0; c < cOut; c++) {
        vec[c] += row[c];
      }
    }
    for (var c = 0; c < cOut; c++) {
      vec[c] /= tOut;
    }

    // Dense layers
    for (final layer in _denseLayers) {
      final out = List<double>.filled(layer.b.length, 0.0);
      for (var j = 0; j < out.length; j++) {
        final row = layer.w[j];
        var sum = layer.b[j];
        for (var i = 0; i < vec.length; i++) {
          sum += row[i] * vec[i];
        }
        out[j] = (layer.relu && sum < 0.0) ? 0.0 : sum;
      }
      vec = out;
    }

    // Softmax
    final maxV = vec.reduce(max);
    final exps = vec.map((v) => exp(v - maxV)).toList();
    final total = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / total).toList();
  }

  KataPredictionResult? predictSequence(List<List<double>> sequence30x132) {
    if (!isReady) return null;
    if (sequence30x132.length != _sequenceLength ||
        sequence30x132.first.length != _featureCount) {
      return null;
    }

    final probs = _tflite.isReady
        ? _tflite.run3D(sequence30x132, _labels.length)
        : _runPureDart(sequence30x132);
    if (probs == null || probs.length != _labels.length) return null;

    final idx = List<int>.generate(probs.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));
    final best = idx.first;
    final second = idx.length > 1 ? idx[1] : best;

    final rawWord = _labels[best];
    final cleanWord = rawWord.replaceAll('_', ' ');

    return KataPredictionResult(
      word: rawWord,
      displayWord: cleanWord,
      confidence: probs[best],
      secondConfidence: idx.length > 1 ? probs[second] : 0.0,
      classIndex: best,
      top3: idx.take(3).map((i) => MapEntry(_labels[i], probs[i])).toList(),
    );
  }

  void close() {
    _tflite.close();
  }
}
