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
  final bool isDynamic;
  final bool isFreshTrigger;
  final bool isDrawing;
  final String? rejectReason;
  final double? normalizedEntropy;

  PredictionResult({
    required this.letter,
    required this.confidence,
    required this.classIndex,
    this.top3 = const [],
    this.isDynamic = false,
    this.isFreshTrigger = false,
    this.isDrawing = false,
    this.rejectReason,
    this.normalizedEntropy,
  });

  @override
  String toString() {
    if (top3.isEmpty) {
      return 'Huruf: $letter (${(confidence * 100).toStringAsFixed(1)}%)';
    }
    final atas = top3
        .map((e) => '${e.key} ${(e.value * 100).toStringAsFixed(1)}%')
        .join('  |  ');
    return 'Huruf: $letter (${(confidence * 100).toStringAsFixed(1)}%)\n3 teratas: $atas';
  }
}

class _OodClassEntry {
  final List<double> lo;
  final List<double> hi;
  final Float32List? protos;
  final int protoCount;
  final int featureDim;
  final double? l2Th;

  const _OodClassEntry({
    required this.lo,
    required this.hi,
    this.protos,
    this.protoCount = 0,
    this.featureDim = 126,
    this.l2Th,
  });
}

/// Profil Distance Gate OOD (`abjad_bounds.json`) yang diekspor dari `abjad_bounds.npz`.
/// Menolak pose acak/kepalan luar distribusi agar tidak dipaksa menjadi huruf BISINDO.
class AbjadOodBounds {
  static const double oodMargin2H = 0.18;
  static const double oodMargin1H = 0.08;

  final Map<String, _OodClassEntry> _entries;

  const AbjadOodBounds._(this._entries);

  int get classCount => _entries.length;
  bool containsClass(String label) => _entries.containsKey(label);

  /// Mengambil salinan prototipe ke-[protoIndex] untuk [label] (terutama untuk unit test).
  List<double>? prototypeVector(String label, {int protoIndex = 0}) {
    final entry = _entries[label];
    if (entry == null ||
        entry.protos == null ||
        protoIndex < 0 ||
        protoIndex >= entry.protoCount) {
      return null;
    }
    final start = protoIndex * entry.featureDim;
    final end = start + entry.featureDim;
    return List<double>.generate(
      end - start,
      (i) => entry.protos![start + i].toDouble(),
      growable: false,
    );
  }

  static AbjadOodBounds fromJsonMap(Map<String, dynamic> data) {
    final classes = (data['classes'] as List).cast<String>();
    final loList = data['lo'] as List;
    final hiList = data['hi'] as List;
    final l2ThList = data['l2_th'] as List?;
    final featureDim = (data['feature_dim'] as num?)?.toInt() ?? 126;
    final protoCount = (data['proto_count'] as num?)?.toInt() ?? 0;

    Float32List? allProtos;
    final b64 = data['protos_f32_b64'] as String?;
    if (b64 != null && b64.isNotEmpty && protoCount > 0 && featureDim > 0) {
      final bytes = base64Decode(b64);
      final totalFloats = bytes.lengthInBytes ~/ 4;
      final bd = ByteData.sublistView(bytes);
      allProtos = Float32List(totalFloats);
      for (var i = 0; i < totalFloats; i++) {
        allProtos[i] = bd.getFloat32(i * 4, Endian.little);
      }
    }

    final stride = protoCount * featureDim;
    final entries = <String, _OodClassEntry>{};
    for (var i = 0; i < classes.length; i++) {
      final lo = (loList[i] as List)
          .map((v) => (v as num).toDouble())
          .toList(growable: false);
      final hi = (hiList[i] as List)
          .map((v) => (v as num).toDouble())
          .toList(growable: false);
      final l2Th =
          (l2ThList != null && i < l2ThList.length && l2ThList[i] != null)
              ? (l2ThList[i] as num).toDouble()
              : null;

      Float32List? classProtos;
      if (allProtos != null && (i + 1) * stride <= allProtos.length) {
        classProtos = Float32List.sublistView(
          allProtos,
          i * stride,
          (i + 1) * stride,
        );
      }

      entries[classes[i]] = _OodClassEntry(
        lo: lo,
        hi: hi,
        protos: classProtos,
        protoCount: classProtos != null ? protoCount : 0,
        featureDim: featureDim,
        l2Th: l2Th,
      );
    }
    return AbjadOodBounds._(entries);
  }

  /// Cek batas jari rotasi-invarian & jarak L2 ke prototipe 126D huruf [label],
  /// identik dengan `is_pose_in_bounds()` pada `abjad/04_test_realtime.py`.
  bool isPoseInBounds(
    String label,
    List<double> vec126, {
    double? margin,
  }) {
    final entry = _entries[label];
    if (entry == null) return true;
    if (vec126.length != entry.featureDim) return true;

    final sig = SibiNormalizer.handSignature126(vec126);
    final half = sig.length ~/ 2;
    final isOneHand = SibiNormalizer.bisindoExpectedHands[label] == 1;
    // Ketatkan OOD khusus L & C (rawan false-positive telunjuk/telapak terbuka);
    // huruf 1-tangan lain (I, E, O, U, V, Z) diberi margin sedikit lebih longgar untuk orang baru.
    final isStrict1H = label == 'L' || label == 'C';
    final m = margin ??
        (isOneHand ? (isStrict1H ? oodMargin1H : 0.14) : oodMargin2H);

    if (isOneHand) {
      var rightActive = false;
      for (var i = 0; i < half; i++) {
        if (sig[i] != 0.0) {
          rightActive = true;
          break;
        }
      }
      final offset = rightActive ? 0 : half;
      for (var i = 0; i < half; i++) {
        final v = sig[offset + i];
        if (v < entry.lo[i] - m || v > entry.hi[i] + m) {
          return false;
        }
      }
    } else {
      for (var i = 0; i < sig.length; i++) {
        final v = sig[i];
        if (v < entry.lo[i] - m || v > entry.hi[i] + m) {
          return false;
        }
      }
    }

    final protos = entry.protos;
    final rawL2Th = entry.l2Th;
    if (protos != null && entry.protoCount > 0 && rawL2Th != null) {
      final l2Th = (isOneHand && !isStrict1H && rawL2Th < 1.05) ? 1.05 : rawL2Th;
      final thSq = l2Th * l2Th;
      final dim = entry.featureDim;
      var minDistSq = double.infinity;
      for (var p = 0; p < entry.protoCount; p++) {
        final base = p * dim;
        var sumSq = 0.0;
        for (var j = 0; j < dim; j++) {
          final diff = protos[base + j] - vec126[j];
          sumSq += diff * diff;
        }
        if (sumSq <= thSq) {
          return true;
        }
        if (sumSq < minDistSq) {
          minDistSq = sumSq;
        }
      }
      if (sqrt(minDistSq) > l2Th) {
        return false;
      }
    }

    return true;
  }
}

class _Layer {
  final List<List<double>> w; // [keluaran][masukan]
  final List<double> b;
  final bool relu;
  _Layer(this.w, this.b, this.relu);
}

/// Classifier Abjad BISINDO/SIBI Talky:
/// - Di Android/iOS memakai `tflite_flutter` (`assets/model/talky_mlp.tflite` + `labels.txt`).
/// - Di Chrome Web / unit test memakai bobot JSON pure Dart (`assets/model/model_weights.json`).
/// Keduanya mendukung Hand-Count Gate & OOD Distance Gate (`assets/model/abjad_bounds.json`).
class SibiClassifier {
  final TfliteModelRunner _tflite = TfliteModelRunner();
  List<String> _labels = [];
  List<_Layer> _layers = [];
  int _inputSize = 63;
  AbjadOodBounds? _oodBounds;
  Future<void>? _initFuture;

  bool get isReady =>
      _labels.isNotEmpty && (_tflite.isReady || _layers.isNotEmpty);
  int get inputSize => _inputSize;
  List<String> get labels => List.unmodifiable(_labels);
  AbjadOodBounds? get oodBounds => _oodBounds;

  Future<void> init({
    String modelAssetPath = 'assets/model/talky_mlp.tflite',
    String labelsAssetPath = 'assets/model/labels.txt',
    String weightsAssetPath = 'assets/model/model_weights.json',
    String? boundsAssetPath = 'assets/model/abjad_bounds.json',
  }) {
    if (isReady) return Future.value();
    _initFuture ??= _loadModel(
      modelAssetPath: modelAssetPath,
      labelsAssetPath: labelsAssetPath,
      weightsAssetPath: weightsAssetPath,
      boundsAssetPath: boundsAssetPath,
    ).catchError((Object e) {
      _initFuture = null;
      throw e;
    });
    return _initFuture!;
  }

  Future<void> _loadModel({
    required String modelAssetPath,
    required String labelsAssetPath,
    required String weightsAssetPath,
    required String? boundsAssetPath,
  }) async {
    if (!kIsWeb && TfliteModelRunner.isSupportedOnDevice) {
      await _tflite.init(modelAssetPath, threads: 2);
      final labelsRaw = await rootBundle.loadString(labelsAssetPath);
      _labels = labelsRaw
          .split('\n')
          .map((line) => line.trim())
          .where((line) => line.isNotEmpty)
          .toList();
      if (_tflite.inputShape.length >= 2 && _tflite.inputShape[1] > 0) {
        _inputSize = _tflite.inputShape[1];
      } else {
        _inputSize = 126;
      }
    } else {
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

      final declaredInput = (data['input_size'] as num?)?.toInt();
      if (declaredInput != null && declaredInput > 0) {
        _inputSize = declaredInput;
      } else if (_layers.isNotEmpty && _layers.first.w.isNotEmpty) {
        _inputSize = _layers.first.w.first.length;
      } else {
        _inputSize = 63;
      }
    }

    if (boundsAssetPath != null && _inputSize == 126) {
      try {
        final boundsRaw = await rootBundle.loadString(boundsAssetPath);
        final boundsMap = jsonDecode(boundsRaw) as Map<String, dynamic>;
        _oodBounds = AbjadOodBounds.fromJsonMap(boundsMap);
      } catch (_) {
        _oodBounds = null;
      }
    }
  }

  /// Menghitung distribusi probabilitas softmax seluruh kelas untuk vektor [features].
  List<double>? predictProbabilities(List<double> features) {
    if (!isReady || features.length != _inputSize) return null;

    if (_tflite.isReady) {
      return _tflite.run2D(features, _labels.length);
    }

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

    // softmax
    final maxV = x.reduce(max);
    final exps = x.map((v) => exp(v - maxV)).toList(growable: false);
    final total = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / total).toList(growable: false);
  }

  PredictionResult? predict(List<double> features) {
    final probs = predictProbabilities(features);
    if (probs == null) return null;

    final idx = List<int>.generate(probs.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));
    final best = idx.first;

    return PredictionResult(
      letter: _labels[best],
      confidence: probs[best],
      classIndex: best,
      top3: idx.take(3).map((i) => MapEntry(_labels[i], probs[i])).toList(),
    );
  }

  /// Memvalidasi prediksi BISINDO terhadap:
  /// 1) Hand-Count Gate (`handCount` 1 vs 2 tangan, masking probabilitas mentah tanpa
  ///    re-normalisasi softmax agar pose tidak dipaksa melonjak ke 100%).
  /// 2) Distance Gate OOD (`abjad_bounds.json`) bila aktif dan input 126 fitur.
  /// Identik dengan `predict_with_hand_gate()` di `abjad/04_test_realtime.py`.
  PredictionResult? predictWithHandGate(
    List<double> features, {
    int? handCount,
    bool handFilter = true,
    bool oodGate = true,
    double minConfidence = 0.60,
  }) {
    final probs = predictProbabilities(features);
    if (probs == null) return null;

    final sortedAll = List<int>.generate(probs.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));
    final rawIdx = sortedAll.first;
    final rawLetter = _labels[rawIdx];
    final rawConf = probs[rawIdx];

    var candIdx = rawIdx;
    var candLetter = rawLetter;
    var candConf = rawConf;
    var topIdxs = sortedAll;
    String? rejectReason;

    if (handFilter && (handCount == 1 || handCount == 2)) {
      final expected = SibiNormalizer.bisindoExpectedHands[rawLetter];
      if (expected != null && expected != handCount) {
        final allowedIdxs = <int>[
          for (var i = 0; i < _labels.length; i++)
            if (SibiNormalizer.bisindoExpectedHands[_labels[i]] == handCount) i,
        ]..sort((a, b) => probs[b].compareTo(probs[a]));

        if (allowedIdxs.isNotEmpty) {
          final filtIdx = allowedIdxs.first;
          final filtLetter = _labels[filtIdx];
          final filtConf = probs[filtIdx];
          topIdxs = allowedIdxs;

          if (filtConf >= minConfidence) {
            candIdx = filtIdx;
            candLetter = filtLetter;
            candConf = filtConf;
          } else {
            if (rawConf >= minConfidence) {
              rejectReason = expected == 2
                  ? 'Butuh 2 tangan ($rawLetter)'
                  : 'Khusus 1 tangan ($rawLetter)';
            }
            return PredictionResult(
              letter: filtLetter,
              confidence: filtConf,
              classIndex: filtIdx,
              top3: allowedIdxs
                  .take(3)
                  .map((i) => MapEntry(_labels[i], probs[i]))
                  .toList(),
              rejectReason: rejectReason,
            );
          }
        }
      }
    }

    if (oodGate &&
        _oodBounds != null &&
        _inputSize == 126 &&
        candConf >= minConfidence) {
      if (!_oodBounds!.isPoseInBounds(candLetter, features)) {
        return PredictionResult(
          letter: '?',
          confidence: 0.0,
          classIndex: -1,
          top3: const [],
          rejectReason: 'Pose luar batas ($candLetter)',
        );
      }
    }

    return PredictionResult(
      letter: candLetter,
      confidence: candConf,
      classIndex: candIdx,
      top3: topIdxs.take(3).map((i) => MapEntry(_labels[i], probs[i])).toList(),
      rejectReason: rejectReason,
    );
  }

  void close() {
    _tflite.close();
  }
}
