import 'dart:convert';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'sibi_classifier.dart';
import 'sibi_normalizer.dart';
import 'tflite_runner.dart';

class _KataOodEntry {
  final double l2Th;
  final List<List<double>> protos;

  const _KataOodEntry({
    required this.l2Th,
    required this.protos,
  });
}

/// Profil OOD Gate (`kata_bounds.json`) berbasis 18D signature tangan rotasi-invarian
/// (Android & Web safe: hanya memakai fitur tangan 0..125 tanpa ketergantungan pose bahu).
class KataOodBounds {
  final int featureDim;
  final Map<String, _KataOodEntry> _entries;

  const KataOodBounds._({
    required this.featureDim,
    required Map<String, _KataOodEntry> entries,
  }) : _entries = entries;

  int get classCount => _entries.length;
  bool containsClass(String label) => _entries.containsKey(label);

  List<double>? prototypeSignature(String label, {int protoIndex = 0}) {
    final entry = _entries[label];
    if (entry == null || protoIndex < 0 || protoIndex >= entry.protos.length) {
      return null;
    }
    return List<double>.from(entry.protos[protoIndex], growable: false);
  }

  static KataOodBounds fromJsonMap(Map<String, dynamic> data) {
    final featureDim = (data['feature_dim'] as num?)?.toInt() ?? 18;
    final classes = (data['classes'] as List).cast<String>();
    final l2ThList = data['l2_th'] as List;
    final protosList = data['protos'] as List;

    final entries = <String, _KataOodEntry>{};
    for (var i = 0; i < classes.length; i++) {
      final th = (l2ThList[i] as num).toDouble();
      final rawProtos = protosList[i] as List;
      final protos = rawProtos
          .map(
            (row) => (row as List)
                .map((v) => (v as num).toDouble())
                .toList(growable: false),
          )
          .toList(growable: false);
      entries[classes[i]] = _KataOodEntry(l2Th: th, protos: protos);
    }
    return KataOodBounds._(featureDim: featureDim, entries: entries);
  }

  /// Menghitung 18D signature rotasi-invarian rata-rata frame aktif tangan 1 & tangan 2,
  /// identik dengan `seq_signature_18()` di `kata/03b_export_kata_bounds.py`.
  static List<double> computeSequenceSignature18(List<List<double>> sequence) {
    final h1Sum = List<double>.filled(9, 0.0);
    final h2Sum = List<double>.filled(9, 0.0);
    var h1Count = 0;
    var h2Count = 0;

    for (final frame in sequence) {
      if (frame.length < 126) continue;
      var h1Active = false;
      for (var i = 0; i < 63; i++) {
        if (frame[i].abs() > 1e-6) {
          h1Active = true;
          break;
        }
      }
      if (h1Active) {
        final sig1 = SibiNormalizer.handSignature63(frame.sublist(0, 63));
        for (var i = 0; i < 9; i++) {
          h1Sum[i] += sig1[i];
        }
        h1Count++;
      }

      var h2Active = false;
      for (var i = 63; i < 126; i++) {
        if (frame[i].abs() > 1e-6) {
          h2Active = true;
          break;
        }
      }
      if (h2Active) {
        final sig2 = SibiNormalizer.handSignature63(frame.sublist(63, 126));
        for (var i = 0; i < 9; i++) {
          h2Sum[i] += sig2[i];
        }
        h2Count++;
      }
    }

    final out = List<double>.filled(18, 0.0);
    if (h1Count > 0) {
      final inv1 = 1.0 / h1Count;
      for (var i = 0; i < 9; i++) {
        out[i] = h1Sum[i] * inv1;
      }
    }
    if (h2Count > 0) {
      final inv2 = 1.0 / h2Count;
      for (var i = 0; i < 9; i++) {
        out[9 + i] = h2Sum[i] * inv2;
      }
    }
    return out;
  }

  /// Mengecek apakah jarak L2 minimum signature 18D terhadap prototipe kelas [label]
  /// masih berada di dalam ambang wajar (`l2Th`).
  bool isSequenceInBounds(String label, List<List<double>> sequence) {
    final entry = _entries[label];
    if (entry == null || entry.protos.isEmpty) return true;
    final sig = computeSequenceSignature18(sequence);
    if (sig.length != featureDim) return true;

    var minDistSq = double.infinity;
    for (final proto in entry.protos) {
      if (proto.length != featureDim) continue;
      var distSq = 0.0;
      for (var i = 0; i < featureDim; i++) {
        final d = sig[i] - proto[i];
        distSq += d * d;
      }
      if (distSq < minDistSq) {
        minDistSq = distSq;
      }
    }
    if (!minDistSq.isFinite) return true;
    return sqrt(minDistSq) <= entry.l2Th;
  }
}

class _ConvBlock {
  final int inChannels;
  final int outChannels;
  final int kernelSize;
  final int poolSize;
  // Bobot rata per filter: [f][k * inChannels + c]
  final List<Float64List> w;
  final Float64List b;
  final Float64List bnScale;
  final Float64List bnOffset;

  _ConvBlock({
    required this.inChannels,
    required this.outChannels,
    required this.kernelSize,
    required this.poolSize,
    required this.w,
    required this.b,
    required this.bnScale,
    required this.bnOffset,
  });
}

class _DenseLayer {
  final int inFeatures;
  final int outFeatures;
  final List<Float64List> w; // [out][in]
  final Float64List b;
  final bool relu;

  _DenseLayer({
    required this.inFeatures,
    required this.outFeatures,
    required this.w,
    required this.b,
    required this.relu,
  });
}

/// 1D-CNN untuk Mode Kata BISINDO (21 kelas: 20 kata BISINDO + 1 kelas negatif BUKAN_ISYARAT, input [30, 138]):
/// - Di Android/iOS memakai `tflite_flutter` (`assets/model/talky_kata_1dcnn.tflite` + `labels_kata.txt`).
/// - Di Chrome Web / unit test memakai bobot JSON pure Dart (`assets/model/kata_weights.json`)
///   lengkap dengan `inputBnScale`/`inputBnOffset`.
class KataClassifier {
  final TfliteModelRunner _tflite = TfliteModelRunner();
  List<String> _labels = [];
  Float64List? _inputBnScale;
  Float64List? _inputBnOffset;
  List<_ConvBlock> _convBlocks = [];
  List<_DenseLayer> _denseLayers = [];
  int _sequenceLength = 30;
  int _numFeatures = 138;
  KataOodBounds? _oodBounds;
  Future<void>? _initFuture;

  bool get isReady =>
      _labels.isNotEmpty &&
      (_tflite.isReady || (_convBlocks.isNotEmpty && _denseLayers.isNotEmpty));
  int get sequenceLength => _sequenceLength;
  int get numFeatures => _numFeatures;
  List<String> get labels => List.unmodifiable(_labels);
  KataOodBounds? get oodBounds => _oodBounds;
  bool get hasOodBounds => _oodBounds != null;

  Future<void> init({
    String modelAssetPath = 'assets/model/talky_kata_1dcnn.tflite',
    String labelsAssetPath = 'assets/model/labels_kata.txt',
    String weightsAssetPath = 'assets/model/kata_weights.json',
    String boundsAssetPath = 'assets/model/kata_bounds.json',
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

  Future<void> _loadOodBounds(String boundsAssetPath) async {
    try {
      final rawBounds = await rootBundle.loadString(boundsAssetPath);
      final map = jsonDecode(rawBounds) as Map<String, dynamic>;
      _oodBounds = KataOodBounds.fromJsonMap(map);
    } catch (_) {
      _oodBounds = null;
    }
  }

  Future<void> _loadModel({
    required String modelAssetPath,
    required String labelsAssetPath,
    required String weightsAssetPath,
    required String boundsAssetPath,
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
        _numFeatures = _tflite.inputShape[2];
      }
      await _loadOodBounds(boundsAssetPath);
      return;
    }

    final raw = await rootBundle.loadString(weightsAssetPath);
    final data = jsonDecode(raw) as Map<String, dynamic>;

    _labels = (data['labels'] as List).cast<String>();
    _sequenceLength = (data['sequenceLength'] as num?)?.toInt() ?? 30;
    _numFeatures = (data['numFeatures'] as num?)?.toInt() ?? 138;
    final inSc = data['inputBnScale'] as List?;
    final inOff = data['inputBnOffset'] as List?;
    if (inSc != null && inOff != null && inSc.length == _numFeatures && inOff.length == _numFeatures) {
      _inputBnScale = Float64List.fromList(inSc.map((v) => (v as num).toDouble()).toList());
      _inputBnOffset = Float64List.fromList(inOff.map((v) => (v as num).toDouble()).toList());
    } else {
      _inputBnScale = null;
      _inputBnOffset = null;
    }

    _convBlocks = (data['convBlocks'] as List).map((blkMap) {
      final blk = blkMap as Map<String, dynamic>;
      final wRaw = blk['w'] as List; // [out][k][in]
      final outC = wRaw.length;
      final kernelSize = (wRaw.first as List).length;
      final inC = ((wRaw.first as List).first as List).length;

      final wFlat = List<Float64List>.generate(outC, (f) {
        final fList = Float64List(kernelSize * inC);
        final filterRaw = wRaw[f] as List;
        var pos = 0;
        for (var k = 0; k < kernelSize; k++) {
          final kRaw = filterRaw[k] as List;
          for (var c = 0; c < inC; c++) {
            fList[pos++] = (kRaw[c] as num).toDouble();
          }
        }
        return fList;
      });

      Float64List toFloatList(String key) => Float64List.fromList(
            (blk[key] as List).map((v) => (v as num).toDouble()).toList(),
          );

      return _ConvBlock(
        inChannels: inC,
        outChannels: outC,
        kernelSize: kernelSize,
        poolSize: (blk['poolSize'] as num).toInt(),
        w: wFlat,
        b: toFloatList('b'),
        bnScale: toFloatList('bnScale'),
        bnOffset: toFloatList('bnOffset'),
      );
    }).toList();

    _denseLayers = (data['denseLayers'] as List).map((dlMap) {
      final dl = dlMap as Map<String, dynamic>;
      final wRaw = dl['w'] as List; // [out][in]
      final outF = wRaw.length;
      final inF = (wRaw.first as List).length;

      final wRows = List<Float64List>.generate(outF, (j) {
        final row = wRaw[j] as List;
        return Float64List.fromList(
          row.map((v) => (v as num).toDouble()).toList(),
        );
      });

      final bVec = Float64List.fromList(
        (dl['b'] as List).map((v) => (v as num).toDouble()).toList(),
      );

      return _DenseLayer(
        inFeatures: inF,
        outFeatures: outF,
        w: wRows,
        b: bVec,
        relu: dl['relu'] as bool,
      );
    }).toList();

    await _loadOodBounds(boundsAssetPath);
  }

  static double _computeNormalizedEntropy(List<double> probs) {
    if (probs.length <= 1) return 0.0;
    var h = 0.0;
    for (final p in probs) {
      if (p > 1e-12) {
        h -= p * log(p);
      }
    }
    final denom = log(probs.length);
    if (denom <= 0.0) return 0.0;
    final norm = h / denom;
    if (norm < 0.0) return 0.0;
    if (norm > 1.0) return 1.0;
    return norm;
  }

  /// Menjalankan inferensi pada sekuens [sequenceLength] x [numFeatures].
  PredictionResult? predict(
    List<List<double>> sequence, {
    bool oodGate = true,
  }) {
    if (!isReady || sequence.length != _sequenceLength) return null;

    if (_tflite.isReady) {
      for (final frame in sequence) {
        if (frame.length != _numFeatures) return null;
      }
      final probs = _tflite.run3D(sequence, _labels.length);
      if (probs == null || probs.length != _labels.length) return null;
      final idx = List<int>.generate(probs.length, (i) => i)
        ..sort((a, b) => probs[b].compareTo(probs[a]));
      final best = idx.first;
      final bestLabel = _labels[best];
      final rejectReason = (oodGate &&
              _oodBounds != null &&
              !_oodBounds!.isSequenceInBounds(bestLabel, sequence))
          ? 'Gerakan luar batas ($bestLabel)'
          : null;
      return PredictionResult(
        letter: bestLabel,
        confidence: probs[best],
        classIndex: best,
        top3: idx.take(3).map((i) => MapEntry(_labels[i], probs[i])).toList(),
        rejectReason: rejectReason,
        normalizedEntropy: _computeNormalizedEntropy(probs),
      );
    }

    var curLen = _sequenceLength;
    var curChannels = _numFeatures;
    var x = Float64List(curLen * curChannels);
    for (var t = 0; t < curLen; t++) {
      final frame = sequence[t];
      if (frame.length != _numFeatures) return null;
      final base = t * curChannels;
      if (_inputBnScale != null && _inputBnOffset != null) {
        final sc = _inputBnScale!;
        final off = _inputBnOffset!;
        for (var c = 0; c < curChannels; c++) {
          x[base + c] = frame[c] * sc[c] + off[c];
        }
      } else {
        for (var c = 0; c < curChannels; c++) {
          x[base + c] = frame[c];
        }
      }
    }

    // 1. Blok Konvolusi 1D (padding="same", ReLU) -> BatchNorm -> MaxPooling1D(valid)
    for (final blk in _convBlocks) {
      final kSize = blk.kernelSize;
      final padLeft = kSize ~/ 2;
      final padRight = kSize - 1 - padLeft;
      final outC = blk.outChannels;
      final inC = blk.inChannels;
      final flatLen = kSize * inC;

      // Pre-pad once so all filters compute a single contiguous unrolled dot product
      final padded = Float64List((curLen + padLeft + padRight) * inC);
      padded.setRange(padLeft * inC, (padLeft + curLen) * inC, x);

      final convOut = Float64List(curLen * outC);
      final weights = blk.w;
      final bVec = blk.b;
      final scVec = blk.bnScale;
      final offVec = blk.bnOffset;

      for (var t = 0; t < curLen; t++) {
        final dstBase = t * outC;
        final pStart = t * inC;
        for (var f = 0; f < outC; f++) {
          final wf = weights[f];
          var sum = bVec[f];
          var c = 0;
          for (; c + 3 < flatLen; c += 4) {
            final p = pStart + c;
            sum += wf[c] * padded[p] +
                wf[c + 1] * padded[p + 1] +
                wf[c + 2] * padded[p + 2] +
                wf[c + 3] * padded[p + 3];
          }
          for (; c < flatLen; c++) {
            sum += wf[c] * padded[pStart + c];
          }
          final relu = sum > 0.0 ? sum : 0.0;
          convOut[dstBase + f] = relu * scVec[f] + offVec[f];
        }
      }

      final poolSize = blk.poolSize;
      final pooledLen = curLen ~/ poolSize;
      final pooled = Float64List(pooledLen * outC);
      for (var t = 0; t < pooledLen; t++) {
        final dstBase = t * outC;
        final srcBase0 = (t * poolSize) * outC;
        for (var f = 0; f < outC; f++) {
          var maxVal = convOut[srcBase0 + f];
          for (var p = 1; p < poolSize; p++) {
            final v = convOut[srcBase0 + p * outC + f];
            if (v > maxVal) maxVal = v;
          }
          pooled[dstBase + f] = maxVal;
        }
      }

      x = pooled;
      curLen = pooledLen;
      curChannels = outC;
    }

    // 2. GlobalAveragePooling1D sepanjang dimensi waktu
    var vec = Float64List(curChannels);
    for (var t = 0; t < curLen; t++) {
      final base = t * curChannels;
      for (var c = 0; c < curChannels; c++) {
        vec[c] += x[base + c];
      }
    }
    final invLen = 1.0 / curLen;
    for (var c = 0; c < curChannels; c++) {
      vec[c] *= invLen;
    }

    // 3. Dense layers
    for (final dl in _denseLayers) {
      final next = Float64List(dl.outFeatures);
      for (var j = 0; j < dl.outFeatures; j++) {
        final row = dl.w[j];
        var sum = dl.b[j];
        for (var i = 0; i < dl.inFeatures; i++) {
          sum += row[i] * vec[i];
        }
        next[j] = (dl.relu && sum < 0.0) ? 0.0 : sum;
      }
      vec = next;
    }

    // 4. Softmax
    var maxV = vec[0];
    for (var i = 1; i < vec.length; i++) {
      if (vec[i] > maxV) maxV = vec[i];
    }
    final probs = Float64List(vec.length);
    var total = 0.0;
    for (var i = 0; i < vec.length; i++) {
      final e = exp(vec[i] - maxV);
      probs[i] = e;
      total += e;
    }
    for (var i = 0; i < probs.length; i++) {
      probs[i] /= total;
    }

    final idx = List<int>.generate(probs.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));
    final best = idx.first;
    final bestLabel = _labels[best];
    final rejectReason = (oodGate &&
            _oodBounds != null &&
            !_oodBounds!.isSequenceInBounds(bestLabel, sequence))
        ? 'Gerakan luar batas ($bestLabel)'
        : null;

    return PredictionResult(
      letter: bestLabel,
      confidence: probs[best],
      classIndex: best,
      top3: idx.take(3).map((i) => MapEntry(_labels[i], probs[i])).toList(),
      rejectReason: rejectReason,
      normalizedEntropy: _computeNormalizedEntropy(probs),
    );
  }

  void close() {
    _tflite.close();
  }
}
