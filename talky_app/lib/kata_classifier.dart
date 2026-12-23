import 'dart:convert';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'sibi_classifier.dart';
import 'tflite_runner.dart';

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

/// 1D-CNN untuk Mode Kata BISINDO (20 kelas, input [30, 138]):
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
  Future<void>? _initFuture;

  bool get isReady =>
      _labels.isNotEmpty &&
      (_tflite.isReady || (_convBlocks.isNotEmpty && _denseLayers.isNotEmpty));
  int get sequenceLength => _sequenceLength;
  int get numFeatures => _numFeatures;
  List<String> get labels => List.unmodifiable(_labels);

  Future<void> init({
    String modelAssetPath = 'assets/model/talky_kata_1dcnn.tflite',
    String labelsAssetPath = 'assets/model/labels_kata.txt',
    String weightsAssetPath = 'assets/model/kata_weights.json',
  }) {
    if (isReady) return Future.value();
    _initFuture ??= _loadModel(
      modelAssetPath: modelAssetPath,
      labelsAssetPath: labelsAssetPath,
      weightsAssetPath: weightsAssetPath,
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
  PredictionResult? predict(List<List<double>> sequence) {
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
      return PredictionResult(
        letter: _labels[best],
        confidence: probs[best],
        classIndex: best,
        top3: idx.take(3).map((i) => MapEntry(_labels[i], probs[i])).toList(),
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

    return PredictionResult(
      letter: _labels[best],
      confidence: probs[best],
      classIndex: best,
      top3: idx.take(3).map((i) => MapEntry(_labels[i], probs[i])).toList(),
      normalizedEntropy: _computeNormalizedEntropy(probs),
    );
  }

  void close() {
    _tflite.close();
  }
}
