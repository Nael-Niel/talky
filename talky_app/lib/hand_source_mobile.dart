import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:hand_landmarker/hand_landmarker.dart';

import 'hand_source.dart';
import 'sibi_normalizer.dart';

class _MobileHandSource extends HandSource {
  static const MethodChannel _visionChannel = MethodChannel('talky/vision');

  CameraController? _controller;
  HandLandmarkerPlugin? _iosPlugin;
  int _numHands = 2;
  int _sensorOrientation = 0;
  bool _isDetecting = false;
  bool _streamActive = false;
  int _lastDetectMs = 0;
  List<List<double>> _latestHands = const [];
  bool _hasUnreadFrame = false;
  bool _visionReady = false;
  bool _visionInitStarted = false;
  int _poseFrameCounter = 0;
  List<double>? _lastPoseMeta5;
  final Float64List _multiBuf = Float64List(135);
  Size _videoSize = Size.zero;
  double? _latestLuma;
  int _lastLumaMs = 0;

  static const int _minIntervalMs = 45;
  static const double _minHandSpan = 0.045;
  static const int _lumaIntervalMs = 400;

  @override
  Future<void> preload() async {
    if (Platform.isAndroid) {
      unawaited(_initVision());
    }
  }

  Future<void> _initVision() async {
    if (!Platform.isAndroid || _visionReady || _visionInitStarted) return;
    _visionInitStarted = true;
    try {
      final ok = await _visionChannel.invokeMethod<bool>(
        'init',
        <String, Object>{'numHands': _numHands},
      );
      _visionReady = ok == true;
      if (!_visionReady) _visionInitStarted = false;
    } catch (_) {
      _visionInitStarted = false;
    }
  }

  @override
  Future<void> setNumHands(int numHands) async {
    final target = numHands.clamp(1, 2);
    if (_numHands == target) return;
    _numHands = target;
    if (Platform.isAndroid) {
      if (_visionReady) {
        try {
          await _visionChannel.invokeMethod<bool>(
            'init',
            <String, Object>{'numHands': _numHands},
          );
        } catch (_) {}
      }
      return;
    }
    if (_iosPlugin != null) {
      _iosPlugin!.dispose();
      _iosPlugin = _createIosPlugin(_numHands);
    }
  }

  HandLandmarkerPlugin _createIosPlugin(int numHands) {
    try {
      return HandLandmarkerPlugin.create(
        numHands: numHands,
        minHandDetectionConfidence: 0.70,
        delegate: HandLandmarkerDelegate.gpu,
      );
    } catch (_) {
      return HandLandmarkerPlugin.create(
        numHands: numHands,
        minHandDetectionConfidence: 0.70,
        delegate: HandLandmarkerDelegate.cpu,
      );
    }
  }

  @override
  Future<void> start({required bool depan}) async {
    if (!(Platform.isAndroid || Platform.isIOS)) {
      throw UnsupportedError(
          'Kamera native hanya tersedia di Android/iOS. Gunakan Chrome untuk desktop.');
    }

    await _stopCameraOnly();

    final cameras = await availableCameras();
    if (cameras.isEmpty) {
      throw StateError('Tidak ada kamera yang terdeteksi di perangkat.');
    }

    final targetDirection =
        depan ? CameraLensDirection.front : CameraLensDirection.back;
    final camera = cameras.firstWhere(
      (c) => c.lensDirection == targetDirection,
      orElse: () => cameras.first,
    );

    final controller = CameraController(
      camera,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );

    if (Platform.isAndroid) {
      unawaited(_initVision());
    } else {
      _iosPlugin ??= _createIosPlugin(_numHands);
    }

    await controller.initialize();
    _controller = controller;
    _sensorOrientation = controller.description.sensorOrientation;

    final ps = controller.value.previewSize;
    if (ps != null && ps.width > 0 && ps.height > 0) {
      final rotated = _sensorOrientation == 90 || _sensorOrientation == 270;
      _videoSize =
          rotated ? Size(ps.height, ps.width) : Size(ps.width, ps.height);
    }

    await controller.startImageStream(_onCameraImage);
    _streamActive = true;
  }

  @override
  Future<void> switchCamera({required bool depan}) async {
    await _stopCameraOnly();
    if (Platform.isAndroid && _visionReady) {
      _visionReady = false;
      _visionInitStarted = false;
      try {
        await _visionChannel.invokeMethod<void>('close');
      } catch (_) {}
    }
    await start(depan: depan);
  }

  void _onCameraImage(CameraImage image) {
    final controller = _controller;
    if (_isDetecting || !_streamActive || controller == null) {
      return;
    }

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    if (nowMs - _lastLumaMs >= _lumaIntervalMs && image.planes.isNotEmpty) {
      final yBytes = image.planes.first.bytes;
      if (yBytes.isNotEmpty) {
        var sum = 0;
        var count = 0;
        for (var i = 0; i < yBytes.length; i += 16) {
          sum += yBytes[i];
          count++;
        }
        if (count > 0) {
          _latestLuma = sum / count;
          _lastLumaMs = nowMs;
        }
      }
    }
    if (nowMs - _lastDetectMs < _minIntervalMs) return;

    if (Platform.isAndroid) {
      if (!_visionReady || image.planes.length < 3) return;
      _isDetecting = true;
      _lastDetectMs = nowMs;

      final runPose = _lastPoseMeta5 == null || (_poseFrameCounter % 4 == 0);
      _poseFrameCounter++;

      final yCopy = Uint8List.fromList(image.planes[0].bytes);
      final uCopy = Uint8List.fromList(image.planes[1].bytes);
      final vCopy = Uint8List.fromList(image.planes[2].bytes);
      final yRowStride = image.planes[0].bytesPerRow;
      final uvRowStride = image.planes[1].bytesPerRow;
      final uvPixelStride = image.planes[1].bytesPerPixel ?? 1;
      final w = image.width;
      final h = image.height;
      final rot = _sensorOrientation;

      unawaited(
        _detectFrameAsync(
          yBytes: yCopy,
          uBytes: uCopy,
          vBytes: vCopy,
          width: w,
          height: h,
          yRowStride: yRowStride,
          uvRowStride: uvRowStride,
          uvPixelStride: uvPixelStride,
          rotation: rot,
          runPose: runPose,
        ),
      );
      return;
    }

    final plugin = _iosPlugin;
    if (plugin == null) return;
    _isDetecting = true;
    _lastDetectMs = nowMs;
    try {
      final hands = plugin.detect(image, _sensorOrientation);
      if (hands.isEmpty) {
        _latestHands = const [];
      } else {
        final mapped = <List<double>>[];
        for (final h in hands.take(2)) {
          if (h.landmarks.length != 21) continue;
          final flat = <double>[];
          var minX = double.infinity;
          var maxX = double.negativeInfinity;
          var minY = double.infinity;
          var maxY = double.negativeInfinity;
          for (final lm in h.landmarks) {
            final rot = SibiNormalizer.rotateNormalizedPoint(
              lm.x,
              lm.y,
              _sensorOrientation,
            );
            if (rot.x < minX) minX = rot.x;
            if (rot.x > maxX) maxX = rot.x;
            if (rot.y < minY) minY = rot.y;
            if (rot.y > maxY) maxY = rot.y;
            flat.add(rot.x);
            flat.add(rot.y);
            flat.add(lm.z);
          }
          final spanX = maxX - minX;
          final spanY = maxY - minY;
          final span = spanX >= spanY ? spanX : spanY;
          if (span < _minHandSpan) continue;
          mapped.add(flat);
        }
        _latestHands = mapped;
      }
      _hasUnreadFrame = true;
    } catch (_) {
      // Abaikan frame yang gagal didekode agar stream tidak berhenti
    } finally {
      _isDetecting = false;
    }
  }

  Future<void> _detectFrameAsync({
    required Uint8List yBytes,
    required Uint8List uBytes,
    required Uint8List vBytes,
    required int width,
    required int height,
    required int yRowStride,
    required int uvRowStride,
    required int uvPixelStride,
    required int rotation,
    required bool runPose,
  }) async {
    try {
      final dynamic res = await _visionChannel.invokeMethod<dynamic>(
        'detectFrame',
        <String, Object>{
          'yBytes': yBytes,
          'uBytes': uBytes,
          'vBytes': vBytes,
          'width': width,
          'height': height,
          'yRowStride': yRowStride,
          'uvRowStride': uvRowStride,
          'uvPixelStride': uvPixelStride,
          'rotation': rotation,
          'runPose': runPose,
        },
      );
      if (!_streamActive || res == null) return;

      final List<double> buf;
      if (res is Float64List) {
        buf = res;
      } else if (res is List) {
        buf = res.map((e) => (e as num).toDouble()).toList(growable: false);
      } else {
        return;
      }
      if (buf.length < 136) return;

      final handCount = buf[0].round().clamp(0, 2);
      if (handCount == 0) {
        _latestHands = const [];
      } else {
        final mapped = <List<double>>[];
        for (var h = 0; h < handCount; h++) {
          final offset = 1 + h * 64;
          final flat = <double>[];
          var minX = double.infinity;
          var maxX = double.negativeInfinity;
          var minY = double.infinity;
          var maxY = double.negativeInfinity;
          for (var i = 0; i < 21; i++) {
            final base = offset + 1 + i * 3;
            final rx = buf[base];
            final ry = buf[base + 1];
            final rz = buf[base + 2];
            final rot = SibiNormalizer.rotateNormalizedPoint(rx, ry, rotation);
            if (rot.x < minX) minX = rot.x;
            if (rot.x > maxX) maxX = rot.x;
            if (rot.y < minY) minY = rot.y;
            if (rot.y > maxY) maxY = rot.y;
            flat.add(rot.x);
            flat.add(rot.y);
            flat.add(rz);
          }
          final spanX = maxX - minX;
          final spanY = maxY - minY;
          final span = spanX >= spanY ? spanX : spanY;
          if (span < _minHandSpan) continue;
          mapped.add(flat);
        }
        _latestHands = mapped;
      }
      _hasUnreadFrame = true;

      if (buf[129] > 0.5) {
        final raw6 = <double>[
          buf[130],
          buf[131],
          buf[132],
          buf[133],
          buf[134],
          buf[135],
        ];
        final meta = SibiNormalizer.poseMeta5FromRawLandmarks(raw6, rotation);
        if (meta != null) {
          _lastPoseMeta5 = meta;
        }
      }
    } catch (_) {
      // Abaikan error transien agar stream kamera tetap berjalan mulus
    } finally {
      _isDetecting = false;
    }
  }

  Future<void> _stopCameraOnly() async {
    _streamActive = false;
    _isDetecting = false;
    _poseFrameCounter = 0;
    _lastPoseMeta5 = null;
    _latestHands = const [];
    _hasUnreadFrame = false;
    _videoSize = Size.zero;
    _latestLuma = null;
    _lastLumaMs = 0;

    final controller = _controller;
    _controller = null;
    if (controller != null) {
      try {
        if (controller.value.isStreamingImages) {
          await controller.stopImageStream();
        }
      } catch (_) {}
      try {
        await controller.dispose();
      } catch (_) {}
    }
  }

  @override
  Future<void> stop() async {
    await _stopCameraOnly();
    _iosPlugin?.dispose();
    _iosPlugin = null;
    if (Platform.isAndroid && (_visionReady || _visionInitStarted)) {
      _visionReady = false;
      _visionInitStarted = false;
      unawaited(_visionChannel.invokeMethod<void>('close').catchError((_) {}));
    }
  }

  @override
  Size get videoSize => _videoSize;

  @override
  double? get frameLuma => _latestLuma;

  @override
  Widget buildPreview() {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return const SizedBox.shrink();
    }
    final ps = controller.value.previewSize;
    final rotated = _sensorOrientation == 90 || _sensorOrientation == 270;
    final w = (ps != null && ps.width > 0 && ps.height > 0)
        ? (rotated ? ps.height : ps.width)
        : 480.0;
    final h = (ps != null && ps.width > 0 && ps.height > 0)
        ? (rotated ? ps.width : ps.height)
        : 640.0;
    return SizedBox.expand(
      child: FittedBox(
        fit: BoxFit.cover,
        clipBehavior: Clip.hardEdge,
        child: SizedBox(
          width: w,
          height: h,
          child: CameraPreview(controller),
        ),
      ),
    );
  }

  @override
  List<double>? detect() => _latestHands.isNotEmpty ? _latestHands.first : null;

  @override
  List<double>? detectMulti() {
    if (_latestHands.isEmpty) return null;
    _multiBuf.fillRange(0, _multiBuf.length, 0.0);
    final count = _latestHands.length.clamp(0, 2);
    _multiBuf[0] = count.toDouble();
    for (var h = 0; h < count; h++) {
      final lm = _latestHands[h];
      if (lm.length < 63) continue;
      final offset = 1 + h * 64;
      _multiBuf[offset] = 0.0; // fallback posisi X pergelangan
      for (var i = 0; i < 63; i++) {
        _multiBuf[offset + 1 + i] = lm[i];
      }
    }
    _multiBuf[129] = _hasUnreadFrame ? 1.0 : 0.0;
    _hasUnreadFrame = false;
    final pm = _lastPoseMeta5;
    if (pm != null && pm.length >= 5) {
      for (var i = 0; i < 5; i++) {
        _multiBuf[130 + i] = pm[i];
      }
    }
    return _multiBuf;
  }
}

HandSource createHandSource() => _MobileHandSource();
