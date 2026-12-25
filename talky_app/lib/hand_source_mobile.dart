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
  static const MethodChannel _poseChannel =
      MethodChannel('talky/pose_landmarker');

  CameraController? _controller;
  HandLandmarkerPlugin? _plugin;
  int _numHands = 2;
  int _sensorOrientation = 0;
  bool _isDetecting = false;
  bool _streamActive = false;
  int _lastDetectMs = 0;
  List<List<double>> _latestHands = const [];
  bool _hasUnreadFrame = false;
  bool _poseReady = false;
  bool _poseInitStarted = false;
  bool _isDetectingPose = false;
  int _poseFrameCounter = 0;
  List<double>? _lastPoseMeta5;
  final Float64List _multiBuf = Float64List(135);
  Size _videoSize = Size.zero;

  static const int _minIntervalMs = 50;
  static const double _minHandSpan = 0.045;

  @override
  Future<void> preload() async {
    unawaited(_initPose());
  }

  Future<void> _initPose() async {
    if (!Platform.isAndroid || _poseReady || _poseInitStarted) return;
    _poseInitStarted = true;
    try {
      final ok = await _poseChannel.invokeMethod<bool>('init');
      _poseReady = ok == true;
      if (!_poseReady) _poseInitStarted = false;
    } catch (_) {
      _poseInitStarted = false;
    }
  }

  @override
  Future<void> setNumHands(int numHands) async {
    final target = numHands.clamp(1, 2);
    if (_numHands == target) return;
    _numHands = target;
    if (_plugin != null) {
      _plugin!.dispose();
      _plugin = _createPlugin(_numHands);
    }
  }

  HandLandmarkerPlugin _createPlugin(int numHands) {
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

    _plugin ??= _createPlugin(_numHands);
    unawaited(_initPose());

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
    await start(depan: depan);
  }

  void _onCameraImage(CameraImage image) {
    final controller = _controller;
    final plugin = _plugin;
    if (_isDetecting || !_streamActive || controller == null || plugin == null) {
      return;
    }

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    if (nowMs - _lastDetectMs < _minIntervalMs) return;

    _isDetecting = true;
    _lastDetectMs = nowMs;

    try {
      final hands = plugin.detect(
        image,
        _sensorOrientation,
      );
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
            // hand_landmarker mengembalikan koordinat di ruang sensor mentah (belum berotasi).
            // Putar searah jarum jam sebesar sensorOrientation agar selaras dengan tampilan potret.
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

      if (Platform.isAndroid &&
          _poseReady &&
          !_isDetectingPose &&
          image.planes.length >= 3) {
        final shouldRunPose =
            _lastPoseMeta5 == null || (_poseFrameCounter % 3 == 0);
        _poseFrameCounter++;
        if (shouldRunPose) {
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
            _detectPoseAsync(
              yBytes: yCopy,
              uBytes: uCopy,
              vBytes: vCopy,
              width: w,
              height: h,
              yRowStride: yRowStride,
              uvRowStride: uvRowStride,
              uvPixelStride: uvPixelStride,
              rotation: rot,
            ),
          );
        }
      }
    } catch (_) {
      // Abaikan frame yang gagal didekode agar stream tidak berhenti
    } finally {
      _isDetecting = false;
    }
  }

  Future<void> _detectPoseAsync({
    required Uint8List yBytes,
    required Uint8List uBytes,
    required Uint8List vBytes,
    required int width,
    required int height,
    required int yRowStride,
    required int uvRowStride,
    required int uvPixelStride,
    required int rotation,
  }) async {
    _isDetectingPose = true;
    try {
      final raw = await _poseChannel.invokeMethod<List<Object?>>(
        'detectPose',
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
        },
      );
      if (raw != null && raw.length >= 6 && _streamActive) {
        final vals =
            raw.map((e) => (e as num).toDouble()).toList(growable: false);
        final meta = SibiNormalizer.poseMeta5FromRawLandmarks(vals, rotation);
        if (meta != null) {
          _lastPoseMeta5 = meta;
        }
      }
    } catch (_) {
      // Pose opsional: abaikan error transien
    } finally {
      _isDetectingPose = false;
    }
  }

  Future<void> _stopCameraOnly() async {
    _streamActive = false;
    _isDetecting = false;
    _isDetectingPose = false;
    _poseFrameCounter = 0;
    _lastPoseMeta5 = null;
    _latestHands = const [];
    _hasUnreadFrame = false;
    _videoSize = Size.zero;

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
    _plugin?.dispose();
    _plugin = null;
    if (Platform.isAndroid && _poseReady) {
      _poseReady = false;
      _poseInitStarted = false;
      unawaited(_poseChannel.invokeMethod<void>('close').catchError((_) {}));
    }
  }

  @override
  Size get videoSize => _videoSize;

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
