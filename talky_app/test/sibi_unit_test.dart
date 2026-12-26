import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:talky_app/hybrid_router.dart';
import 'package:talky_app/jz_detector.dart';
import 'package:talky_app/kata_classifier.dart';
import 'package:talky_app/sibi_classifier.dart';
import 'package:talky_app/sibi_normalizer.dart';
import 'package:talky_app/sibi_pipeline.dart';

class _FakeSibiClassifier extends SibiClassifier {
  int predictCallCount = 0;

  @override
  bool get isReady => true;

  @override
  PredictionResult? predict(List<double> normalized63) {
    if (normalized63.length != 63) return null;
    predictCallCount++;
    return PredictionResult(
      letter: 'A',
      confidence: 0.95,
      classIndex: 0,
      top3: const [MapEntry('A', 0.95)],
    );
  }
}

List<Landmark3D> _buatPoseZ({required double tipX, required double tipY}) {
  final pts = List.generate(
    21,
    (_) => const Landmark3D(x: 0.5, y: 0.5, z: 0.0),
  );
  pts[0] = const Landmark3D(x: 0.5, y: 0.7, z: 0.0); // wrist
  pts[9] = const Landmark3D(x: 0.5, y: 0.5, z: 0.0); // hand size
  pts[6] = const Landmark3D(x: 0.5, y: 0.55, z: 0.0); // index pip
  pts[8] = Landmark3D(x: tipX, y: tipY, z: 0.0); // index tip
  return pts;
}

void main() {
  group('SibiNormalizer Test', () {
    test('Normalisasi 21 landmark menghasilkan 63 float yang valid', () {
      final sampleLandmarks = List.generate(21, (i) {
        return Landmark3D(
          x: 0.1 * i,
          y: 0.2 * i,
          z: 0.05 * i,
        );
      });

      final normalized = SibiNormalizer.normalize(sampleLandmarks);
      expect(normalized, isNotNull);
      expect(normalized!.length, equals(63));

      // Titik 0 (pergelangan) harus bergeser ke (0, 0, 0)
      expect(normalized[0], equals(0.0));
      expect(normalized[1], equals(0.0));
      expect(normalized[2], equals(0.0));
    });

    test('Normalisasi invarian terhadap skala resolusi kamera', () {
      final base = List.generate(21, (i) {
        return Landmark3D(
          x: 0.2 + 0.015 * i,
          y: 0.3 + 0.02 * i,
          z: -0.005 * i,
        );
      });
      final scaled = base
          .map((p) => Landmark3D(x: p.x * 0.5, y: p.y * 0.5, z: p.z * 0.5))
          .toList();

      final normBase = SibiNormalizer.normalize(base)!;
      final normScaled = SibiNormalizer.normalize(scaled)!;

      for (int i = 0; i < 63; i++) {
        expect(normScaled[i], closeTo(normBase[i], 1e-6));
      }
    });

    test('Mengembalikan null jika landmark kurang dari 21 titik', () {
      final invalid = List.generate(15, (_) => const Landmark3D(x: 0, y: 0, z: 0));
      expect(SibiNormalizer.normalize(invalid), isNull);
    });

    test('rotateNormalizedPoint memutar koordinat sensor Android ke potret tegak', () {
      final r90 = SibiNormalizer.rotateNormalizedPoint(0.2, 0.3, 90);
      expect(r90.x, closeTo(0.7, 1e-6));
      expect(r90.y, closeTo(0.2, 1e-6));

      final r270 = SibiNormalizer.rotateNormalizedPoint(0.2, 0.3, 270);
      expect(r270.x, closeTo(0.3, 1e-6));
      expect(r270.y, closeTo(0.8, 1e-6));
    });
  });

  group('JzDetector Test', () {
    test('Inisialisasi JzDetector dengan nilai default', () {
      final detector = JzDetector();
      expect(detector.flipX, isFalse);
      expect(detector.current(), isNull);
      expect(detector.currentPose, isNull);
      expect(detector.activeTrail, isEmpty);
    });

    test('Deteksi pose jari J (kelingking up) dan Z (telunjuk up)', () {
      final detector = JzDetector();

      final ptsJ = List.generate(
        21,
        (_) => const Landmark3D(x: 0.5, y: 0.5, z: 0.0),
      );
      ptsJ[20] = const Landmark3D(x: 0.5, y: 0.1, z: 0.0);
      ptsJ[18] = const Landmark3D(x: 0.5, y: 0.4, z: 0.0);

      final poseJ = detector.getPose(ptsJ, 640, 480);
      expect(poseJ, equals('J'));

      final ptsZ = List.generate(
        21,
        (_) => const Landmark3D(x: 0.5, y: 0.5, z: 0.0),
      );
      ptsZ[8] = const Landmark3D(x: 0.5, y: 0.1, z: 0.0);
      ptsZ[6] = const Landmark3D(x: 0.5, y: 0.4, z: 0.0);

      final poseZ = detector.getPose(ptsZ, 640, 480);
      expect(poseZ, equals('Z'));
    });

    test('Deteksi gerak zig-zag huruf Z (kamera belakang flipX=false)', () {
      final detector = JzDetector(flipX: false);
      const w = 640.0;
      const h = 480.0;

      String? result;
      double t = 5.0;

      // 1. Kanan
      for (int i = 0; i < 5; i++) {
        result = detector.update(
          _buatPoseZ(tipX: 0.2 + (i * 0.08), tipY: 0.2),
          w,
          h,
          nowSec: t,
        );
        t += 0.04;
      }
      // 2. Serong kiri bawah
      for (int i = 1; i <= 5; i++) {
        result = detector.update(
          _buatPoseZ(tipX: 0.6 - (i * 0.08), tipY: 0.2 + (i * 0.06)),
          w,
          h,
          nowSec: t,
        );
        t += 0.04;
      }
      // 3. Kanan lagi
      for (int i = 1; i <= 5; i++) {
        result = detector.update(
          _buatPoseZ(tipX: 0.2 + (i * 0.08), tipY: 0.5),
          w,
          h,
          nowSec: t,
        );
        if (result != null) break;
        t += 0.04;
      }

      expect(result, equals('Z'));
      expect(detector.current(nowSec: t), equals('Z'));
    });

    test('Deteksi Z kamera depan (flipX=true) konsisten dengan koordinat mentah & trail', () {
      final detector = JzDetector(flipX: true);
      const w = 480.0;
      const h = 360.0;

      String? result;
      double t = 5.0;

      // Visual bergerak kanan (0.2 -> 0.52) di kamera mirror berarti x mentah turun (0.8 -> 0.48)
      for (int i = 0; i < 5; i++) {
        final rawX = 0.8 - (i * 0.08);
        result = detector.update(_buatPoseZ(tipX: rawX, tipY: 0.2), w, h, nowSec: t);
        // Sebelum selesai, activeTrailNormalized harus menyimpan x mentah yang sama (tanpa pre-mirror)
        expect(detector.activeTrailNormalized(w, h).last.dx, closeTo(rawX, 1e-6));
        t += 0.04;
      }
      for (int i = 1; i <= 5; i++) {
        result = detector.update(
          _buatPoseZ(tipX: 0.4 + (i * 0.08), tipY: 0.2 + (i * 0.06)),
          w,
          h,
          nowSec: t,
        );
        t += 0.04;
      }
      for (int i = 1; i <= 5; i++) {
        result = detector.update(
          _buatPoseZ(tipX: 0.8 - (i * 0.08), tipY: 0.5),
          w,
          h,
          nowSec: t,
        );
        if (result != null) break;
        t += 0.04;
      }

      expect(result, equals('Z'));
    });

    test('Deteksi gerak melengkung kail huruf J', () {
      final detector = JzDetector(flipX: false);
      const w = 640.0;
      const h = 480.0;

      final pts = List.generate(
        21,
        (_) => const Landmark3D(x: 0.5, y: 0.5, z: 0.0),
      );
      pts[0] = const Landmark3D(x: 0.5, y: 0.7, z: 0.0);
      pts[9] = const Landmark3D(x: 0.5, y: 0.5, z: 0.0);
      pts[18] = const Landmark3D(x: 0.5, y: 0.55, z: 0.0);

      String? result;
      double t = 5.0;

      // 1. Turun ke bawah
      for (int i = 0; i < 7; i++) {
        pts[20] = Landmark3D(x: 0.5, y: 0.2 + (i * 0.06), z: 0.0);
        result = detector.update(pts, w, h, nowSec: t);
        t += 0.04;
      }
      // 2. Melengkung ke kiri
      for (int i = 1; i <= 5; i++) {
        pts[20] = Landmark3D(x: 0.5 - (i * 0.07), y: 0.56, z: 0.0);
        result = detector.update(pts, w, h, nowSec: t);
        if (result != null) break;
        t += 0.04;
      }

      expect(result, equals('J'));
      expect(detector.current(nowSec: t), equals('J'));
    });
  });

  group('SibiPipeline Test', () {
    test('Membedakan fresh trigger J/Z, masa cooldown, dan fallback MLP statis', () {
      final fakeClassifier = _FakeSibiClassifier();
      final detector = JzDetector(flipX: false);
      final pipeline = SibiPipeline(
        mlpClassifier: fakeClassifier,
        jzDetector: detector,
      );
      const w = 480.0;
      const h = 360.0;

      PredictionResult? triggerRes;
      double t = 5.0;

      for (int i = 0; i < 5; i++) {
        final raw = _buatPoseZ(tipX: 0.2 + (i * 0.08), tipY: 0.2);
        triggerRes = pipeline.processFrame(
          rawLandmarks: raw,
          modelLandmarks: raw,
          frameWidth: w,
          frameHeight: h,
          nowSec: t,
        );
        t += 0.04;
      }
      for (int i = 1; i <= 5; i++) {
        final raw = _buatPoseZ(tipX: 0.6 - (i * 0.08), tipY: 0.2 + (i * 0.06));
        triggerRes = pipeline.processFrame(
          rawLandmarks: raw,
          modelLandmarks: raw,
          frameWidth: w,
          frameHeight: h,
          nowSec: t,
        );
        t += 0.04;
      }
      for (int i = 1; i <= 5; i++) {
        final raw = _buatPoseZ(tipX: 0.2 + (i * 0.08), tipY: 0.5);
        triggerRes = pipeline.processFrame(
          rawLandmarks: raw,
          modelLandmarks: raw,
          frameWidth: w,
          frameHeight: h,
          nowSec: t,
        );
        if (triggerRes != null && triggerRes.isFreshTrigger) break;
        t += 0.04;
      }

      // 1. Frame saat pola Z selesai -> fresh trigger
      expect(triggerRes, isNotNull);
      expect(triggerRes!.letter, equals('Z'));
      expect(triggerRes.classIndex, equals(25));
      expect(triggerRes.isDynamic, isTrue);
      expect(triggerRes.isFreshTrigger, isTrue);

      final callsBeforeCooldown = fakeClassifier.predictCallCount;

      // 2. Frame berikutnya di dalam masa cooldown (< 1.5 detik) -> tahan Z tanpa panggil MLP
      final staticHand = List.generate(
        21,
        (i) => Landmark3D(x: 0.1 * i, y: 0.2 * i, z: 0.0),
      );
      final cooldownRes = pipeline.processFrame(
        rawLandmarks: staticHand,
        modelLandmarks: staticHand,
        frameWidth: w,
        frameHeight: h,
        nowSec: t + 0.3,
      );
      expect(cooldownRes, isNotNull);
      expect(cooldownRes!.letter, equals('Z'));
      expect(cooldownRes.isDynamic, isTrue);
      expect(cooldownRes.isFreshTrigger, isFalse);
      expect(fakeClassifier.predictCallCount, equals(callsBeforeCooldown));

      // 3. Setelah cooldown berakhir (>= 1.5 detik) -> kembali ke klasifikasi statis MLP
      final staticRes = pipeline.processFrame(
        rawLandmarks: staticHand,
        modelLandmarks: staticHand,
        frameWidth: w,
        frameHeight: h,
        nowSec: t + JzDetector.cooldownSec + 0.1,
      );
      expect(staticRes, isNotNull);
      expect(staticRes!.letter, equals('A'));
      expect(staticRes.isDynamic, isFalse);
      expect(staticRes.isFreshTrigger, isFalse);
      expect(staticRes.isDrawing, isFalse);
      expect(fakeClassifier.predictCallCount, equals(callsBeforeCooldown + 1));
    });

    test('Motion gating menahan huruf statis (I/L) saat jari mulai menggambar J/Z', () {
      final fakeClassifier = _FakeSibiClassifier();
      final detector = JzDetector(flipX: false);
      final pipeline = SibiPipeline(
        mlpClassifier: fakeClassifier,
        jzDetector: detector,
      );
      const w = 480.0;
      const h = 360.0;
      double t = 5.0;

      // Pose Z diam -> tidak dianggap menggambar, MLP statis tetap berjalan
      final stillZ = _buatPoseZ(tipX: 0.2, tipY: 0.2);
      final stillRes = pipeline.processFrame(
        rawLandmarks: stillZ,
        modelLandmarks: stillZ,
        frameWidth: w,
        frameHeight: h,
        nowSec: t,
      );
      expect(stillRes, isNotNull);
      expect(stillRes!.isDrawing, isFalse);
      expect(stillRes.letter, equals('A'));
      final callsWhenStill = fakeClassifier.predictCallCount;

      // Mulai bergerak ke kanan -> langsung masuk isDrawing=true tanpa memanggil MLP statis
      t += 0.03;
      final movingZ = _buatPoseZ(tipX: 0.28, tipY: 0.2);
      final drawRes = pipeline.processFrame(
        rawLandmarks: movingZ,
        modelLandmarks: movingZ,
        frameWidth: w,
        frameHeight: h,
        nowSec: t,
      );
      expect(drawRes, isNotNull);
      expect(drawRes!.isDrawing, isTrue);
      expect(drawRes.letter, equals('Z'));
      expect(fakeClassifier.predictCallCount, equals(callsWhenStill));
    });
  });

  group('PredictionResult Test', () {
    test('PredictionResult dengan default top3 kosong', () {
      final res = PredictionResult(
        letter: 'J',
        confidence: 1.0,
        classIndex: 24,
      );
      expect(res.letter, equals('J'));
      expect(res.confidence, equals(1.0));
      expect(res.classIndex, equals(24));
      expect(res.top3, isEmpty);
      expect(res.isDynamic, isFalse);
      expect(res.isFreshTrigger, isFalse);
      expect(res.toString(), contains('Huruf: J (100.0%)'));
    });
  });

  group('Mode Kata (normalizeTwoHands & KataClassifier) Test', () {
    test('normalizeTwoHands mengisi slot kanan (0..62) dan kiri (63..125) sesuai konvensi', () {
      final handA = List.generate(
        21,
        (i) => Landmark3D(x: 0.7 + 0.01 * i, y: 0.3 + 0.01 * i, z: 0.0),
      );
      final handB = List.generate(
        21,
        (i) => Landmark3D(x: 0.2 + 0.01 * i, y: 0.3 + 0.02 * i, z: 0.0),
      );

      // 1 tangan kanan pengguna (label model 'Left') -> slot 0..62 terisi, 63..125 nol
      final onlyRight = SibiNormalizer.normalizeTwoHands([
        DetectedHand(landmarks: handA, handedness: 'Left'),
      ]);
      expect(onlyRight, isNotNull);
      expect(onlyRight!.length, equals(126));
      expect(onlyRight.sublist(0, 63).any((v) => v != 0.0), isTrue);
      expect(onlyRight.sublist(63, 126).every((v) => v == 0.0), isTrue);

      // 1 tangan kiri pengguna (label model 'Right') -> slot 0..62 nol, 63..125 terisi
      final onlyLeft = SibiNormalizer.normalizeTwoHands([
        DetectedHand(landmarks: handB, handedness: 'Right'),
      ]);
      expect(onlyLeft, isNotNull);
      expect(onlyLeft!.sublist(0, 63).every((v) => v == 0.0), isTrue);
      expect(onlyLeft.sublist(63, 126).any((v) => v != 0.0), isTrue);

      // 2 tangan tanpa label jelas ('?') -> dipisah berdasar X pergelangan (handA di kanan X=0.7)
      final twoUnknown = SibiNormalizer.normalizeTwoHands([
        DetectedHand(landmarks: handB, handedness: '?'),
        DetectedHand(landmarks: handA, handedness: '?'),
      ]);
      expect(twoUnknown, isNotNull);
      expect(twoUnknown!.sublist(0, 63), equals(onlyRight.sublist(0, 63)));
      expect(twoUnknown.sublist(63, 126), equals(onlyLeft.sublist(63, 126)));

      // Kosong -> null
      expect(SibiNormalizer.normalizeTwoHands(const []), isNull);
    });

    test('buildKataSequenceFeatures membentuk sekuens [T, 132] persis talky_common.py', () {
      List<Landmark3D> handWith({
        required double wx,
        required double wy,
        required double size,
      }) {
        return List.generate(21, (i) {
          if (i == 0) return Landmark3D(x: wx, y: wy, z: 0.0);
          return Landmark3D(x: wx + size * (i / 20.0), y: wy, z: 0.0);
        });
      }

      // Frame 0: tangan kanan di wx=0.2, scale=0.2; Frame 1: tangan kanan maju wx=0.4, scale=0.4
      // (tangan kiri kosong pada kedua frame -> slot kiri 63..125 & 129..131 harus 0)
      final f0 = SibiNormalizer.normalizeTwoHandsWithMeta([
        DetectedHand(
          landmarks: handWith(wx: 0.2, wy: 0.5, size: 0.2),
          handedness: 'Left',
        ),
      ]);
      final f1 = SibiNormalizer.normalizeTwoHandsWithMeta([
        DetectedHand(
          landmarks: handWith(wx: 0.4, wy: 0.5, size: 0.4),
          handedness: 'Left',
        ),
      ]);
      expect(f0, isNotNull);
      expect(f1, isNotNull);

      final seq = SibiNormalizer.buildKataSequenceFeatures([f0!, f1!]);
      expect(seq.length, equals(2));
      expect(seq[0].length, equals(138));
      expect(seq[1].length, equals(138));

      // mean_wx = 0.3, mean_wy = 0.5, mean_sc = 0.3
      // frame 0: dx = (0.2 - 0.3) / 0.3 = -1/3, dscale = ln(0.2 / 0.3)
      // frame 1: dx = (0.4 - 0.3) / 0.3 = +1/3, dscale = ln(0.4 / 0.3)
      expect(seq[0][126], closeTo(-1.0 / 3.0, 1e-6));
      expect(seq[0][127], closeTo(0.0, 1e-6));
      expect(seq[0][128], closeTo(math.log(0.2 / 0.3), 1e-6));
      expect(seq[1][126], closeTo(1.0 / 3.0, 1e-6));
      expect(seq[1][128], closeTo(math.log(0.4 / 0.3), 1e-6));
      // Slot tangan kiri gerak (129..131) nol karena tidak ada tangan kiri
      expect(seq[0].sublist(129, 132), everyElement(equals(0.0)));
      expect(seq[1].sublist(129, 132), everyElement(equals(0.0)));
      // Tanpa PoseLandmarker, fitur bahu & gap (132..137) nol
      expect(seq[0].sublist(132, 138), everyElement(equals(0.0)));
      expect(seq[1].sublist(132, 138), everyElement(equals(0.0)));

      // Uji dengan PoseLandmarker (bahu naik pada frame 1 -> sh_dy & sh_nose_dy negatif)
      final p0 = SibiNormalizer.normalizeTwoHandsWithMeta(
        [DetectedHand(landmarks: handWith(wx: 0.2, wy: 0.7, size: 0.2), handedness: 'Left')],
        poseMeta5: const [0.5, 0.50, 0.35, 0.25, 0.0],
      )!;
      final p1 = SibiNormalizer.normalizeTwoHandsWithMeta(
        [DetectedHand(landmarks: handWith(wx: 0.2, wy: 0.7, size: 0.2), handedness: 'Left')],
        poseMeta5: const [0.5, 0.40, 0.35, 0.25, 0.0],
      )!;
      final seqPose = SibiNormalizer.buildKataSequenceFeatures([p0, p1]);
      expect(seqPose[1][132], lessThan(-0.10));
      expect(seqPose[1][133], lessThan(-0.10));
    });

    test('KataClassifier memuat kata_weights.json (21 kelas, 138 fitur + inputBn) dan menjalankan inferensi 1D-CNN', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final kataClassifier = KataClassifier();
      await kataClassifier.init();

      expect(kataClassifier.isReady, isTrue);
      expect(kataClassifier.sequenceLength, equals(30));
      expect(kataClassifier.numFeatures, equals(138));
      expect(kataClassifier.labels.length, equals(21));
      expect(
        kataClassifier.labels,
        containsAll(['APA', 'BUKAN_ISYARAT', 'HALO', 'KAMU', 'MAAF', 'SELAMAT', 'TERIMA_KASIH', 'TULI']),
      );
      for (final removed in const [
        'AIR',
        'BELAJAR',
        'CARI',
        'DATANG',
        'HARI',
        'INGAT',
        'KELUARGA',
        'LAGI',
        'MAKAN',
        'MOTOR',
        'RUMAH',
      ]) {
        expect(kataClassifier.labels, isNot(contains(removed)));
      }

      final dummySeq = List.generate(
        30,
        (t) => List.generate(138, (f) => ((t + f) % 7) * 0.05),
      );
      final pred = kataClassifier.predict(dummySeq);
      expect(pred, isNotNull);
      expect(kataClassifier.labels, contains(pred!.letter));
      expect(pred.confidence, inInclusiveRange(0.0, 1.0));
      expect(pred.confidence, greaterThan(0.0));
      expect(pred.top3.length, equals(3));

      // Sekuens panjang salah harus mengembalikan null
      expect(kataClassifier.predict(dummySeq.sublist(0, 10)), isNull);
    });
  });

  group('HybridTranslationRouter & SmartTextComposer Test', () {
    List<Landmark3D> buatTangan({double dx = 0.0, double dy = 0.0}) {
      return List.generate(
        21,
        (i) => Landmark3D(
          x: 0.35 + 0.01 * (i % 5) + dx,
          y: 0.35 + 0.01 * (i ~/ 5) + dy,
          z: 0.0,
        ),
      );
    }

    HybridHandInput inputTangan({
      double dx = 0.0,
      double dy = 0.0,
      String handedness = 'Left',
    }) {
      final pts = buatTangan(dx: dx, dy: dy);
      return HybridHandInput(
        rawLandmarks: pts,
        modelLandmarks: pts,
        modelHandedness: handedness,
      );
    }

    test('Entry warm-up menahan deteksi awal ~240 ms setelah tangan masuk', () {
      var staticCalls = 0;
      final router = HybridTranslationRouter(
        predictStatic: (_) {
          staticCalls++;
          return PredictionResult(
            letter: 'A',
            confidence: 0.96,
            classIndex: 0,
            top3: const [MapEntry('A', 0.96), MapEntry('B', 0.02)],
          );
        },
        predictKata: (_) => null,
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      final hand = inputTangan();
      for (var t = 0; t <= 200; t += 40) {
        final step = router.processFrame(
          hands: [hand],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: t,
        );
        expect(step.liveStatus.phase, equals(HybridPhase.warmup));
        expect(step.commit, isNull);
      }
      expect(staticCalls, equals(0));
      expect(router.kataBufferLength, equals(0));

      final ready = router.processFrame(
        hands: [hand],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 260,
      );
      expect(ready.liveStatus.phase, equals(HybridPhase.stabilizingAbjad));
      expect(staticCalls, equals(1));
    });

    test('Motion gate & stabilisasi Abjad statis (550 ms, 3/4, >=0.78, pose I/L 800 ms, huruf kembar AA)', () {
      var currentLetter = 'A';
      var currentConf = 0.92;
      var kataPredictCalls = 0;

      final router = HybridTranslationRouter(
        predictStatic: (_) => PredictionResult(
          letter: currentLetter,
          confidence: currentConf,
          classIndex: 0,
          top3: [MapEntry(currentLetter, currentConf), const MapEntry('Z', 0.04)],
        ),
        predictKata: (_) {
          kataPredictCalls++;
          return null;
        },
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      // Lewati warm-up (0..320 ms)
      for (var t = 0; t <= 320; t += 40) {
        router.processFrame(
          hands: [inputTangan()],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: t,
        );
      }

      // Gerakan pindah jari/tangan -> ditahan oleh Motion Gate, buffer kata mulai terisi tapi tak mengunci huruf
      for (var i = 1; i <= 6; i++) {
        final step = router.processFrame(
          hands: [inputTangan(dx: 0.03 * i)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: 320 + i * 35,
        );
        expect(step.commit, isNull);
        expect(step.liveStatus.phase, equals(HybridPhase.bufferingKata));
      }
      expect(router.kataBufferLength, equals(6));

      // Berhenti stabil pada 'A' sejak frame steady ke-1 (t=600) -> _kataBuffer dikosongkan
      var now = 560;
      HybridStepResult? last;
      for (var i = 0; i < 6; i++) {
        now += 40;
        last = router.processFrame(
          hands: [inputTangan(dx: 0.18)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      expect(router.kataBufferLength, equals(0));
      expect(kataPredictCalls, equals(0));
      expect(last!.liveStatus.phase, equals(HybridPhase.stabilizingAbjad));
      expect(last.commit, isNull);

      // Saat total pose steady ~400 ms (< 550 ms) belum mengunci, progress > 0
      now += 160;
      final mid = router.processFrame(
        hands: [inputTangan(dx: 0.18)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(mid.commit, isNull);
      expect(mid.liveStatus.progress, greaterThan(0.0));
      expect(mid.liveStatus.progress, lessThan(1.0));

      // Lewati tahanMs (550 ms) -> kunci 'A'
      now += 250;
      final locked = router.processFrame(
        hands: [inputTangan(dx: 0.18)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(locked.commit?.token, equals('A'));
      expect(router.composer.text, equals('A'));

      // Relaksasi 4 frame netral (< ambang 0.78), lalu tahan 'A' lagi -> huruf kembar "AA"
      currentConf = 0.50;
      for (var i = 0; i < 4; i++) {
        now += 40;
        router.processFrame(
          hands: [inputTangan(dx: 0.18)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      currentConf = 0.92;
      for (var i = 0; i < 4; i++) {
        now += 40;
        router.processFrame(
          hands: [inputTangan(dx: 0.18)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      now += 500;
      final secondA = router.processFrame(
        hands: [inputTangan(dx: 0.18)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(secondA.commit?.token, equals('A'));
      expect(router.composer.text, equals('AA'));

      // Huruf awal J/Z ('I') butuh tahanPoseGerakMs (800 ms):
      currentLetter = 'I';
      for (var i = 0; i < 4; i++) {
        now += 40;
        router.processFrame(
          hands: [inputTangan(dx: 0.18)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      now += 500;
      final earlyI = router.processFrame(
        hands: [inputTangan(dx: 0.18)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(earlyI.commit, isNull); // ~620 ms belum cukup untuk 'I' (butuh 800 ms)
      now += 250;
      final lockedI = router.processFrame(
        hands: [inputTangan(dx: 0.18)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(lockedI.commit?.token, equals('I'));
    });

    test('Jalur Kata 2-Tangan & 1-Tangan menolak diam/margin rendah dan mengunci gerakan valid', () {
      var mockKataPred = PredictionResult(
        letter: 'TERIMA_KASIH',
        confidence: 0.88,
        classIndex: 25,
        top3: const [
          MapEntry('TERIMA_KASIH', 0.88),
          MapEntry('MAAF', 0.08),
          MapEntry('TOLONG', 0.04),
        ],
      );

      final router = HybridTranslationRouter(
        predictStatic: (_) => null,
        predictKata: (_) => mockKataPred,
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      var now = 0;
      // Warm-up 2 tangan (0..360 ms)
      for (var i = 0; i < 10; i++) {
        now = i * 40;
        router.processFrame(
          hands: [
            inputTangan(dx: 0.2, handedness: 'Left'),
            inputTangan(dx: -0.2, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }

      // 1. 2 tangan diam (32 frame tanpa gerak) -> ditolak oleh syarat energi gerak window 30 frame
      for (var i = 0; i < 35; i++) {
        now += 35;
        final step = router.processFrame(
          hands: [
            inputTangan(dx: 0.2, handedness: 'Left'),
            inputTangan(dx: -0.2, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(step.commit, isNull);
        if (i >= 29) {
          expect(step.liveStatus.isMoving, isFalse);
        }
      }

      // 2. 2 tangan bergerak aktif, tapi margin top1-top2 rendah (0.14 < 0.20) -> ditolak
      mockKataPred = PredictionResult(
        letter: 'TERIMA_KASIH',
        confidence: 0.80,
        classIndex: 17,
        top3: const [
          MapEntry('TERIMA_KASIH', 0.80),
          MapEntry('MAAF', 0.66),
        ],
      );
      for (var i = 0; i < 36; i++) {
        now += 35;
        final shift = ((i % 10) - 5).abs() * 0.03;
        final step = router.processFrame(
          hands: [
            inputTangan(dx: 0.2 + shift, handedness: 'Left'),
            inputTangan(dx: -0.2 - shift, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(step.commit, isNull);
      }

      // 3. 2 tangan bergerak dengan confidence >= 0.74 & margin >= 0.20 -> mengunci kata setelah 2 suara
      mockKataPred = PredictionResult(
        letter: 'TERIMA_KASIH',
        confidence: 0.86,
        classIndex: 17,
        top3: const [
          MapEntry('TERIMA_KASIH', 0.86),
          MapEntry('MAAF', 0.10),
        ],
      );
      HybridStepResult? wordCommit;
      for (var i = 0; i < 5; i++) {
        now += 35;
        final shift = (i.isEven ? 0.03 : -0.03);
        final res = router.processFrame(
          hands: [
            inputTangan(dx: 0.2 + shift, handedness: 'Left'),
            inputTangan(dx: -0.2 - shift, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) wordCommit = res;
      }
      expect(wordCommit?.commit?.token, equals('TERIMA_KASIH'));
      expect(router.composer.text, equals('TERIMA KASIH '));

      // Lewati cooldown kata 900 ms dan verifikasi Kata 1 tangan (perlu conf >= 0.76 & margin >= 0.22)
      now += 1000;
      mockKataPred = PredictionResult(
        letter: 'HALO',
        confidence: 0.72, // < 0.76 -> harus ditolak pada 1 tangan
        classIndex: 5,
        top3: const [MapEntry('HALO', 0.72), MapEntry('APA', 0.10)],
      );
      for (var i = 0; i < 36; i++) {
        now += 35;
        final wave = (i.isEven ? 0.03 : -0.03);
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.1 + wave)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(res.commit, isNull);
      }

      mockKataPred = PredictionResult(
        letter: 'HALO',
        confidence: 0.91,
        classIndex: 9,
        top3: const [MapEntry('HALO', 0.91), MapEntry('APA', 0.05)],
      );
      HybridStepResult? singleHandCommit;
      for (var i = 0; i < 5; i++) {
        now += 35;
        final wave = (i.isEven ? 0.03 : -0.03);
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.1 + wave)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) singleHandCommit = res;
      }
      expect(singleHandCommit?.commit?.token, equals('HALO'));
      expect(router.composer.text, equals('TERIMA KASIH HALO '));
    });

    test('Huruf dinamis J/Z menulis langsung dan mengosongkan buffer kata', () {
      var modeJz = 'none';
      final router = HybridTranslationRouter(
        predictStatic: (_) => null,
        predictKata: (_) => null,
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) {
          if (rawLandmarks == null) return null;
          if (modeJz == 'drawing') {
            return PredictionResult(
              letter: 'J',
              confidence: 0,
              classIndex: 24,
              isDrawing: true,
            );
          }
          if (modeJz == 'trigger') {
            return PredictionResult(
              letter: 'J',
              confidence: 1.0,
              classIndex: 24,
              top3: const [MapEntry('J', 1.0)],
              isDynamic: true,
              isFreshTrigger: true,
            );
          }
          return null;
        },
      );

      for (var t = 0; t <= 360; t += 40) {
        router.processFrame(
          hands: [inputTangan()],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: t,
        );
      }

      // Isi buffer gerak sedikit sebelum mulai menggambar J
      var now = 400;
      for (var i = 1; i <= 5; i++) {
        now += 35;
        router.processFrame(
          hands: [inputTangan(dx: 0.03 * i)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      expect(router.kataBufferLength, equals(5));

      modeJz = 'drawing';
      now += 35;
      final drawing = router.processFrame(
        hands: [inputTangan(dx: 0.2)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(drawing.liveStatus.phase, equals(HybridPhase.drawingJz));
      expect(router.kataBufferLength, equals(0));

      modeJz = 'trigger';
      now += 35;
      final trigger = router.processFrame(
        hands: [inputTangan(dx: 0.22)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(trigger.commit?.token, equals('J'));
      expect(router.composer.text, equals('J'));
      expect(router.kataBufferLength, equals(0));
    });

    test('Kata sekali gerakan (1-shot 15-17 frame + resampling 30 + jeda akhir & overlap 1<->2 tangan) langsung terkunci', () {
      var seenSeqLens = <int>[];
      var seenFeatLens = <int>[];
      final router = HybridTranslationRouter(
        predictStatic: (_) => null,
        predictKata: (seq) {
          seenSeqLens.add(seq.length);
          if (seq.isNotEmpty) seenFeatLens.add(seq.first.length);
          return PredictionResult(
            letter: 'TERIMA_KASIH',
            confidence: 0.96,
            classIndex: 25,
            top3: const [
              MapEntry('TERIMA_KASIH', 0.96),
              MapEntry('MAAF', 0.02),
            ],
          );
        },
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      var now = 0;
      // Lewati warm-up (~300 ms)
      for (var i = 0; i < 9; i++) {
        now = i * 40;
        router.processFrame(
          hands: [inputTangan(dx: 0.1, handedness: 'Left')],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }

      // 20 frame tangan diam dulu sebelum mulai gerakan (pre-roll diam harus dipangkas otomatis)
      for (var i = 0; i < 20; i++) {
        now += 40;
        router.processFrame(
          hands: [
            inputTangan(dx: 0.1, handedness: 'Left'),
            inputTangan(dx: -0.1, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      expect(router.kataBufferLength, lessThanOrEqualTo(4));

      // Lakukan 1 kali gerakan TERIMA_KASIH (~14 frame bergerak + overlap 1<->2 tangan lalu berhenti 1 frame)
      HybridStepResult? commitOneShot;
      for (var i = 0; i < 14; i++) {
        now += 45;
        final forward = i * 0.025;
        final hands = (i >= 4 && i <= 6)
            // Simulasikan 1 tangan sempat terlepas/overlap di depan dagu saat 2-tangan TERIMA_KASIH
            ? [inputTangan(dx: 0.1 + forward, handedness: 'Left')]
            : [
                inputTangan(dx: 0.1 + forward, handedness: 'Left'),
                inputTangan(dx: -0.1 - forward * 0.5, handedness: 'Right'),
              ];
        final res = router.processFrame(
          hands: hands,
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) commitOneShot = res;
      }

      // Berhenti sebentar di posisi akhir gerakan (settle) -> langsung mengunci tanpa perlu mengulang gerakan
      for (var i = 0; i < 3 && commitOneShot == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.45, handedness: 'Left')],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) commitOneShot = res;
      }

      expect(seenSeqLens, isNotEmpty);
      expect(seenSeqLens.every((len) => len == 30), isTrue);
      expect(seenFeatLens, isNotEmpty);
      expect(seenFeatLens.every((len) => len == 138), isTrue);
      expect(commitOneShot?.commit?.token, equals('TERIMA_KASIH'));
      expect(router.composer.text, equals('TERIMA KASIH '));

      // Uji juga 1 tangan sekali gerakan (15 frame) -> terkunci dalam 1 gerakan tanpa 30 frame mentah
      now += 1600;
      HybridStepResult? singleShot1Hand;
      for (var i = 0; i < 18 && singleShot1Hand == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.1 + i * 0.028)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) singleShot1Hand = res;
      }
      expect(singleShot1Hand?.commit?.token, equals('TERIMA_KASIH'));
      expect(router.composer.text, equals('TERIMA KASIH TERIMA KASIH '));
    });

    test('SELAMAT gerak dorong maju ke kamera (ekspansi skala 9 frame, conf 0.78) terkunci dalam sekali gerak', () {
      final router = HybridTranslationRouter(
        predictStatic: (_) => null,
        predictKata: (_) => PredictionResult(
          letter: 'SELAMAT',
          confidence: 0.80,
          classIndex: 12,
          top3: const [
            MapEntry('SELAMAT', 0.80),
            MapEntry('TERIMA_KASIH', 0.12),
          ],
        ),
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      HybridHandInput handScale(double scale) {
        final pts = List.generate(21, (i) {
          if (i == 0) return const Landmark3D(x: 0.5, y: 0.55, z: 0.0);
          return Landmark3D(
            x: 0.5 + scale * (0.04 * (i % 5) - 0.08),
            y: 0.55 - scale * (0.25 * (1 + i ~/ 5)),
            z: 0.0,
          );
        });
        return HybridHandInput(
          rawLandmarks: pts,
          modelLandmarks: pts,
          modelHandedness: 'Left',
        );
      }

      var now = 0;
      for (var i = 0; i < 9; i++) {
        now = i * 40;
        router.processFrame(
          hands: [handScale(0.20)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }

      // 9 frame gerak mendorong tangan ke arah kamera (wrist tetap di tengah, skala membesar 0.20 -> 0.47)
      HybridStepResult? selamatCommit;
      for (var i = 1; i <= 9 && selamatCommit == null; i++) {
        now += 50;
        final res = router.processFrame(
          hands: [handScale(0.20 + i * 0.03)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) selamatCommit = res;
      }

      expect(selamatCommit?.commit?.token, equals('SELAMAT'));
      expect(router.composer.text, equals('SELAMAT '));
    });

    test('SmartTextComposer merangkai campuran Kata + Abjad ("SAYA NATHAN") & spasi otomatis saat jeda tangan', () {
      final router = HybridTranslationRouter(
        predictStatic: (_) => null,
        predictKata: (_) => null,
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      router.composer.appendCommit(
        const HybridCommit(kind: CommitKind.kata, token: 'SAYA'),
      );
      for (final ch in ['N', 'A', 'T', 'H', 'A', 'N']) {
        router.composer.appendCommit(
          HybridCommit(kind: CommitKind.abjad, token: ch),
        );
      }
      expect(router.composer.text, equals('SAYA NATHAN'));

      // Tangan muncul sesaat di t=1000 lalu hilang di t=1040 -> spasi otomatis di >1350 ms
      router.processFrame(
        hands: [inputTangan()],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 1000,
      );
      final beforeDelay = router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 1800,
      );
      expect(beforeDelay.autoSpaceAdded, isFalse);
      expect(router.composer.text, equals('SAYA NATHAN'));

      final afterDelay = router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 2450,
      );
      expect(afterDelay.autoSpaceAdded, isTrue);
      expect(router.composer.text, equals('SAYA NATHAN '));

      // Pemanggilan ulang tidak menambah spasi ganda
      final repeatEmpty = router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 3000,
      );
      expect(repeatEmpty.autoSpaceAdded, isFalse);
      expect(router.composer.text, equals('SAYA NATHAN '));
    });

    test('HybridTranslationRouter BISINDO 2-tangan memisahkan Diam (Abjad 126D) vs Gerak (Kata 132D)', () {
      var mockKataPred = PredictionResult(
        letter: 'TERIMA_KASIH',
        confidence: 0.90,
        classIndex: 17,
        top3: const [
          MapEntry('TERIMA_KASIH', 0.90),
          MapEntry('MAAF', 0.04),
        ],
      );
      var seenStaticHandCounts = <int>[];
      var seenStaticLens = <int>[];

      final router = HybridTranslationRouter(
        config: const HybridRouterConfig(poseGerakAwal: {'I'}),
        predictStaticMulti: (features126, {required int handCount}) {
          seenStaticHandCounts.add(handCount);
          seenStaticLens.add(features126.length);
          if (handCount == 2) {
            return PredictionResult(
              letter: 'A',
              confidence: 0.95,
              classIndex: 0,
              top3: const [MapEntry('A', 0.95), MapEntry('B', 0.02)],
            );
          }
          return PredictionResult(
            letter: 'C',
            confidence: 0.12,
            classIndex: 2,
            top3: const [MapEntry('C', 0.12)],
            rejectReason: 'Butuh 2 tangan (A)',
          );
        },
        predictKata: (_) => mockKataPred,
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      var now = 0;
      // 1. Lewati warm-up dengan 2 tangan
      for (var i = 0; i < 8; i++) {
        now = i * 40;
        router.processFrame(
          hands: [
            inputTangan(dx: 0.2, handedness: 'Left'),
            inputTangan(dx: -0.2, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }

      // 2. 2 tangan diam stabil -> harus mengunci Abjad BISINDO 'A' (bukan Kata)
      HybridStepResult? abjad2HCommit;
      for (var i = 0; i < 18 && abjad2HCommit == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [
            inputTangan(dx: 0.2, handedness: 'Left'),
            inputTangan(dx: -0.2, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) abjad2HCommit = res;
      }
      expect(seenStaticHandCounts, contains(2));
      expect(seenStaticLens.every((l) => l == 126), isTrue);
      expect(abjad2HCommit?.commit?.kind, equals(CommitKind.abjad));
      expect(abjad2HCommit?.commit?.token, equals('A'));
      expect(router.composer.text, equals('A'));

      // 3. 1 tangan ditolak Hand-Count Gate -> tampilkan hint, tidak mengunci
      now += 45;
      final rejected1H = router.processFrame(
        hands: [inputTangan(dx: 0.2, handedness: 'Left')],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(rejected1H.commit, isNull);
      expect(rejected1H.liveStatus.hint, equals('Butuh 2 tangan (A)'));

      // 4. 2 tangan bergerak aktif -> beralih ke Kata dan mengunci TERIMA_KASIH
      HybridStepResult? kata2HCommit;
      for (var i = 1; i <= 14 && kata2HCommit == null; i++) {
        now += 45;
        final shift = i * 0.025;
        final res = router.processFrame(
          hands: [
            inputTangan(dx: 0.2 + shift, handedness: 'Left'),
            inputTangan(dx: -0.2 - shift * 0.6, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) kata2HCommit = res;
      }
      expect(kata2HCommit?.commit?.kind, equals(CommitKind.kata));
      expect(kata2HCommit?.commit?.token, equals('TERIMA_KASIH'));
      expect(router.composer.text, equals('A TERIMA KASIH '));
    });

    test('Mode Kata -> auto-switch instan ke Abjad saat pose Abjad valid, lalu isolasi total di Mode Abjad', () {
      var staticLetter = 'A';
      var staticValid = false;
      final router = HybridTranslationRouter(
        initialMode: DetectionMode.kata,
        predictStaticMulti: (_, {required int handCount}) {
          if (!staticValid) {
            return PredictionResult(
              letter: '?',
              confidence: 0.0,
              classIndex: -1,
              rejectReason: 'Pose luar batas',
            );
          }
          return PredictionResult(
            letter: staticLetter,
            confidence: 0.94,
            classIndex: staticLetter == 'A' ? 0 : 1,
            top3: [MapEntry(staticLetter, 0.94), const MapEntry('C', 0.02)],
          );
        },
        predictKata: (_) => PredictionResult(
          letter: 'TERIMA_KASIH',
          confidence: 0.92,
          classIndex: 17,
          top3: const [
            MapEntry('TERIMA_KASIH', 0.92),
            MapEntry('MAAF', 0.03),
          ],
        ),
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      var now = 0;
      for (var i = 0; i < 8; i++) {
        now = i * 40;
        router.processFrame(
          hands: [inputTangan(dx: 0.1)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      expect(router.mode, equals(DetectionMode.kata));

      // 1. Pose non-Abjad (ditolak OOD) tetap di Mode Kata dan langsung mengunci Kata saat bergerak
      HybridStepResult? kataCommit;
      for (var i = 1; i <= 12 && kataCommit == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.1 + i * 0.025)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) kataCommit = res;
      }
      expect(router.mode, equals(DetectionMode.kata));
      expect(kataCommit?.commit?.token, equals('TERIMA_KASIH'));

      // 2. Selama masa cooldown Kata, pose diam 'A' TIDAK boleh langsung membajak Mode Kata -> Abjad
      staticValid = true;
      staticLetter = 'A';
      for (var i = 0; i < 6; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.35)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(res.modeSwitchedTo, isNull);
        expect(router.mode, equals(DetectionMode.kata));
      }

      // 3. Setelah cooldown selesai, tahan pose Abjad valid 'A' 2 frame belum pindah;
      //    setelah 5 frame konsisten baru pindah otomatis ke Mode Abjad
      now += 1000;
      DetectionMode? switched;
      for (var i = 0; i < 2; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.35)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(res.modeSwitchedTo, isNull);
      }
      for (var i = 0; i < 4 && switched == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.35)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.modeSwitchedTo != null) switched = res.modeSwitchedTo;
      }
      expect(switched, equals(DetectionMode.abjad));
      expect(router.mode, equals(DetectionMode.abjad));

      // Tahan 'A' -> terkunci
      HybridStepResult? commitA;
      for (var i = 0; i < 18 && commitA == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.35)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) commitA = res;
      }
      expect(commitA?.commit?.token, equals('A'));

      // 3. Di Mode Abjad, gerak pindah huruf (12 frame) TIDAK mengisi buffer Kata sama sekali
      staticLetter = 'B';
      for (var i = 1; i <= 12; i++) {
        now += 40;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.35 + i * 0.025)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(res.commit, isNull);
        expect(router.kataBufferLength, equals(0));
      }

      // 4. Tap manual kembali ke Kata -> masuk grace period agar tidak langsung mantul ke Abjad
      router.setMode(DetectionMode.kata, nowMs: now);
      expect(router.mode, equals(DetectionMode.kata));
      for (var i = 0; i < 6; i++) {
        now += 45;
        router.processFrame(
          hands: [inputTangan(dx: 0.65)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      expect(router.mode, equals(DetectionMode.kata));
    });

    test('Mode Kata merangkai kalimat (SELAMAT -> PAGI) tanpa duplikat diam & lepas cooldown saat tangan turun', () {
      var mockKataWord = 'SELAMAT';
      final router = HybridTranslationRouter(
        initialMode: DetectionMode.kata,
        config: const HybridRouterConfig(
          graceHilangMs: 350,
          kataMinFrames: 16,
          kataJendelaSuara: 3,
          kataMinSuara: 3,
          kataCooldownMs: 1000,
          autoSwitchKataToAbjad: false,
        ),
        predictStaticMulti: (_, {required int handCount}) => null,
        predictKata: (_) => PredictionResult(
          letter: mockKataWord,
          confidence: 0.94,
          classIndex: mockKataWord == 'SELAMAT' ? 12 : 10,
          top3: [
            MapEntry(mockKataWord, 0.94),
            const MapEntry('HALO', 0.02),
          ],
        ),
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      var now = 0;
      for (var i = 0; i < 8; i++) {
        now = i * 40;
        router.processFrame(
          hands: [inputTangan(dx: 0.1)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }

      // 1. Kata pertama: SELAMAT (18 frame bergerak)
      HybridStepResult? commit1;
      for (var i = 1; i <= 20 && commit1 == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.1 + i * 0.02)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) commit1 = res;
      }
      expect(commit1?.commit?.token, equals('SELAMAT'));
      expect(router.composer.text, equals('SELAMAT '));

      // 2. Setelah cooldown lewat, tangan diam 25 frame di layar -> TIDAK boleh menumpuk SELAMAT ganda
      now += 1050;
      for (var i = 0; i < 25; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.5)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(res.commit, isNull);
      }
      expect(router.kataBufferLength, lessThanOrEqualTo(1));
      expect(router.composer.text, equals('SELAMAT '));

      // 3. Lanjut kata kedua berbeda (PAGI) langsung tanpa turunkan tangan -> terkunci bersih
      mockKataWord = 'PAGI';
      HybridStepResult? commit2;
      for (var i = 1; i <= 20 && commit2 == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.5 - i * 0.02)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) commit2 = res;
      }
      expect(commit2?.commit?.token, equals('PAGI'));
      expect(router.composer.text, equals('SELAMAT PAGI '));

      // 4. Turunkan tangan keluar frame 400 ms (> graceHilangMs 350 ms) -> cooldown lepas lebih awal,
      //    kata ke-3 (PAGI lagi) bisa langsung masuk setelah warm-up tanpa nunggu 1800 ms repeat guard
      now += 400;
      router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      for (var i = 0; i < 8; i++) {
        now += 40;
        router.processFrame(
          hands: [inputTangan(dx: 0.1)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      HybridStepResult? commit3;
      for (var i = 1; i <= 20 && commit3 == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.1 + i * 0.02)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) commit3 = res;
      }
      expect(commit3?.commit?.token, equals('PAGI'));
      expect(router.composer.text, equals('SELAMAT PAGI PAGI '));
    });

    test('Mode Kata langsung menangkap HALO sejak frame ke-1 tanpa perlu tunggu 1 detik (termasuk lambaian singkat 13 frame)', () {
      final router = HybridTranslationRouter(
        initialMode: DetectionMode.kata,
        config: const HybridRouterConfig(
          graceHilangMs: 350,
          kataMinFrames: 16,
          kataJendelaSuara: 3,
          kataMinSuara: 3,
          kataCooldownMs: 1000,
        ),
        predictStaticMulti: (_, {required int handCount}) => PredictionResult(
          letter: 'C',
          confidence: 0.92,
          classIndex: 2,
          top3: const [MapEntry('C', 0.92)],
        ),
        predictKata: (_) => PredictionResult(
          letter: 'HALO',
          confidence: 0.93,
          classIndex: 5,
          top3: const [
            MapEntry('HALO', 0.93),
            MapEntry('APA', 0.03),
          ],
        ),
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      // 1. Tangan muncul dari kosong -> langsung melambai HALO tanpa berhenti 1 detik dulu:
      //    Frame #1 langsung masuk buffer (tidak dibuang warm-up!) dan tidak salah pindah ke Abjad
      var now = 0;
      for (var i = 0; i < 13; i++) {
        now = i * 45;
        final waveX = 0.4 + ((i % 4) - 1.5) * 0.03;
        final res = router.processFrame(
          hands: [inputTangan(dx: waveX)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(res.liveStatus.phase, isNot(equals(HybridPhase.warmup)));
        expect(router.mode, equals(DetectionMode.kata));
      }
      expect(router.kataBufferLength, equals(13));

      // 2. Tangan langsung turun keluar frame setelah lambaian singkat 13 frame (~0,58 dtk) ->
      //    exit-flush ketat langsung mengunci HALO
      now += 45;
      final exitCommit = router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(exitCommit.commit?.kind, equals(CommitKind.kata));
      expect(exitCommit.commit?.token, equals('HALO'));
      expect(router.composer.text, equals('HALO '));
    });

    test('Mode Abjad otomatis kembali ke Kata saat tangan diturunkan >= 1.35 detik setelah mengeja (tanpa mantul sebelum tangan masuk)', () {
      final router = HybridTranslationRouter(
        initialMode: DetectionMode.kata,
        predictStaticMulti: (_, {required int handCount}) => PredictionResult(
          letter: 'N',
          confidence: 0.95,
          classIndex: 12,
          top3: const [MapEntry('N', 0.95), MapEntry('M', 0.02)],
        ),
        predictKata: (_) => PredictionResult(
          letter: 'HALO',
          confidence: 0.92,
          classIndex: 5,
          top3: const [MapEntry('HALO', 0.92), MapEntry('APA', 0.02)],
        ),
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      // 1. Tap manual Abjad saat tangan belum muncul -> walau kosong 2 detik tetap di Mode Abjad
      var now = 0;
      router.setMode(DetectionMode.abjad, nowMs: now);
      expect(router.mode, equals(DetectionMode.abjad));
      now += 2000;
      final beforeHand = router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(beforeHand.modeSwitchedTo, isNull);
      expect(router.mode, equals(DetectionMode.abjad));

      // 2. Angkat tangan & eja huruf 'N' sampai terkunci
      for (var i = 0; i < 8; i++) {
        now += 40;
        router.processFrame(
          hands: [inputTangan(dx: 0.2), inputTangan(dx: -0.2, handedness: 'Right')],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }
      HybridStepResult? commitN;
      for (var i = 0; i < 20 && commitN == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.2), inputTangan(dx: -0.2, handedness: 'Right')],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) commitN = res;
      }
      expect(commitN?.commit?.token, equals('N'));
      expect(router.composer.text, equals('N'));

      // 3. Tangan keluar sebentar (600 ms < 1350 ms) -> tetap di Abjad (tidak ganggu saat mengeja)
      now += 600;
      final briefExit = router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(briefExit.modeSwitchedTo, isNull);
      expect(router.mode, equals(DetectionMode.abjad));

      // 4. Tangan tetap turun melewati 1350 ms -> auto-spasi ('N ') + otomatis kembali ke Mode Kata
      now += 850;
      final autoBack = router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: now,
      );
      expect(autoBack.autoSpaceAdded, isTrue);
      expect(autoBack.modeSwitchedTo, equals(DetectionMode.kata));
      expect(router.mode, equals(DetectionMode.kata));
      expect(router.composer.text, equals('N '));
    });

    test('Transisi cepat Kata SAYA (1 tangan) -> gerak pindah ke Abjad N (2 tangan) langsung pindah & kunci tanpa deadlock', () {
      var allowKataPred = true;
      final router = HybridTranslationRouter(
        initialMode: DetectionMode.kata,
        config: const HybridRouterConfig(
          graceHilangMs: 350,
          kataMinFrames: 16,
          kataJendelaSuara: 3,
          kataMinSuara: 3,
          kataCooldownMs: 1000,
        ),
        predictStaticMulti: (_, {required int handCount}) {
          if (handCount == 2) {
            return PredictionResult(
              letter: 'N',
              confidence: 0.86,
              classIndex: 12,
              top3: const [MapEntry('N', 0.86), MapEntry('M', 0.08)],
            );
          }
          return PredictionResult(
            letter: '?',
            confidence: 0.0,
            classIndex: -1,
            rejectReason: 'Pose luar batas',
          );
        },
        predictKata: (_) => allowKataPred
            ? PredictionResult(
                letter: 'SAYA',
                confidence: 0.94,
                classIndex: 11,
                top3: const [MapEntry('SAYA', 0.94), MapEntry('APA', 0.02)],
              )
            : PredictionResult(
                letter: 'APA',
                confidence: 0.40,
                classIndex: 0,
                top3: const [MapEntry('APA', 0.40), MapEntry('MAAF', 0.35)],
              ),
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      // 1. Peragakan kata SAYA (1 tangan) -> terkunci
      var now = 0;
      HybridStepResult? commitSaya;
      for (var i = 0; i < 20 && commitSaya == null; i++) {
        now = i * 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.1 + i * 0.02)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.commit != null) commitSaya = res;
      }
      expect(commitSaya?.commit?.token, equals('SAYA'));
      expect(router.composer.text, equals('SAYA '));

      // 2. Setelah cooldown lewat, user menggerakkan 2 tangan masuk ke pose 'N' (8 frame bergerak ->
      //    sebelumnya menyebabkan deadlock permanen di _kataActiveMotionCount >= 3!)
      allowKataPred = false;
      now += 1050;
      for (var i = 1; i <= 8; i++) {
        now += 45;
        router.processFrame(
          hands: [
            inputTangan(dx: 0.2 + i * 0.025, handedness: 'Left'),
            inputTangan(dx: -0.2 - i * 0.02, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
      }

      // 3. Berhenti menahan pose 'N' (2 tangan) -> dalam 3 frame langsung auto-switch ke Abjad dan mengunci 'N'
      DetectionMode? switched;
      HybridStepResult? commitN;
      for (var i = 0; i < 16 && commitN == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [
            inputTangan(dx: 0.40, handedness: 'Left'),
            inputTangan(dx: -0.36, handedness: 'Right'),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.modeSwitchedTo != null) switched = res.modeSwitchedTo;
        if (res.commit != null) commitN = res;
      }
      expect(switched, equals(DetectionMode.abjad));
      expect(commitN?.commit?.kind, equals(CommitKind.abjad));
      expect(commitN?.commit?.token, equals('N'));
      expect(router.composer.text, equals('SAYA N'));
    });

    test('Kata MALAM dengan jeda singkat pose telapak datar (Z) tidak membajak Mode Otomatis ke Abjad Z', () {
      final router = HybridTranslationRouter(
        initialMode: DetectionMode.kata,
        config: const HybridRouterConfig(
          graceHilangMs: 350,
          kataMinFrames: 16,
          kataJendelaSuara: 3,
          kataMinSuara: 3,
          kataCooldownMs: 1000,
        ),
        predictStaticMulti: (_, {required int handCount}) => PredictionResult(
          letter: 'Z',
          confidence: 0.99,
          classIndex: 23,
          top3: const [MapEntry('Z', 0.99), MapEntry('C', 0.01)],
        ),
        predictKata: (_) => PredictionResult(
          letter: 'MALAM',
          confidence: 0.95,
          classIndex: 8,
          top3: const [MapEntry('MALAM', 0.95), MapEntry('SORE', 0.02)],
        ),
        processDynamicJz: ({
          required List<Landmark3D>? rawLandmarks,
          List<Landmark3D>? modelLandmarks,
          required double frameWidth,
          required double frameHeight,
          double? nowSec,
        }) =>
            null,
      );

      // 1. Tangan masuk & bergerak memperagakan MALAM dengan jeda singkat 4 frame di pose datar (mirip Z)
      var now = 0;
      HybridStepResult? commitMalam;
      for (var i = 0; i < 24 && commitMalam == null; i++) {
        now = i * 45;
        // Frame 6..9 diam sebentar di pose datar (sebelumnya 3 frame langsung pindah ke Abjad Z!)
        final dx = (i >= 6 && i <= 9) ? 0.25 : (0.1 + i * 0.02);
        final res = router.processFrame(
          hands: [inputTangan(dx: dx)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        expect(router.mode, equals(DetectionMode.kata));
        if (res.commit != null) commitMalam = res;
      }
      expect(commitMalam?.commit?.kind, equals(CommitKind.kata));
      expect(commitMalam?.commit?.token, equals('MALAM'));
      expect(router.composer.text, equals('MALAM '));

      // 2. Jika sengaja menahan pose Z benar-benar diam >= 8 frame setelah proteksi pasca-Kata ->
      //    barulah berpindah otomatis ke Abjad Z
      now += 500;
      DetectionMode? switchedToZ;
      for (var i = 0; i < 12 && switchedToZ == null; i++) {
        now += 45;
        final res = router.processFrame(
          hands: [inputTangan(dx: 0.55)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: now,
        );
        if (res.modeSwitchedTo != null) switchedToZ = res.modeSwitchedTo;
      }
      expect(switchedToZ, equals(DetectionMode.abjad));
      expect(router.mode, equals(DetectionMode.abjad));
    });
  });

  group('BISINDO 2-Hand Model, Hand-Count Gate, OOD Gate & R-Flick Test', () {
    test('SibiClassifier memuat model BISINDO 126D (24 kelas) + OOD bounds dengan paritas numerik', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final classifier = SibiClassifier();
      await classifier.init();

      expect(classifier.isReady, isTrue);
      expect(classifier.inputSize, equals(126));
      expect(classifier.labels.length, equals(24));
      expect(classifier.labels, containsAll(['A', 'C', 'I', 'L', 'U', 'V', 'Z']));
      expect(classifier.labels, isNot(contains('J')));
      expect(classifier.labels, isNot(contains('R')));
      expect(classifier.oodBounds, isNotNull);
      expect(classifier.oodBounds!.classCount, equals(24));

      // Paritas numerik terhadap Keras/TFLite pada vektor deterministik 126D
      final dummyVec = List<double>.generate(126, (i) => ((i % 7) - 3) * 0.15);
      final rawPred = classifier.predict(dummyVec);
      expect(rawPred, isNotNull);
      expect(rawPred!.classIndex, equals(0));
      expect(rawPred.letter, equals('A'));
      expect(rawPred.confidence, closeTo(0.9952467, 1e-5));

      // Vektor acak out-of-distribution harus ditolak OOD Distance Gate
      final oodRes = classifier.predictWithHandGate(
        dummyVec,
        handCount: 2,
        handFilter: true,
        oodGate: true,
      );
      expect(oodRes, isNotNull);
      expect(oodRes!.letter, equals('?'));
      expect(oodRes.confidence, equals(0.0));
      expect(oodRes.rejectReason, equals('Pose luar batas (A)'));

      // Prototipe valid huruf 'A' (2 tangan): lulus di 2 tangan, ditolak di 1 tangan tanpa re-normalisasi softmax
      final protoA = classifier.oodBounds!.prototypeVector('A', protoIndex: 0)!;
      final validA = classifier.predictWithHandGate(protoA, handCount: 2);
      expect(validA, isNotNull);
      expect(validA!.letter, equals('A'));
      expect(validA.confidence, greaterThan(0.99));
      expect(validA.rejectReason, isNull);

      final wrongHandA = classifier.predictWithHandGate(protoA, handCount: 1);
      expect(wrongHandA, isNotNull);
      expect(wrongHandA!.confidence, lessThan(0.60));
      expect(wrongHandA.rejectReason, equals('Butuh 2 tangan (A)'));

      // Prototipe valid huruf 'C' (1 tangan): lulus di 1 tangan, ditolak di 2 tangan
      final protoC = classifier.oodBounds!.prototypeVector('C', protoIndex: 1)!;
      final validC = classifier.predictWithHandGate(protoC, handCount: 1);
      expect(validC, isNotNull);
      expect(validC!.letter, equals('C'));
      expect(validC.confidence, greaterThan(0.99));
      expect(validC.rejectReason, isNull);

      final wrongHandC = classifier.predictWithHandGate(protoC, handCount: 2);
      expect(wrongHandC, isNotNull);
      expect(wrongHandC!.confidence, lessThan(0.60));
      expect(wrongHandC.rejectReason, equals('Khusus 1 tangan (C)'));
    });

    test('handSignature126 menghasilkan 18 fitur rotasi-invarian (0 pada slot kosong)', () {
      final hand = List.generate(
        21,
        (i) => Landmark3D(x: 0.4 + 0.01 * (i % 5), y: 0.6 - 0.02 * (i ~/ 4), z: 0.0),
      );
      final vec126 = SibiNormalizer.normalizeTwoHands([
        DetectedHand(landmarks: hand, handedness: 'Left'),
      ])!;
      final sig = SibiNormalizer.handSignature126(vec126);
      expect(sig.length, equals(18));
      expect(sig.sublist(0, 9).any((v) => v != 0.0), isTrue);
      expect(sig.sublist(9, 18).every((v) => v == 0.0), isTrue);
    });

    test('JzDetector BISINDO (J, R) mendeteksi jentikan jari R dan tidak memicu Z', () {
      final detector = JzDetector(
        flipX: false,
        enabledLetters: const {'J', 'R'},
      );
      const w = 640.0;
      const h = 480.0;

      // 1. Gerakan zig-zag Z tidak boleh terpicu saat Z dinonaktifkan (Z statis di MLP BISINDO)
      double t = 5.0;
      String? zTrigger;
      for (int i = 0; i < 5; i++) {
        zTrigger = detector.update(
          _buatPoseZ(tipX: 0.2 + i * 0.08, tipY: 0.2),
          w,
          h,
          nowSec: t,
        );
        t += 0.04;
      }
      for (int i = 1; i <= 5; i++) {
        zTrigger = detector.update(
          _buatPoseZ(tipX: 0.6 - i * 0.08, tipY: 0.2 + i * 0.06),
          w,
          h,
          nowSec: t,
        );
        t += 0.04;
      }
      for (int i = 1; i <= 5; i++) {
        zTrigger = detector.update(
          _buatPoseZ(tipX: 0.2 + i * 0.08, tipY: 0.5),
          w,
          h,
          nowSec: t,
        );
        t += 0.04;
      }
      expect(zTrigger, isNull);
      expect(detector.activeDrawingPose(nowSec: t), isNull);

      // 2. Jentikan jari tengah BISINDO 'R': telunjuk lurus, manis/kelingking lipat,
      //    p12 mulai menempel jempol (d412 <= 0.42) lalu menjentik menjauh (lompatan >= 0.30, e12 >= 1.0)
      List<Landmark3D> poseR({required double midTipY, required double midTipX}) {
        final pts = List.generate(
          21,
          (_) => const Landmark3D(x: 0.5, y: 0.68, z: 0.0),
        );
        pts[0] = const Landmark3D(x: 0.5, y: 0.75, z: 0.0); // wrist
        pts[9] = const Landmark3D(x: 0.5, y: 0.55, z: 0.0); // handSize = 0.20*h
        pts[4] = const Landmark3D(x: 0.48, y: 0.58, z: 0.0); // thumb tip
        pts[6] = const Landmark3D(x: 0.52, y: 0.55, z: 0.0); // index pip
        pts[8] = const Landmark3D(x: 0.52, y: 0.35, z: 0.0); // index tip up
        pts[10] = const Landmark3D(x: 0.50, y: 0.56, z: 0.0); // middle pip
        pts[12] = Landmark3D(x: midTipX, y: midTipY, z: 0.0); // middle tip
        pts[14] = const Landmark3D(x: 0.54, y: 0.62, z: 0.0); // ring pip
        pts[16] = const Landmark3D(x: 0.54, y: 0.68, z: 0.0); // ring tip folded
        pts[18] = const Landmark3D(x: 0.57, y: 0.64, z: 0.0); // pinky pip
        pts[20] = const Landmark3D(x: 0.57, y: 0.70, z: 0.0); // pinky tip folded
        return pts;
      }

      t += 1.0;
      String? rTrigger;
      // 3 frame awal jari tengah menempel dekat jempol
      for (int i = 0; i < 3; i++) {
        rTrigger = detector.update(poseR(midTipX: 0.49, midTipY: 0.56), w, h, nowSec: t);
        expect(rTrigger, isNull);
        t += 0.04;
      }
      // Frame ke-4 menjentik lurus ke atas menjauhi jempol -> memicu 'R'
      rTrigger = detector.update(poseR(midTipX: 0.50, midTipY: 0.34), w, h, nowSec: t);
      expect(rTrigger, equals('R'));
      expect(detector.current(nowSec: t), equals('R'));
    });

    test('KataClassifier.predict mengembalikan normalizedEntropy valid [0.0, 1.0]', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final kataClassifier = KataClassifier();
      await kataClassifier.init();

      final seq = List.generate(
        30,
        (t) => List.generate(138, (c) => (t + c) * 0.001),
      );
      final pred = kataClassifier.predict(seq);
      expect(pred, isNotNull);
      expect(pred!.normalizedEntropy, isNotNull);
      expect(pred.normalizedEntropy!, inInclusiveRange(0.0, 1.0));
    });

    test('Signing Zone ROI menolak tangan istirahat di bawah/tepi layar dan memproses tangan di zona aktif', () {
      List<Landmark3D> makeHandAt(double cx, double cy) {
        return List.generate(
          21,
          (i) => Landmark3D(x: cx + (i % 3) * 0.005, y: cy - (i ~/ 3) * 0.005, z: 0.0),
        );
      }

      var kataCalls = 0;
      final router = HybridTranslationRouter(
        config: const HybridRouterConfig(
          enableSigningZoneRoi: true,
          roiMinX: 0.05,
          roiMaxX: 0.95,
          roiMinY: 0.04,
          roiMaxY: 0.88,
          kataMinFrames: 6,
          kataDirectMinWindowRawMotion: 0.05,
        ),
        initialMode: DetectionMode.kata,
        predictStaticMulti: (_, {required handCount}) => null,
        predictKata: (_) {
          kataCalls++;
          return PredictionResult(
            letter: 'HALO',
            confidence: 0.92,
            classIndex: 0,
            top3: const [MapEntry('HALO', 0.92), MapEntry('SAYA', 0.04)],
            normalizedEntropy: 0.15,
          );
        },
        processDynamicJz: ({
          required rawLandmarks,
          modelLandmarks,
          required frameWidth,
          required frameHeight,
          nowSec,
        }) =>
            null,
      );

      // Tangan di bawah layar (y > 0.88) -> dianggap tidak ada tangan
      final lowHand = makeHandAt(0.5, 0.95);
      final lowStep = router.processFrame(
        hands: [
          HybridHandInput(
            rawLandmarks: lowHand,
            modelLandmarks: lowHand,
            modelHandedness: 'Right',
          ),
        ],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 1000,
      );
      expect(lowStep.liveStatus.hasHand, isFalse);
      expect(kataCalls, 0);

      // Tangan di tepi kiri (x < 0.05) -> dianggap tidak ada tangan
      final edgeHand = makeHandAt(0.02, 0.50);
      final edgeStep = router.processFrame(
        hands: [
          HybridHandInput(
            rawLandmarks: edgeHand,
            modelLandmarks: edgeHand,
            modelHandedness: 'Right',
          ),
        ],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 1040,
      );
      expect(edgeStep.liveStatus.hasHand, isFalse);
      expect(kataCalls, 0);

      // Tangan masuk zona aktif tengah layar -> diproses
      final centerHand = makeHandAt(0.50, 0.55);
      final centerStep = router.processFrame(
        hands: [
          HybridHandInput(
            rawLandmarks: centerHand,
            modelLandmarks: centerHand,
            modelHandedness: 'Right',
          ),
        ],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 1080,
      );
      expect(centerStep.liveStatus.hasHand, isTrue);
    });

    test('Filter ketat Mode Kata menolak gerakan kecil, confidence/margin rendah, dan entropi tinggi', () {
      PredictionResult? currentPred;
      List<Landmark3D> makeHandAt(double cx, double cy) {
        return List.generate(
          21,
          (i) => Landmark3D(x: cx + (i % 4) * 0.01, y: cy - (i ~/ 4) * 0.01, z: 0.0),
        );
      }

      HybridTranslationRouter makeRouter() => HybridTranslationRouter(
            config: const HybridRouterConfig(
              enableSigningZoneRoi: true,
              kataMinFrames: 8,
              kataJendelaSuara: 2,
              kataMinSuara: 2,
              kataDirectMinWindowRawMotion: 0.16,
              kataDirectMinMovingFrames: 5,
              kataDirectConf: 0.84,
              kataDirectMinMargin: 0.30,
              kataMaxEntropy: 0.42,
            ),
            initialMode: DetectionMode.kata,
            predictStaticMulti: (_, {required handCount}) => null,
            predictKata: (_) => currentPred,
            processDynamicJz: ({
              required rawLandmarks,
              modelLandmarks,
              required frameWidth,
              required frameHeight,
              nowSec,
            }) =>
                null,
          );

      // 1. Gerakan kecil (total motion < 0.16) tidak boleh commit meski prediksi yakin
      final rSmall = makeRouter();
      currentPred = PredictionResult(
        letter: 'HALO',
        confidence: 0.96,
        classIndex: 0,
        top3: const [MapEntry('HALO', 0.96), MapEntry('SAYA', 0.02)],
        normalizedEntropy: 0.10,
      );
      for (int i = 0; i < 12; i++) {
        final lm = makeHandAt(0.50 + i * 0.008, 0.50);
        final s = rSmall.processFrame(
          hands: [
            HybridHandInput(
              rawLandmarks: lm,
              modelLandmarks: lm,
              modelHandedness: 'Right',
            ),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: 1000 + i * 40,
        );
        expect(s.commit, isNull);
      }

      // 2. Gerakan kuat tapi confidence di bawah 0.84 -> ditolak
      final rLowConf = makeRouter();
      currentPred = PredictionResult(
        letter: 'HALO',
        confidence: 0.80,
        classIndex: 0,
        top3: const [MapEntry('HALO', 0.80), MapEntry('SAYA', 0.10)],
        normalizedEntropy: 0.25,
      );
      for (int i = 0; i < 12; i++) {
        final lm = makeHandAt(0.30 + i * 0.03, 0.50);
        final s = rLowConf.processFrame(
          hands: [
            HybridHandInput(
              rawLandmarks: lm,
              modelLandmarks: lm,
              modelHandedness: 'Right',
            ),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: 2000 + i * 40,
        );
        expect(s.commit, isNull);
      }

      // 3. Gerakan kuat + confidence & margin tinggi tapi entropi > 0.42 -> ditolak & badge null
      final rHighEnt = makeRouter();
      currentPred = PredictionResult(
        letter: 'HALO',
        confidence: 0.90,
        classIndex: 0,
        top3: const [MapEntry('HALO', 0.90), MapEntry('SAYA', 0.02)],
        normalizedEntropy: 0.65,
      );
      for (int i = 0; i < 12; i++) {
        final lm = makeHandAt(0.30 + i * 0.03, 0.50);
        final s = rHighEnt.processFrame(
          hands: [
            HybridHandInput(
              rawLandmarks: lm,
              modelLandmarks: lm,
              modelHandedness: 'Right',
            ),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: 3000 + i * 40,
        );
        expect(s.commit, isNull);
        expect(s.liveStatus.label, isNull);
      }
    });

    test('Kelas negatif BUKAN_ISYARAT / NONE / IDLE tidak pernah ditulis ke hasil teks maupun tampil di badge live', () {
      List<Landmark3D> makeHandAt(double cx, double cy) {
        return List.generate(
          21,
          (i) => Landmark3D(x: cx + (i % 4) * 0.01, y: cy - (i ~/ 4) * 0.01, z: 0.0),
        );
      }

      for (final negLabel in const ['BUKAN_ISYARAT', 'NONE', 'IDLE']) {
        final router = HybridTranslationRouter(
          config: const HybridRouterConfig(
            kataMinFrames: 8,
            kataJendelaSuara: 2,
            kataMinSuara: 2,
            kataDirectMinWindowRawMotion: 0.12,
            kataDirectMinMovingFrames: 4,
            kataDirectConf: 0.80,
            kataDirectMinMargin: 0.25,
            kataMaxEntropy: 0.50,
          ),
          initialMode: DetectionMode.kata,
          predictStaticMulti: (_, {required handCount}) => null,
          predictKata: (_) => PredictionResult(
            letter: negLabel,
            confidence: 0.98,
            classIndex: 0,
            top3: [MapEntry(negLabel, 0.98), const MapEntry('HALO', 0.01)],
            normalizedEntropy: 0.05,
          ),
          processDynamicJz: ({
            required rawLandmarks,
            modelLandmarks,
            required frameWidth,
            required frameHeight,
            nowSec,
          }) =>
              null,
        );

        var t = 1000;
        for (int i = 0; i < 14; i++) {
          final lm = makeHandAt(0.30 + i * 0.03, 0.50);
          final step = router.processFrame(
            hands: [
              HybridHandInput(
                rawLandmarks: lm,
                modelLandmarks: lm,
                modelHandedness: 'Right',
              ),
            ],
            isNewFrame: true,
            frameWidth: 480,
            frameHeight: 360,
            nowMs: t,
          );
          expect(step.commit, isNull);
          expect(step.liveStatus.label, isNull);
          t += 40;
        }

        // Keluar layar (uji jalur hand-exit flush) tetap tidak boleh commit kelas negatif
        final exitStep = router.processFrame(
          hands: const [],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: t + 100,
        );
        expect(exitStep.commit, isNull);
        expect(router.composer.text, isEmpty);
      }
    });

    test('KataClassifier memuat kata_bounds.json (21 kelas) dan memvalidasi OOD Gate 18D', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final kataClassifier = KataClassifier();
      await kataClassifier.init();

      expect(kataClassifier.hasOodBounds, isTrue);
      final bounds = kataClassifier.oodBounds!;
      expect(bounds.classCount, equals(21));
      expect(bounds.containsClass('BUKAN_ISYARAT'), isTrue);
      expect(bounds.containsClass('KAMU'), isTrue);
      expect(bounds.containsClass('APA'), isTrue);
      expect(bounds.containsClass('HALO'), isTrue);
      expect(bounds.containsClass('TERIMA_KASIH'), isTrue);

      // Uji langsung dari prototipe tangan terbuka (1 tangan) vs kepalan/2 tangan berbeda ekstrem
      List<double> buildOpenHandFrame({required bool withSecondHand}) {
        final f = List<double>.filled(138, 0.0);
        // Hand 1: telapak terbuka (ujung jari jauh dari pergelangan)
        for (var j = 1; j < 21; j++) {
          final finger = (j - 1) ~/ 4;
          final seg = ((j - 1) % 4) + 1;
          f[j * 3] = (finger - 2) * 0.22;
          f[j * 3 + 1] = -seg * 0.35;
          f[j * 3 + 2] = 0.0;
        }
        if (withSecondHand) {
          // Hand 2: tangan kedua aktif dengan bentuk melebar ekstrem
          for (var j = 1; j < 21; j++) {
            final finger = (j - 1) ~/ 4;
            final seg = ((j - 1) % 4) + 1;
            f[63 + j * 3] = (finger - 2) * 0.40;
            f[63 + j * 3 + 1] = -seg * 0.60;
            f[63 + j * 3 + 2] = 0.0;
          }
        }
        return f;
      }

      final validSeq = List.generate(30, (_) => buildOpenHandFrame(withSecondHand: false));
      final extremeOodSeq = List.generate(30, (_) => buildOpenHandFrame(withSecondHand: true));

      final customBounds = KataOodBounds.fromJsonMap({
        'version': 1,
        'feature_dim': 18,
        'proto_count': 1,
        'classes': ['HALO'],
        'l2_th': [0.45],
        'protos': [
          [KataOodBounds.computeSequenceSignature18(validSeq)],
        ],
      });
      expect(customBounds.isSequenceInBounds('HALO', validSeq), isTrue);
      expect(customBounds.isSequenceInBounds('HALO', extremeOodSeq), isFalse);

      // Uji prediksi KataClassifier pada sekuens acak/ekstrem terhadap batas asli kata_bounds.json
      final weirdSeq = List.generate(
        30,
        (_) => List.generate(
          138,
          (i) => i < 126 ? ((i % 7 == 0) ? 4.0 : -0.5 * (i % 3)) : 0.0,
        ),
      );
      final oodPred = kataClassifier.predict(weirdSeq, oodGate: true);
      expect(oodPred, isNotNull);
      expect(oodPred!.rejectReason, isNotNull);
      final oodOff = kataClassifier.predict(weirdSeq, oodGate: false);
      expect(oodOff, isNotNull);
      expect(oodOff!.rejectReason, isNull);
    });

    test('HybridTranslationRouter menolak prediksi Kata yang memiliki rejectReason OOD (live & hand-exit)', () {
      List<Landmark3D> makeHandAt(double cx, double cy) {
        return List.generate(
          21,
          (i) => Landmark3D(x: cx + (i % 4) * 0.01, y: cy - (i ~/ 4) * 0.01, z: 0.0),
        );
      }

      final router = HybridTranslationRouter(
        config: const HybridRouterConfig(
          kataMinFrames: 8,
          kataJendelaSuara: 2,
          kataMinSuara: 2,
          kataDirectMinWindowRawMotion: 0.12,
          kataDirectMinMovingFrames: 4,
          kataDirectConf: 0.80,
          kataDirectMinMargin: 0.25,
          kataMaxEntropy: 0.50,
        ),
        initialMode: DetectionMode.kata,
        predictStaticMulti: (_, {required handCount}) => null,
        predictKata: (_) => PredictionResult(
          letter: 'HALO',
          confidence: 0.96,
          classIndex: 0,
          top3: const [MapEntry('HALO', 0.96), MapEntry('SAYA', 0.02)],
          rejectReason: 'Gerakan luar batas (HALO)',
          normalizedEntropy: 0.08,
        ),
        processDynamicJz: ({
          required rawLandmarks,
          modelLandmarks,
          required frameWidth,
          required frameHeight,
          nowSec,
        }) =>
            null,
      );

      var t = 1000;
      for (int i = 0; i < 14; i++) {
        final lm = makeHandAt(0.30 + i * 0.03, 0.50);
        final step = router.processFrame(
          hands: [
            HybridHandInput(
              rawLandmarks: lm,
              modelLandmarks: lm,
              modelHandedness: 'Right',
            ),
          ],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: t,
        );
        expect(step.commit, isNull);
        expect(step.liveStatus.label, isNull);
        expect(step.liveStatus.confidence, equals(0.0));
        t += 40;
      }

      // Saat tangan turun keluar layar (hand-exit flush), prediksi OOD tetap ditolak
      final exitStep = router.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: t + 100,
      );
      expect(exitStep.commit, isNull);
      expect(router.composer.text, isEmpty);
    });

    test('Entry warmup, spike guard, min duration, exit prior vote, dan adaptasi cahaya redup pada Mode Kata', () {
      List<Landmark3D> makeHandAt(double cx, double cy) {
        return List.generate(
          21,
          (i) => Landmark3D(x: cx + (i % 4) * 0.01, y: cy - (i ~/ 4) * 0.01, z: 0.0),
        );
      }

      HybridHandInput inp(double x, double y) {
        final lm = makeHandAt(x, y);
        return HybridHandInput(
          rawLandmarks: lm,
          modelLandmarks: lm,
          modelHandedness: 'Right',
        );
      }

      HybridTranslationRouter makeStrictRouter({
        int entryFrames = 4,
        int entryMs = 200,
        double maxStep = 0.16,
        int maxSpikes = 2,
        int minDurMs = 550,
        bool exitRequireVote = true,
        double minWindowMotion = 0.15,
      }) {
        return HybridTranslationRouter(
          config: HybridRouterConfig(
            kataMinFrames: 8,
            kataJendelaSuara: 3,
            kataMinSuara: 2,
            kataEntryWarmupFrames: entryFrames,
            kataEntryWarmupMs: entryMs,
            kataMaxSingleStep: maxStep,
            kataMaxSpikeFrames: maxSpikes,
            kataMinDurationMs: minDurMs,
            kataExitRequirePriorVote: exitRequireVote,
            kataDirectMinWindowRawMotion: minWindowMotion,
            kataDirectMinMovingFrames: 4,
            kataDirectConf: 0.80,
            kataDirectMinMargin: 0.25,
            kataMaxEntropy: 0.50,
          ),
          initialMode: DetectionMode.kata,
          predictStaticMulti: (_, {required handCount}) => null,
          predictKata: (_) => PredictionResult(
            letter: 'HALO',
            confidence: 0.95,
            classIndex: 0,
            top3: const [MapEntry('HALO', 0.95), MapEntry('SAYA', 0.02)],
            normalizedEntropy: 0.08,
          ),
          processDynamicJz: ({
            required rawLandmarks,
            modelLandmarks,
            required frameWidth,
            required frameHeight,
            nowSec,
          }) =>
              null,
        );
      }

      // 1. Entry warmup mengabaikan frame awal saat tangan baru masuk bingkai
      final rWarm = makeStrictRouter();
      for (int i = 0; i < 4; i++) {
        final s = rWarm.processFrame(
          hands: [inp(0.30 + i * 0.03, 0.50)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: 1000 + i * 40,
        );
        expect(s.liveStatus.phase, equals(HybridPhase.warmup));
        expect(s.commit, isNull);
      }

      // 2. Sudden-jerk / spike guard menolak gerakan menyentak tiba-tiba
      final rSpike = makeStrictRouter(entryFrames: 0, entryMs: 0, minDurMs: 0);
      rSpike.processFrame(
        hands: [inp(0.20, 0.50)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 1000,
      );
      rSpike.processFrame(
        hands: [inp(0.50, 0.50)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 1040,
      );
      final spikeStep = rSpike.processFrame(
        hands: [inp(0.20, 0.50)],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 1080,
      );
      expect(spikeStep.commit, isNull);
      expect(spikeStep.liveStatus.hint, contains('terlalu cepat'));

      // 3. Minimum duration guard menolak gerakan kilat < 550 ms
      final rDur = makeStrictRouter(entryFrames: 0, entryMs: 0, maxSpikes: 99, minDurMs: 550);
      for (int i = 0; i < 12; i++) {
        final s = rDur.processFrame(
          hands: [inp(0.30 + i * 0.025, 0.50)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: 2000 + i * 30, // total 330 ms < 550 ms
        );
        expect(s.commit, isNull);
      }

      // 4. Exit-flush tanpa suara awal ditolak (tidak lagi 1-shot liar)
      final exitBlocked = rDur.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: 2450,
      );
      expect(exitBlocked.commit, isNull);
      expect(rDur.composer.text, isEmpty);

      // 5. Low-light adaptif menolak jitter halus yang nyaris lolos di cahaya normal
      final rLow = makeStrictRouter(
        entryFrames: 0,
        entryMs: 0,
        minDurMs: 0,
        exitRequireVote: false,
        minWindowMotion: 0.14,
      );
      // 11 frame * 0.015 = 0.165 (lolos ambang 0.14, tapi di low-light ambang naik ke 0.175)
      for (int i = 0; i < 12; i++) {
        final s = rLow.processFrame(
          hands: [inp(0.30 + i * 0.015, 0.50)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: 3000 + i * 50,
          isLowLight: true,
        );
        expect(s.commit, isNull);
      }
    });

    test('poseMeta5FromRawLandmarks menghitung meta bahu/hidung untuk 0 dan 270 derajat', () {
      // Input tidak lengkap atau lebar bahu 0 -> null
      expect(SibiNormalizer.poseMeta5FromRawLandmarks(const [0.5, 0.2], 0), isNull);
      expect(
        SibiNormalizer.poseMeta5FromRawLandmarks(
          const [0.5, 0.2, 0.4, 0.5, 0.4, 0.5],
          0,
        ),
        isNull,
      );

      // 0 derajat: nose=(0.5, 0.2), shL=(0.3, 0.5), shR=(0.7, 0.52)
      final meta0 = SibiNormalizer.poseMeta5FromRawLandmarks(
        const [0.5, 0.2, 0.3, 0.5, 0.7, 0.52],
        0,
      )!;
      expect(meta0.length, equals(5));
      expect(meta0[0], closeTo(0.5, 1e-6));
      expect(meta0[1], closeTo(0.51, 1e-6));
      expect(meta0[2], closeTo(math.sqrt(0.4 * 0.4 + 0.02 * 0.02), 1e-6));
      expect(meta0[3], closeTo(0.2, 1e-6));
      expect(meta0[4], closeTo(0.02, 1e-6));

      // 270 derajat: rotateNormalizedPoint(x, y, 270) = (y, 1 - x)
      // nose=(0.2, 0.5) -> (0.5, 0.8)
      // shL=(0.48, 0.3) -> (0.3, 0.52)
      // shR=(0.52, 0.7) -> (0.7, 0.48)
      final meta270 = SibiNormalizer.poseMeta5FromRawLandmarks(
        const [0.2, 0.5, 0.48, 0.3, 0.52, 0.7],
        270,
      )!;
      expect(meta270.length, equals(5));
      expect(meta270[0], closeTo(0.5, 1e-6)); // sh_cx
      expect(meta270[1], closeTo(0.5, 1e-6)); // sh_cy
      expect(meta270[2], closeTo(math.sqrt(0.4 * 0.4 + 0.04 * 0.04), 1e-6)); // sh_w
      expect(meta270[3], closeTo(0.8, 1e-6)); // nose_y = 1 - 0.2
      expect(meta270[4], closeTo(-0.04, 1e-6)); // sh_tilt = p12.y - p11.y = 0.48 - 0.52
    });

    test('TERIMA_KASIH sekali gerak cepat terkunci di window (11f/2 vote) maupun lewat exit-flush (9f)', () {
      HybridHandInput makeHand(double cx, double cy) {
        final lm = List.generate(
          21,
          (i) => Landmark3D(x: cx + (i % 4) * 0.01, y: cy - (i ~/ 4) * 0.01, z: 0.0),
        );
        return HybridHandInput(
          rawLandmarks: lm,
          modelLandmarks: lm,
          modelHandedness: 'Right',
        );
      }

      HybridTranslationRouter makeFastRouter() => HybridTranslationRouter(
            config: const HybridRouterConfig(
              enableSigningZoneRoi: true,
              kataEntryWarmupMs: 120,
              kataEntryWarmupFrames: 2,
              kataMinDurationMs: 360,
              kataExitRequirePriorVote: false,
              kataExitMinFrames: 9,
              kataMinFrames: 11,
              kataJendelaSuara: 2,
              kataMinSuara: 2,
              kataDirectMinWindowRawMotion: 0.13,
              kataDirectMinMovingFrames: 4,
              kataDirectConf: 0.84,
              kataDirectMinMargin: 0.30,
              kataDirectExitConf: 0.88,
              kataDirectExitMinMargin: 0.35,
              kataMaxEntropy: 0.42,
            ),
            initialMode: DetectionMode.kata,
            predictStaticMulti: (_, {required handCount}) => null,
            predictKata: (_) => PredictionResult(
              letter: 'TERIMA_KASIH',
              confidence: 0.96,
              classIndex: 0,
              top3: const [
                MapEntry('TERIMA_KASIH', 0.96),
                MapEntry('SELAMAT', 0.02),
              ],
              normalizedEntropy: 0.08,
            ),
            processDynamicJz: ({
              required rawLandmarks,
              modelLandmarks,
              required frameWidth,
              required frameHeight,
              nowSec,
            }) =>
                null,
          );

      // 1. Exit-flush pada gerakan cepat 10 frame setelah 2 frame warmup (total 12 frame)
      final rExit = makeFastRouter();
      var t = 1000;
      for (int i = 0; i < 12; i++) {
        final s = rExit.processFrame(
          hands: [makeHand(0.30 + i * 0.022, 0.50)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: t,
        );
        expect(s.commit, isNull);
        t += 40;
      }
      final exitStep = rExit.processFrame(
        hands: const [],
        isNewFrame: true,
        frameWidth: 480,
        frameHeight: 360,
        nowMs: t + 40,
      );
      expect(exitStep.commit?.kind, equals(CommitKind.kata));
      expect(exitStep.commit?.token, equals('TERIMA_KASIH'));

      // 2. Commit langsung di dalam window (2 warmup + 12 aktif)
      final rWin = makeFastRouter();
      t = 2000;
      HybridCommit? committed;
      for (int i = 0; i < 15; i++) {
        final s = rWin.processFrame(
          hands: [makeHand(0.30 + i * 0.022, 0.50)],
          isNewFrame: true,
          frameWidth: 480,
          frameHeight: 360,
          nowMs: t,
        );
        if (s.commit != null) {
          committed = s.commit;
          break;
        }
        t += 40;
      }
      expect(committed?.kind, equals(CommitKind.kata));
      expect(committed?.token, equals('TERIMA_KASIH'));
    });
  });
}
