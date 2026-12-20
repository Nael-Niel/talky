import 'package:flutter_test/flutter_test.dart';
import 'package:talky_app/jz_detector.dart';
import 'package:talky_app/sibi_normalizer.dart';

List<Landmark3D> _buatTanganDummy({
  double wristX = 0.5,
  double wristY = 0.5,
  double skala = 0.1,
}) {
  return List<Landmark3D>.generate(21, (i) {
    return Landmark3D(
      x: wristX + (i % 5) * 0.15 * skala,
      y: wristY - (i / 20.0) * skala,
      z: -i * 0.01 * skala,
    );
  });
}

void main() {
  group('SibiNormalizer', () {
    test('normalize menghasilkan 63 angka dan titik pergelangan 0,0,0', () {
      final pts = _buatTanganDummy(wristX: 0.4, wristY: 0.6, skala: 0.2);
      final out = SibiNormalizer.normalize(pts);
      expect(out, isNotNull);
      expect(out!.length, 63);
      expect(out[0], 0.0);
      expect(out[1], 0.0);
      expect(out[2], 0.0);
    });

    test('normalizeTwoHands menghasilkan 126 angka dengan padding nol untuk 1 tangan', () {
      final hand = DetectedHand(landmarks: _buatTanganDummy(wristX: 0.6, wristY: 0.5));
      final out = SibiNormalizer.normalizeTwoHands([hand]);
      expect(out, isNotNull);
      expect(out!.length, 126);
      // Slot tangan kiri (indeks 63..125) harus bernilai 0 semua
      expect(out.sublist(63).every((v) => v == 0.0), isTrue);
    });

    test('buildKataSequenceFeatures menghasilkan [30, 132] beserta gerak global dx, dy, dscale', () {
      final frames = List<KataFrameSample>.generate(30, (t) {
        final hand = _buatTanganDummy(
          wristX: 0.3 + t * 0.01,
          wristY: 0.7 - t * 0.01,
          skala: 0.15 + t * 0.002,
        );
        return SibiNormalizer.extractTwoHandSlots([DetectedHand(landmarks: hand)]);
      });

      final seq = SibiNormalizer.buildKataSequenceFeatures(frames, sequenceLength: 30);
      expect(seq.length, 30);
      expect(seq.first.length, 132);
      // Frame awal harus bergeser negatif di X (sebelum rata-rata), frame akhir positif
      expect(seq.first[126], lessThan(0.0));
      expect(seq.last[126], greaterThan(0.0));
      // Slot tangan kiri tidak aktif (129..131) harus 0.0
      expect(seq.first[129], 0.0);
      expect(seq.first[130], 0.0);
      expect(seq.first[131], 0.0);
    });

    test('rotateNormalizedPoint memutar koordinat sensor Android ke potret tegak', () {
      // Sensor 90 deg (kamera belakang): (x, y) -> (1 - y, x)
      final r90 = SibiNormalizer.rotateNormalizedPoint(0.2, 0.3, 90);
      expect(r90.x, closeTo(0.7, 1e-6));
      expect(r90.y, closeTo(0.2, 1e-6));

      // Sensor 270 deg (kamera depan): (x, y) -> (y, 1 - x); dicermin (1 - x) -> (1 - y, 1 - x)
      final r270 = SibiNormalizer.rotateNormalizedPoint(0.2, 0.3, 270);
      expect(r270.x, closeTo(0.3, 1e-6));
      expect(r270.y, closeTo(0.8, 1e-6));
      expect(1.0 - r270.x, closeTo(0.7, 1e-6));
    });

    test('computeSlotWristRange dan isDynamicWordMotion menolak pose diam bergetar & tangan hilang', () {
      // Simulasi 30 frame pose diam dengan getaran kecil (0.006), plus 1 frame tangan kanan sempat hilang
      final frames = <KataFrameSample>[];
      final motions = <double>[];
      KataFrameSample? prev;
      for (var t = 0; t < 30; t++) {
        final jitter = (t.isEven ? 0.004 : -0.004);
        final left = DetectedHand(landmarks: _buatTanganDummy(wristX: 0.25 + jitter, wristY: 0.5));
        final right = DetectedHand(landmarks: _buatTanganDummy(wristX: 0.75 + jitter, wristY: 0.5));
        final rawSample = t == 15
            ? SibiNormalizer.extractTwoHandSlots([left]) // tangan kanan drop 1 frame
            : SibiNormalizer.extractTwoHandSlots([right, left]);
        final sample = SibiNormalizer.alignWithPrevious(rawSample, prev);
        motions.add(SibiNormalizer.computeSlotMotion(sample, prev));
        frames.add(sample);
        prev = sample;
      }

      expect(SibiNormalizer.computeSlotWristRange(frames), lessThan(0.02));
      expect(
        SibiNormalizer.isDynamicWordMotion(frames: frames, motionHistory: motions),
        isFalse,
      );

      // Simulasi gerakan kata nyata (pergelangan bergerak konstan melintasi frame)
      final dynFrames = <KataFrameSample>[];
      final dynMotions = <double>[];
      KataFrameSample? dynPrev;
      for (var t = 0; t < 30; t++) {
        final hand = DetectedHand(
          landmarks: _buatTanganDummy(wristX: 0.3 + t * 0.015, wristY: 0.6 - t * 0.01),
        );
        final sample = SibiNormalizer.extractTwoHandSlots([hand]);
        dynMotions.add(SibiNormalizer.computeSlotMotion(sample, dynPrev));
        dynFrames.add(sample);
        dynPrev = sample;
      }

      expect(
        SibiNormalizer.isDynamicWordMotion(frames: dynFrames, motionHistory: dynMotions),
        isTrue,
      );
    });

    test('alignWithPrevious menjaga slot 2 tangan tidak tertukar saat pergelangan menyilang', () {
      final prevLeft = DetectedHand(landmarks: _buatTanganDummy(wristX: 0.46, wristY: 0.30));
      final prevRight = DetectedHand(landmarks: _buatTanganDummy(wristX: 0.54, wristY: 0.70));
      final prev = SibiNormalizer.extractTwoHandSlots([prevLeft, prevRight]);

      // Pergelangan sedikit menyilang di sumbu X (tanpa handedness), teridentifikasi lewat posisi Y sebelumnya
      final crossedLeft = DetectedHand(landmarks: _buatTanganDummy(wristX: 0.51, wristY: 0.31));
      final crossedRight = DetectedHand(landmarks: _buatTanganDummy(wristX: 0.49, wristY: 0.69));
      final raw = SibiNormalizer.extractTwoHandSlots([crossedLeft, crossedRight]);
      final aligned = SibiNormalizer.alignWithPrevious(raw, prev);

      expect(aligned.leftSlot!.wristX, closeTo(0.51, 1e-6));
      expect(aligned.rightSlot!.wristX, closeTo(0.49, 1e-6));

      final vec126 = SibiNormalizer.slotsTo126(aligned);
      expect(vec126, isNotNull);
      expect(vec126!.length, 126);
    });

    test('buildKataSequenceFeatures dengan resampleShort=true merentangkan 16 frame ke 30 tanpa zero-padding', () {
      final frames = List<KataFrameSample>.generate(16, (t) {
        final hand = _buatTanganDummy(wristX: 0.3 + t * 0.02, wristY: 0.5, skala: 0.15);
        return SibiNormalizer.extractTwoHandSlots([DetectedHand(landmarks: hand)]);
      });
      final seq = SibiNormalizer.buildKataSequenceFeatures(
        frames,
        sequenceLength: 30,
        resampleShort: true,
      );
      expect(seq.length, 30);
      // Frame indeks 0 tidak boleh nol semua seperti pada mode zero-padding
      expect(seq.first.sublist(0, 63).any((v) => v != 0.0), isTrue);
      expect(seq.last[126], greaterThan(0.0));
    });

    test('isOpenCShape membedakan pose C terbuka vs O tertutup', () {
      List<double> buatCAtauO({required double celahJempol}) {
        final pts = List<Landmark3D>.generate(
          21,
          (_) => const Landmark3D(x: 0.5, y: 0.5, z: 0),
        );
        pts[0] = const Landmark3D(x: 0.5, y: 0.8, z: 0);
        pts[4] = Landmark3D(x: 0.35, y: 0.5 + celahJempol, z: 0); // jempol
        pts[5] = const Landmark3D(x: 0.45, y: 0.58, z: 0);
        pts[8] = const Landmark3D(x: 0.35, y: 0.42, z: 0); // ujung telunjuk
        pts[9] = const Landmark3D(x: 0.50, y: 0.58, z: 0);
        pts[12] = const Landmark3D(x: 0.37, y: 0.42, z: 0); // ujung tengah
        pts[20] = const Landmark3D(x: 0.46, y: 0.52, z: 0); // kelingking
        return SibiNormalizer.normalize(pts)!;
      }

      final poseC = buatCAtauO(celahJempol: 0.14); // jarak 4-8 besar (~0.5+)
      final poseO = buatCAtauO(celahJempol: -0.06); // ujung jempol hampir menyentuh telunjuk
      expect(SibiNormalizer.isOpenCShape(poseC), isTrue);
      expect(SibiNormalizer.isOpenCShape(poseO), isFalse);
    });

    test('extractActiveGestureWindow memangkas frame diam awal dan menerima gerak maju-mundur (scale)', () {
      final frames = <KataFrameSample>[];
      final motions = <double>[];
      KataFrameSample? prev;
      for (var t = 0; t < 30; t++) {
        // 12 frame diam di awal, lalu 18 frame gerakan maju ke kamera (skala membesar 0.12 -> 0.28)
        final skala = t < 12 ? 0.12 : 0.12 + (t - 11) * 0.01;
        final hand = DetectedHand(landmarks: _buatTanganDummy(wristX: 0.5, wristY: 0.5, skala: skala));
        final sample = SibiNormalizer.extractTwoHandSlots([hand]);
        motions.add(SibiNormalizer.computeSlotMotion(sample, prev));
        frames.add(sample);
        prev = sample;
      }

      final trimmed = SibiNormalizer.extractActiveGestureWindow(frames, motions);
      expect(trimmed.frames.length, lessThan(30));
      expect(trimmed.frames.length, greaterThanOrEqualTo(14));
      expect(
        SibiNormalizer.isDynamicWordMotion(
          frames: trimmed.frames,
          motionHistory: trimmed.motions,
        ),
        isTrue,
      );

      // Pastikan kedipan singkat di awal diikuti jeda diam tetap dipangkas bersih
      final noisyMotions = List<double>.from(motions);
      noisyMotions[1] = 0.025; // kedipan awal
      final trimmedAfterNoise = SibiNormalizer.extractActiveGestureWindow(
        frames,
        noisyMotions,
      );
      expect(trimmedAfterNoise.frames.length, lessThanOrEqualTo(20));
    });
  });

  group('JzDetector', () {
    test('enabledLetters membatasi pose hanya J jika Z dinonaktifkan', () {
      final jzOnlyJ = JzDetector(enabledLetters: const {'J'});
      final ptsZ = List<Landmark3D>.generate(21, (_) => const Landmark3D(x: 0.5, y: 0.5, z: 0));
      // Buat telunjuk (8 vs 6) terangkat jauh dari pergelangan (0)
      ptsZ[6] = const Landmark3D(x: 0.5, y: 0.4, z: 0);
      ptsZ[8] = const Landmark3D(x: 0.5, y: 0.2, z: 0);

      expect(jzOnlyJ.getPose(ptsZ, 480, 640), isNull);

      final jzBoth = JzDetector();
      expect(jzBoth.getPose(ptsZ, 480, 640), 'Z');
    });
  });
}
