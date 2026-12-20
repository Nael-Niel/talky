import 'dart:math';

class Landmark3D {
  final double x;
  final double y;
  final double z;

  const Landmark3D({
    required this.x,
    required this.y,
    required this.z,
  });
}

class DetectedHand {
  final List<Landmark3D> landmarks;
  final String? handedness;

  const DetectedHand({
    required this.landmarks,
    this.handedness,
  });
}

class NormalizedHand {
  final List<double> features63;
  final double wristX;
  final double wristY;
  final double scale;

  const NormalizedHand({
    required this.features63,
    required this.wristX,
    required this.wristY,
    required this.scale,
  });
}

class KataFrameSample {
  final NormalizedHand? rightSlot; // Indeks 0..62 (label 'Left' di kamera cermin)
  final NormalizedHand? leftSlot; // Indeks 63..125 (label 'Right' di kamera cermin)

  const KataFrameSample({
    this.rightSlot,
    this.leftSlot,
  });

  bool get hasAnyHand => rightSlot != null || leftSlot != null;
}

class SibiNormalizer {
  static List<double>? normalize(List<Landmark3D> landmarks) {
    if (landmarks.length != 21) {
      return null;
    }

    final wrist = landmarks[0];
    final translated = List<Landmark3D>.generate(21, (i) {
      return Landmark3D(
        x: landmarks[i].x - wrist.x,
        y: landmarks[i].y - wrist.y,
        z: landmarks[i].z - wrist.z,
      );
    });

    double maxDistance = 0.0;
    for (final pt in translated) {
      final dist = sqrt(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z);
      if (dist > maxDistance) {
        maxDistance = dist;
      }
    }

    if (maxDistance < 1e-6) {
      return null;
    }

    final List<double> normalized63 = [];
    for (final pt in translated) {
      normalized63.add(pt.x / maxDistance);
      normalized63.add(pt.y / maxDistance);
      normalized63.add(pt.z / maxDistance);
    }

    return normalized63;
  }

  static NormalizedHand? normalizeWithScale(List<Landmark3D> landmarks) {
    final features63 = normalize(landmarks);
    if (features63 == null) return null;

    final wrist = landmarks[0];
    double maxDistance = 0.0;
    for (final pt in landmarks) {
      final dx = pt.x - wrist.x;
      final dy = pt.y - wrist.y;
      final dz = pt.z - wrist.z;
      final dist = sqrt(dx * dx + dy * dy + dz * dz);
      if (dist > maxDistance) {
        maxDistance = dist;
      }
    }
    if (maxDistance < 1e-6) return null;

    return NormalizedHand(
      features63: features63,
      wristX: wrist.x,
      wristY: wrist.y,
      scale: maxDistance,
    );
  }

  /// Memetakan 1 atau 2 tangan ke slot kanan (0..62) dan slot kiri (63..125)
  /// sesuai konvensi kamera cermin talky_common.py.
  static KataFrameSample extractTwoHandSlots(List<DetectedHand> hands) {
    if (hands.isEmpty) return const KataFrameSample();

    NormalizedHand? rightSlot;
    NormalizedHand? leftSlot;

    final valid = <({DetectedHand hand, NormalizedHand norm})>[];
    for (final h in hands.take(2)) {
      final norm = normalizeWithScale(h.landmarks);
      if (norm != null) {
        valid.add((hand: h, norm: norm));
      }
    }

    if (valid.isEmpty) return const KataFrameSample();

    if (valid.length == 1) {
      final item = valid.first;
      if (item.hand.handedness == 'Right') {
        leftSlot = item.norm;
      } else {
        // Default untuk 1 tangan (dan handedness 'Left' di kamera cermin) masuk slot kanan
        rightSlot = item.norm;
      }
      return KataFrameSample(rightSlot: rightSlot, leftSlot: leftSlot);
    }

    final first = valid[0];
    final second = valid[1];
    final h1 = first.hand.handedness;
    final h2 = second.hand.handedness;
    final wristsApart = (first.norm.wristX - second.norm.wristX).abs() >= 0.14;

    if (!wristsApart && h1 != null && h2 != null && h1 != h2) {
      for (final item in valid) {
        if (item.hand.handedness == 'Left') {
          rightSlot = item.norm;
        } else {
          leftSlot = item.norm;
        }
      }
    } else {
      // Urutkan berdasarkan koordinat x pergelangan di layar cermin:
      // x lebih kecil = sisi kiri layar (tangan kiri), x lebih besar = sisi kanan (tangan kanan)
      valid.sort((a, b) => a.norm.wristX.compareTo(b.norm.wristX));
      leftSlot = valid[0].norm;
      rightSlot = valid[1].norm;
    }

    return KataFrameSample(rightSlot: rightSlot, leftSlot: leftSlot);
  }

  /// Menghasilkan vektor 126 fitur dari [KataFrameSample] yang sudah dipetakan slotnya.
  static List<double>? slotsTo126(KataFrameSample slots) {
    if (!slots.hasAnyHand) return null;

    final out = List<double>.filled(126, 0.0);
    if (slots.rightSlot != null) {
      out.setRange(0, 63, slots.rightSlot!.features63);
    }
    if (slots.leftSlot != null) {
      out.setRange(63, 126, slots.leftSlot!.features63);
    }
    return out;
  }

  /// Menghasilkan vektor 126 fitur untuk abjad 2 tangan (BISINDO).
  static List<double>? normalizeTwoHands(List<DetectedHand> hands) {
    return slotsTo126(extractTwoHandSlots(hands));
  }

  /// Menghasilkan matriks [30, 132] fitur spasio-temporal untuk model 1D-CNN Kata Sapaan.
  /// Indeks 0..62: bentuk tangan kanan, 63..125: bentuk tangan kiri,
  /// 126..128: (dx_r, dy_r, dscale_r), 129..131: (dx_l, dy_l, dscale_l).
  /// Jika [resampleShort] bernilai true dan jumlah frame kurang dari [sequenceLength],
  /// jendela frame direntangkan merata ke [sequenceLength] (menghindari zero-padding).
  static List<List<double>> buildKataSequenceFeatures(
    List<KataFrameSample> frames, {
    int sequenceLength = 30,
    bool resampleShort = false,
  }) {
    final seq = List<List<double>>.generate(
      sequenceLength,
      (_) => List<double>.filled(132, 0.0),
    );
    if (frames.isEmpty) return seq;

    final start = frames.length > sequenceLength ? frames.length - sequenceLength : 0;
    final window = frames.sublist(start);
    List<KataFrameSample> seqFrames = window;
    int offset = sequenceLength - window.length;
    if (resampleShort && window.length < sequenceLength) {
      if (window.length == 1) {
        seqFrames = List<KataFrameSample>.filled(sequenceLength, window.first);
      } else {
        seqFrames = List<KataFrameSample>.generate(sequenceLength, (i) {
          final srcIdx =
              (i * (window.length - 1) / (sequenceLength - 1)).round();
          return window[srcIdx];
        });
      }
      offset = 0;
    }

    double sumWxR = 0, sumWyR = 0, sumScR = 0;
    int countR = 0;
    double sumWxL = 0, sumWyL = 0, sumScL = 0;
    int countL = 0;

    for (final f in seqFrames) {
      final r = f.rightSlot;
      if (r != null && r.scale > 1e-6) {
        sumWxR += r.wristX;
        sumWyR += r.wristY;
        sumScR += r.scale;
        countR++;
      }
      final l = f.leftSlot;
      if (l != null && l.scale > 1e-6) {
        sumWxL += l.wristX;
        sumWyL += l.wristY;
        sumScL += l.scale;
        countL++;
      }
    }

    final meanWxR = countR > 0 ? sumWxR / countR : 0.0;
    final meanWyR = countR > 0 ? sumWyR / countR : 0.0;
    final meanScR = countR > 0 ? sumScR / countR : 0.0;

    final meanWxL = countL > 0 ? sumWxL / countL : 0.0;
    final meanWyL = countL > 0 ? sumWyL / countL : 0.0;
    final meanScL = countL > 0 ? sumScL / countL : 0.0;

    for (var i = 0; i < seqFrames.length; i++) {
      final f = seqFrames[i];
      final row = seq[offset + i];

      final r = f.rightSlot;
      if (r != null) {
        row.setRange(0, 63, r.features63);
        if (r.scale > 1e-6 && meanScR > 1e-6) {
          row[126] = ((r.wristX - meanWxR) / meanScR).clamp(-4.0, 4.0);
          row[127] = ((r.wristY - meanWyR) / meanScR).clamp(-4.0, 4.0);
          row[128] = log(r.scale / meanScR).clamp(-2.0, 2.0);
        }
      }

      final l = f.leftSlot;
      if (l != null) {
        row.setRange(63, 126, l.features63);
        if (l.scale > 1e-6 && meanScL > 1e-6) {
          row[129] = ((l.wristX - meanWxL) / meanScL).clamp(-4.0, 4.0);
          row[130] = ((l.wristY - meanWyL) / meanScL).clamp(-4.0, 4.0);
          row[131] = log(l.scale / meanScL).clamp(-2.0, 2.0);
        }
      }
    }

    return seq;
  }

  /// Menjaga konsistensi slot terhadap frame sebelumnya saat handedness tidak tersedia:
  /// 1. Jika 2 tangan -> 1 tangan: cocokkan ke slot terdekat agar tangan kiri yang bertahan tidak loncat.
  /// 2. Jika 2 tangan -> 2 tangan dengan pergelangan berdekatan/menyilang: pertahankan pasangan slot terdekat.
  static KataFrameSample alignWithPrevious(
    KataFrameSample current,
    KataFrameSample? prev, {
    bool hasExplicitHandedness = false,
  }) {
    if (prev == null || hasExplicitHandedness) return current;

    double dist2(NormalizedHand a, NormalizedHand b) {
      final dx = a.wristX - b.wristX;
      final dy = a.wristY - b.wristY;
      return dx * dx + dy * dy;
    }

    if (prev.rightSlot != null &&
        prev.leftSlot != null &&
        current.rightSlot != null &&
        current.leftSlot != null) {
      final cr = current.rightSlot!;
      final cl = current.leftSlot!;
      // Hanya cek pertukaran jika kedua pergelangan cukup dekat atau saling menyilang
      if ((cr.wristX - cl.wristX).abs() < 0.20) {
        final pr = prev.rightSlot!;
        final pl = prev.leftSlot!;
        final keepCost = dist2(cr, pr) + dist2(cl, pl);
        final swapCost = dist2(cl, pr) + dist2(cr, pl);
        if (swapCost * 1.15 < keepCost) {
          return KataFrameSample(rightSlot: cl, leftSlot: cr);
        }
      }
      return current;
    }

    if (prev.rightSlot != null &&
        prev.leftSlot != null &&
        current.rightSlot != null &&
        current.leftSlot == null) {
      final cand = current.rightSlot!;
      final dr = dist2(cand, prev.rightSlot!);
      final dl = dist2(cand, prev.leftSlot!);
      if (dl * 1.25 < dr) {
        return KataFrameSample(leftSlot: cand);
      }
    }
    return current;
  }

  /// Memutar koordinat ternormalisasi [0..1] searah jarum jam sebesar [sensorOrientation]
  /// (0, 90, 180, 270) agar selaras dari ruang sensor mentah Android ke tampilan tegak.
  static ({double x, double y}) rotateNormalizedPoint(
    double x,
    double y,
    int sensorOrientation,
  ) {
    final angle = ((sensorOrientation % 360) + 360) % 360;
    return switch (angle) {
      90 => (x: 1.0 - y, y: x),
      180 => (x: 1.0 - x, y: 1.0 - y),
      270 => (x: y, y: 1.0 - x),
      _ => (x: x, y: y),
    };
  }

  /// Menghitung perpindahan rata-rata 21 titik ternormalisasi per slot tangan
  /// agar urutan hands[0]/hands[1] yang tertukar atau 1 tangan hilang tidak memicu lonjakan palsu.
  static double computeSlotMotion(KataFrameSample current, KataFrameSample? prev) {
    if (prev == null) return 0.0;

    double motionFor(NormalizedHand? a, NormalizedHand? b) {
      if (a == null || b == null) return -1.0;
      final dwx = a.wristX - b.wristX;
      final dwy = a.wristY - b.wristY;
      final wristMove = sqrt(dwx * dwx + dwy * dwy);

      final maxScale = max(a.scale, b.scale);
      final scaleMove =
          maxScale > 1e-6 ? ((a.scale - b.scale).abs() / maxScale) * 0.35 : 0.0;

      double shapeSum = 0.0;
      for (var i = 0; i < 21; i++) {
        final dx = a.features63[i * 3] - b.features63[i * 3];
        final dy = a.features63[i * 3 + 1] - b.features63[i * 3 + 1];
        final dz = a.features63[i * 3 + 2] - b.features63[i * 3 + 2];
        shapeSum += sqrt(dx * dx + dy * dy + dz * dz);
      }
      final shapeMove = shapeSum / 21.0;
      return max(wristMove, max(scaleMove, shapeMove * 0.35));
    }

    final mr = motionFor(current.rightSlot, prev.rightSlot);
    final ml = motionFor(current.leftSlot, prev.leftSlot);
    if (mr >= 0 && ml >= 0) return max(mr, ml);
    if (mr >= 0) return mr;
    if (ml >= 0) return ml;
    return 0.0;
  }

  /// Menghitung rentang perjalanan pergelangan (Euclidean max-min) secara terpisah
  /// untuk masing-masing slot tangan sehingga hilangnya salah satu tangan tidak menghasilkan rentang palsu.
  static double computeSlotWristRange(
    List<KataFrameSample> frames, {
    int? lastN,
    int minSamples = 8,
  }) {
    if (frames.length < minSamples) return 0.0;
    final start = (lastN != null && frames.length > lastN) ? frames.length - lastN : 0;
    final slice = frames.sublist(start);

    double rangeFor(NormalizedHand? Function(KataFrameSample) pick) {
      double minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
      int count = 0;
      for (final f in slice) {
        final slot = pick(f);
        if (slot == null) continue;
        if (slot.wristX < minX) minX = slot.wristX;
        if (slot.wristX > maxX) maxX = slot.wristX;
        if (slot.wristY < minY) minY = slot.wristY;
        if (slot.wristY > maxY) maxY = slot.wristY;
        count++;
      }
      if (count < minSamples) return 0.0;
      final dx = maxX - minX;
      final dy = maxY - minY;
      return sqrt(dx * dx + dy * dy);
    }

    return max(rangeFor((f) => f.rightSlot), rangeFor((f) => f.leftSlot));
  }

  /// Mengukur rata-rata rentang perubahan bentuk jari ternormalisasi (max-min tiap fitur 63)
  /// pada slot aktif; memisahkan rotasi pergelangan/jari di tempat (MAAF, APA, TEMAN) dari pose diam.
  static double computeSlotShapeSpread(
    List<KataFrameSample> frames, {
    int minSamples = 8,
  }) {
    if (frames.length < minSamples) return 0.0;

    double spreadFor(NormalizedHand? Function(KataFrameSample) pick) {
      final minV = List<double>.filled(63, 1e9);
      final maxV = List<double>.filled(63, -1e9);
      int count = 0;
      for (final f in frames) {
        final slot = pick(f);
        if (slot == null) continue;
        for (var i = 0; i < 63; i++) {
          final v = slot.features63[i];
          if (v < minV[i]) minV[i] = v;
          if (v > maxV[i]) maxV[i] = v;
        }
        count++;
      }
      if (count < minSamples) return 0.0;
      double sum = 0.0;
      for (var i = 0; i < 63; i++) {
        sum += maxV[i] - minV[i];
      }
      return sum / 63.0;
    }

    return max(spreadFor((f) => f.rightSlot), spreadFor((f) => f.leftSlot));
  }

  /// Mengukur rasio perubahan kedalaman (maxScale / minScale) pada jendela aktif
  /// untuk mendeteksi gestur maju-mundur terhadap kamera (SELAMAT, SAYA, TERIMA_KASIH).
  static double computeSlotScaleRatio(
    List<KataFrameSample> frames, {
    int minSamples = 8,
  }) {
    if (frames.length < minSamples) return 1.0;

    double ratioFor(NormalizedHand? Function(KataFrameSample) pick) {
      double minS = 1e9, maxS = 0.0;
      int count = 0;
      for (final f in frames) {
        final slot = pick(f);
        if (slot == null || slot.scale <= 1e-6) continue;
        if (slot.scale < minS) minS = slot.scale;
        if (slot.scale > maxS) maxS = slot.scale;
        count++;
      }
      if (count < minSamples || minS <= 1e-6) return 1.0;
      return maxS / minS;
    }

    return max(ratioFor((f) => f.rightSlot), ratioFor((f) => f.leftSlot));
  }

  /// Memangkas frame diam di awal buffer (termasuk setelah kedipan singkat)
  /// agar jendela Kata fokus tepat pada segmen gerakan aktif terbaru.
  static ({List<KataFrameSample> frames, List<double> motions})
      extractActiveGestureWindow(
    List<KataFrameSample> frames,
    List<double> motions, {
    int minFrames = 12,
    double startThreshold = 0.015,
  }) {
    final len = min(frames.length, motions.length);
    if (len <= minFrames) {
      return (frames: frames.sublist(0, len), motions: motions.sublist(0, len));
    }

    // Cari jeda diam terakhir (>= 3 frame tenang berturut-turut) sebelum batas minFrames
    int startIdx = 0;
    int quietRun = 0;
    final searchLimit = len - minFrames;
    for (var i = 0; i < searchLimit; i++) {
      if (motions[i] < startThreshold) {
        quietRun++;
        if (quietRun >= 3) {
          startIdx = i + 1;
        }
      } else {
        quietRun = 0;
      }
    }

    // Jika masih ada sisa frame diam tepat setelah startIdx, geser ke awal gerakan pertama
    while (startIdx < searchLimit && motions[startIdx] < startThreshold) {
      startIdx++;
    }
    if (startIdx > 0 && motions[startIdx - 1] < startThreshold) {
      startIdx = max(0, startIdx - 1);
    }

    return (
      frames: frames.sublist(startIdx, len),
      motions: motions.sublist(startIdx, len),
    );
  }

  /// Mengonversi urutan 1-tangan pada slot kiri menjadi slot kanan (cermin X)
  /// sebagai cadangan bila pengguna memperagakan kata 1-tangan dengan tangan kiri.
  static List<KataFrameSample> mirrorLeftToRightSlot(
    List<KataFrameSample> frames,
  ) {
    return frames.map((f) {
      final l = f.leftSlot;
      if (l == null || f.rightSlot != null) return f;
      final mir63 = List<double>.from(l.features63);
      for (var i = 0; i < 21; i++) {
        mir63[i * 3] = -mir63[i * 3];
      }
      return KataFrameSample(
        rightSlot: NormalizedHand(
          features63: mir63,
          wristX: 1.0 - l.wristX,
          wristY: l.wristY,
          scale: l.scale,
        ),
      );
    }).toList();
  }

  /// Memastikan jendela Kata Sapaan benar-benar berisi gerakan kata aktif terkini
  /// (bukan pose diam, getaran HP genggam, atau sisa gerakan masuk kamera).
  static bool isDynamicWordMotion({
    required List<KataFrameSample> frames,
    required List<double> motionHistory,
    int minActiveFrames = 12,
    double recentMotionThreshold = 0.016,
    int minRecentMovingFrames = 4,
    double minRecentAvgMotion = 0.012,
    double minFullWristRange = 0.065,
    double minRecentWristRange = 0.045,
    double minScaleRatio = 1.16,
    double minShapeSpread = 0.085,
  }) {
    if (frames.length < minActiveFrames || motionHistory.isEmpty) return false;

    final recentStart = motionHistory.length > 16 ? motionHistory.length - 16 : 0;
    final recentMotions = motionHistory.sublist(recentStart);
    final recentMovingCount =
        recentMotions.where((m) => m >= recentMotionThreshold).length;
    final recentAvg =
        recentMotions.reduce((a, b) => a + b) / recentMotions.length;

    if (recentAvg < minRecentAvgMotion) return false;

    final recentRange = computeSlotWristRange(frames, lastN: 16, minSamples: 6);
    final fullRange = computeSlotWristRange(frames, minSamples: 8);
    final scaleRatio = computeSlotScaleRatio(frames, minSamples: 8);
    final shapeSpread = computeSlotShapeSpread(frames, minSamples: 8);

    final recentHasActivity = recentMovingCount >= minRecentMovingFrames ||
        recentRange >= minRecentWristRange;
    final fullHasEnergy = fullRange >= minFullWristRange ||
        scaleRatio >= minScaleRatio ||
        shapeSpread >= minShapeSpread;

    return recentHasActivity && fullHasEnergy;
  }

  /// Membedakan huruf `C` terbuka dari `O` tertutup pada vektor 63 fitur ternormalisasi.
  /// Mengembalikan true bila jarak jempol (#4) ke telunjuk (#8) & jari tengah (#12) terbuka
  /// dengan lengkungan C rapat (#8-#12 berdekatan), sehingga mencegah C tertukar menjadi O.
  static bool isOpenCShape(List<double> norm63) {
    if (norm63.length != 63) return false;

    double distBetween(int a, int b) {
      final dx = norm63[a * 3] - norm63[b * 3];
      final dy = norm63[a * 3 + 1] - norm63[b * 3 + 1];
      final dz = norm63[a * 3 + 2] - norm63[b * 3 + 2];
      return sqrt(dx * dx + dy * dy + dz * dz);
    }

    double radius(int a) {
      final x = norm63[a * 3];
      final y = norm63[a * 3 + 1];
      final z = norm63[a * 3 + 2];
      return sqrt(x * x + y * y + z * z);
    }

    final d48 = distBetween(4, 8);
    final d412 = distBetween(4, 12);
    final d812 = distBetween(8, 12);
    final r5 = radius(5);
    final r8 = radius(8);
    final r9 = radius(9);
    final r12 = radius(12);
    final r20 = radius(20);

    return d48 >= 0.24 &&
        d412 >= 0.24 &&
        d812 <= 0.22 &&
        r8 > r5 * 1.15 &&
        r12 > r9 * 1.15 &&
        r20 <= r8 * 1.15;
  }
}
