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

/// Representasi 1 tangan terdeteksi untuk normalisasi multi-tangan (Mode Kata).
class DetectedHand {
  final List<Landmark3D> landmarks;

  /// Label handedness mengikuti konvensi frame bercermin Python (talky_common.py):
  /// - 'Left'  -> tangan kanan pengguna (Slot 0..62)
  /// - 'Right' -> tangan kiri pengguna (Slot 63..125)
  /// - '?'     -> fallback posisi horizontal pergelangan tangan
  final String handedness;

  const DetectedHand({
    required this.landmarks,
    required this.handedness,
  });
}

/// Hasil normalisasi per frame untuk Mode Kata beserta posisi wrist, skala mentah,
/// dan meta bahu/hidung PoseLandmarker sebelum perakitan sekuens 138 fitur.
class KataFrameWithMeta {
  static const List<double> emptyPoseMeta = <double>[0.0, 0.0, 0.0, 0.0, 0.0];

  final List<double> norm126;
  final List<double> meta6;
  /// [sh_cx, sh_cy, sh_w, nose_y, sh_tilt] (0 semua jika PoseLandmarker tidak tersedia).
  final List<double> poseMeta5;

  const KataFrameWithMeta({
    required this.norm126,
    required this.meta6,
    this.poseMeta5 = emptyPoseMeta,
  });
}

class _NormalizedSlot {
  final List<double> norm63;
  final double wx;
  final double wy;
  final double scale;

  const _NormalizedSlot(this.norm63, this.wx, this.wy, this.scale);
}

class SibiNormalizer {
  static const int numKataFeatures = 138;

  /// Jumlah tangan acuan tiap huruf BISINDO sesuai poster standar (`talky_common.py`).
  static const Map<String, int> bisindoExpectedHands = {
    'C': 1,
    'E': 1,
    'I': 1,
    'J': 1,
    'L': 1,
    'O': 1,
    'R': 1,
    'U': 1,
    'V': 1,
    'Z': 1,
    'A': 2,
    'B': 2,
    'D': 2,
    'F': 2,
    'G': 2,
    'H': 2,
    'K': 2,
    'M': 2,
    'N': 2,
    'P': 2,
    'Q': 2,
    'S': 2,
    'T': 2,
    'W': 2,
    'X': 2,
    'Y': 2,
  };

  static const List<int> _fingertipIdxs = [4, 8, 12, 16, 20];

  /// 9 fitur rotasi-invarian untuk satu slot tangan (63 float ternormalisasi),
  /// identik dengan `hand_signature_63()` di `talky_common.py`:
  /// `[5 ujung jari ke pergelangan (4,8,12,16,20), d(4,5), d(4,8), d(4,9), proyeksi keluar jempol]`.
  static List<double> handSignature63(List<double> vec63) {
    final out = List<double>.filled(9, 0.0);
    if (vec63.length < 63) return out;

    var active = false;
    for (var i = 0; i < 63; i++) {
      if (vec63[i] != 0.0) {
        active = true;
        break;
      }
    }
    if (!active) return out;

    double normAt(int idx) {
      final b = idx * 3;
      final x = vec63[b];
      final y = vec63[b + 1];
      final z = vec63[b + 2];
      return sqrt(x * x + y * y + z * z);
    }

    double distBetween(int a, int b) {
      final ba = a * 3;
      final bb = b * 3;
      final dx = vec63[ba] - vec63[bb];
      final dy = vec63[ba + 1] - vec63[bb + 1];
      final dz = vec63[ba + 2] - vec63[bb + 2];
      return sqrt(dx * dx + dy * dy + dz * dz);
    }

    var maxNorm = 0.0;
    for (var i = 0; i < 21; i++) {
      final n = normAt(i);
      if (n > maxNorm) maxNorm = n;
    }
    final scale = max(maxNorm, 1e-6);

    for (var k = 0; k < _fingertipIdxs.length; k++) {
      out[k] = normAt(_fingertipIdxs[k]) / scale;
    }
    out[5] = distBetween(4, 5) / scale;
    out[6] = distBetween(4, 8) / scale;
    out[7] = distBetween(4, 9) / scale;

    final ax = vec63[5 * 3] - vec63[9 * 3];
    final ay = vec63[5 * 3 + 1] - vec63[9 * 3 + 1];
    final az = vec63[5 * 3 + 2] - vec63[9 * 3 + 2];
    final axisN = max(sqrt(ax * ax + ay * ay + az * az), 1e-6);
    final dx45 = vec63[4 * 3] - vec63[5 * 3];
    final dy45 = vec63[4 * 3 + 1] - vec63[5 * 3 + 1];
    final dz45 = vec63[4 * 3 + 2] - vec63[5 * 3 + 2];
    out[8] = (dx45 * ax + dy45 * ay + dz45 * az) / (axisN * scale);

    return out;
  }

  /// Gabungkan 9 fitur tangan kanan + 9 fitur tangan kiri -> 18 fitur rotasi-invarian
  /// (`hand_signature_126()` di `talky_common.py`).
  static List<double> handSignature126(List<double> vec126) {
    if (vec126.length < 126) {
      return List<double>.filled(18, 0.0);
    }
    return <double>[
      ...handSignature63(vec126.sublist(0, 63)),
      ...handSignature63(vec126.sublist(63, 126)),
    ];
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

  static _NormalizedSlot _normalizeHandSlot(List<Landmark3D>? pts) {
    if (pts == null) {
      return _NormalizedSlot(List<double>.filled(63, 0.0), 0.0, 0.0, 0.0);
    }
    final norm = normalize(pts);
    if (norm == null) {
      return _NormalizedSlot(List<double>.filled(63, 0.0), 0.0, 0.0, 0.0);
    }
    final wrist = pts[0];
    var maxDistance = 0.0;
    for (var i = 1; i < pts.length; i++) {
      final dx = pts[i].x - wrist.x;
      final dy = pts[i].y - wrist.y;
      final dz = pts[i].z - wrist.z;
      final dist = sqrt(dx * dx + dy * dy + dz * dz);
      if (dist > maxDistance) {
        maxDistance = dist;
      }
    }
    return _NormalizedSlot(norm, wrist.x, wrist.y, maxDistance);
  }

  /// Normalisasi hingga 2 tangan menjadi 126 fitur plus meta wrist, skala, & bahu
  /// (`normalize_two_hands_with_meta()` di `talky_common.py`).
  static KataFrameWithMeta? normalizeTwoHandsWithMeta(
    List<DetectedHand> hands, {
    List<double>? poseMeta5,
  }) {
    if (hands.isEmpty) {
      return null;
    }

    final List<Landmark3D>? ptsR;
    final List<Landmark3D>? ptsL;
    if (hands.length == 1) {
      if (hands[0].handedness == 'Right') {
        ptsR = null;
        ptsL = hands[0].landmarks;
      } else {
        ptsR = hands[0].landmarks;
        ptsL = null;
      }
    } else {
      final h1 = hands[0];
      final h2 = hands[1];
      if (h1.landmarks.length != 21 || h2.landmarks.length != 21) {
        return null;
      }

      if (h1.handedness == 'Left' && h2.handedness == 'Right') {
        ptsR = h1.landmarks;
        ptsL = h2.landmarks;
      } else if (h1.handedness == 'Right' && h2.handedness == 'Left') {
        ptsR = h2.landmarks;
        ptsL = h1.landmarks;
      } else if (h1.landmarks[0].x >= h2.landmarks[0].x) {
        ptsR = h1.landmarks;
        ptsL = h2.landmarks;
      } else {
        ptsR = h2.landmarks;
        ptsL = h1.landmarks;
      }
    }

    final slotR = _normalizeHandSlot(ptsR);
    final slotL = _normalizeHandSlot(ptsL);
    if (slotR.scale < 1e-6 && slotL.scale < 1e-6) {
      return null;
    }

    return KataFrameWithMeta(
      norm126: <double>[...slotR.norm63, ...slotL.norm63],
      meta6: <double>[
        slotR.wx,
        slotR.wy,
        slotR.scale,
        slotL.wx,
        slotL.wy,
        slotL.scale,
      ],
      poseMeta5: (poseMeta5 != null && poseMeta5.length >= 5)
          ? List<double>.of(poseMeta5.take(5), growable: false)
          : KataFrameWithMeta.emptyPoseMeta,
    );
  }

  /// Normalisasi hingga 2 tangan menjadi 126 fitur (63 tangan kanan + 63 tangan kiri),
  /// identik dengan `normalize_two_hands()` pada `talky_common.py`.
  static List<double>? normalizeTwoHands(List<DetectedHand> hands) {
    return normalizeTwoHandsWithMeta(hands)?.norm126;
  }

  /// Mengubah sekuens T frame [KataFrameWithMeta] menjadi sekuens [T x 138] fitur:
  /// - 0..125   : bentuk jari ternormalisasi (slot kanan + kiri)
  /// - 126..131 : gerak global relatif terhadap rata-rata sekuens tiap tangan
  ///              [dx_r, dy_r, dscale_r, dx_l, dy_l, dscale_l]
  /// - 132..137 : fitur bahu/pose & jarak antar-tangan
  ///              [sh_dy, sh_nose_dy, sh_tilt, hand_gap_x, wr_r_rel_sh_y, wr_l_rel_sh_y]
  ///              persis `build_kata_sequence_features()` di `talky_common.py`.
  static List<List<double>> buildKataSequenceFeatures(
    List<KataFrameWithMeta> frames,
  ) {
    if (frames.isEmpty) {
      return const [];
    }
    final tLen = frames.length;
    final motion = List<List<double>>.generate(
      tLen,
      (_) => List<double>.filled(6, 0.0),
      growable: false,
    );
    final poseFeats = List<List<double>>.generate(
      tLen,
      (_) => List<double>.filled(6, 0.0),
      growable: false,
    );

    for (var handIdx = 0; handIdx < 2; handIdx++) {
      final base = handIdx * 3;
      var activeCount = 0;
      var sumWx = 0.0;
      var sumWy = 0.0;
      var sumSc = 0.0;

      for (var t = 0; t < tLen; t++) {
        final meta = frames[t].meta6;
        final sc = meta[base + 2];
        if (sc > 1e-6) {
          activeCount++;
          sumWx += meta[base];
          sumWy += meta[base + 1];
          sumSc += sc;
        }
      }

      if (activeCount == 0) continue;
      final meanWx = sumWx / activeCount;
      final meanWy = sumWy / activeCount;
      final meanSc = max(sumSc / activeCount, 1e-6);

      for (var t = 0; t < tLen; t++) {
        final meta = frames[t].meta6;
        final sc = meta[base + 2];
        if (sc > 1e-6) {
          motion[t][base] =
              ((meta[base] - meanWx) / meanSc).clamp(-4.0, 4.0).toDouble();
          motion[t][base + 1] =
              ((meta[base + 1] - meanWy) / meanSc).clamp(-4.0, 4.0).toDouble();
          motion[t][base + 2] =
              log(sc / meanSc).clamp(-2.0, 2.0).toDouble();
        }
      }
    }

    // Fitur Pose bahu (kolom 132..137)
    var poseCount = 0;
    var sumShCy = 0.0;
    var sumShW = 0.0;
    var sumShNose = 0.0;
    final shNoseRatio = List<double>.filled(tLen, 0.0);
    for (var t = 0; t < tLen; t++) {
      final pm = frames[t].poseMeta5;
      if (pm.length >= 5 && pm[2] > 1e-6) {
        poseCount++;
        sumShCy += pm[1];
        sumShW += pm[2];
        final r = (pm[1] - pm[3]) / max(pm[2], 1e-6);
        shNoseRatio[t] = r;
        sumShNose += r;
      }
    }

    final meanShW = poseCount > 0 ? sumShW / poseCount : 0.0;
    if (poseCount > 0) {
      final meanShCy = sumShCy / poseCount;
      final meanShNose = sumShNose / poseCount;
      final denomMeanShW = max(meanShW, 1e-6);
      for (var t = 0; t < tLen; t++) {
        final pm = frames[t].poseMeta5;
        if (pm.length >= 5 && pm[2] > 1e-6) {
          final shCy = pm[1];
          final shW = max(pm[2], 1e-6);
          poseFeats[t][0] = ((shCy - meanShCy) / denomMeanShW).clamp(-2.0, 2.0).toDouble();
          poseFeats[t][1] = (shNoseRatio[t] - meanShNose).clamp(-2.0, 2.0).toDouble();
          poseFeats[t][2] = (pm[4] / shW).clamp(-1.5, 1.5).toDouble();

          final meta = frames[t].meta6;
          if (meta[2] > 1e-6) {
            poseFeats[t][4] = ((meta[1] - shCy) / shW).clamp(-3.0, 3.0).toDouble();
          }
          if (meta[5] > 1e-6) {
            poseFeats[t][5] = ((meta[4] - shCy) / shW).clamp(-3.0, 3.0).toDouble();
          }
        }
      }
    }

    for (var t = 0; t < tLen; t++) {
      final meta = frames[t].meta6;
      if (meta[2] > 1e-6 && meta[5] > 1e-6) {
        final pm = frames[t].poseMeta5;
        final double refSc;
        if (meanShW > 1e-6) {
          refSc = (pm.length >= 5 && pm[2] > 1e-6) ? pm[2] : meanShW;
        } else {
          refSc = 0.5 * (meta[2] + meta[5]);
        }
        poseFeats[t][3] =
            ((meta[0] - meta[3]).abs() / max(refSc, 1e-6)).clamp(0.0, 4.0).toDouble();
      }
    }

    return List<List<double>>.generate(tLen, (t) {
      return <double>[...frames[t].norm126, ...motion[t], ...poseFeats[t]];
    }, growable: false);
  }

  /// Mengubah 6 nilai mentah [p0.x, p0.y, p11.x, p11.y, p12.x, p12.y] dari
  /// PoseLandmarker Android (ruang sensor mentah) menjadi poseMeta5
  /// [sh_cx, sh_cy, sh_w, nose_y, sh_tilt] pada ruang potret tegak.
  static List<double>? poseMeta5FromRawLandmarks(
    List<double> raw6,
    int sensorOrientation,
  ) {
    if (raw6.length < 6) return null;
    final p0 = rotateNormalizedPoint(raw6[0], raw6[1], sensorOrientation);
    final p11 = rotateNormalizedPoint(raw6[2], raw6[3], sensorOrientation);
    final p12 = rotateNormalizedPoint(raw6[4], raw6[5], sensorOrientation);
    final dx = p11.x - p12.x;
    final dy = p11.y - p12.y;
    final shW = sqrt(dx * dx + dy * dy);
    if (shW <= 1e-6) return null;
    return <double>[
      0.5 * (p11.x + p12.x),
      0.5 * (p11.y + p12.y),
      shW,
      p0.y,
      p12.y - p11.y,
    ];
  }
}
