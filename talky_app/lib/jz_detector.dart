import 'dart:math';
import 'package:flutter/widgets.dart';
import 'sibi_normalizer.dart';

/// Titik koordinat 2D untuk perhitungan jarak dan trajektori gerak
class Point2D {
  final double x;
  final double y;
  const Point2D(this.x, this.y);

  double distanceTo(Point2D other) {
    final dx = x - other.x;
    final dy = y - other.y;
    return sqrt(dx * dx + dy * dy);
  }
}

/// Titik jejak lintasan ujung jari dengan catatan waktu
class TrailPoint {
  final double timestamp; // Waktu dalam detik
  final double x;
  final double y;
  const TrailPoint(this.timestamp, this.x, this.y);
}

class _RSample {
  final double timestamp;
  final double d412;
  final double d812;
  final double e12;
  const _RSample(this.timestamp, this.d412, this.d812, this.e12);
}

/// Modul deteksi huruf bergerak J, Z, dan R (jentikan jari BISINDO) berbasis aturan.
/// Sesuai spesifikasi `abjad/gerak_jz.py`:
/// - Huruf J: Ujung kelingking membentuk lengkungan ke bawah seperti kail.
/// - Huruf Z (SIBI): Ujung telunjuk membentuk pola zig-zag di udara.
/// - Huruf R (BISINDO): Jari tengah menjentik menjauh dari ibu jari/telunjuk.
class JzDetector {
  static const Set<String> supportedLetters = {'J', 'Z', 'R'};

  bool flipX;
  final Set<String> enabledLetters;
  final Map<String, List<TrailPoint>> _trails;
  final List<_RSample> _rHist = [];
  String? _lastLetter;
  double _lastTime = -cooldownSec;
  String? _pose;
  double _lastHandSize = 0.0;

  static const double windowSec = 1.6;
  static const double maxGapSec = 0.35;
  static const int minPoints = 5;
  static const int minPointsR = 4;
  static const double minPathJ = 1.0;
  static const double minPathZ = 1.6;
  static const double segMin = 0.25;
  static const double rD412Start = 0.42;
  static const double rD812Start = 0.38;
  static const double rJumpMin = 0.30;
  static const double cooldownSec = 1.5;
  static const double motionWindowSec = 0.35;
  static const double motionMinRatio = 0.12;

  JzDetector({
    this.flipX = false,
    Set<String> enabledLetters = const {'J', 'Z'},
  })  : enabledLetters = Set.unmodifiable(
          enabledLetters.where(supportedLetters.contains),
        ),
        _trails = {
          for (final l in enabledLetters.where(supportedLetters.contains))
            l: <TrailPoint>[],
        };

  /// Pose jari yang sedang aktif ('J', 'Z', 'R', atau null)
  String? get currentPose => _pose;

  /// True jika pose sedang pada J atau Z (bukan pose umum R yang juga dipakai U/V/L/Z)
  bool get isTrailPoseActive => _pose == 'J' || _pose == 'Z';

  /// Huruf terakhir yang berhasil dikenali
  String? get lastLetter => _lastLetter;

  /// Daftar jejak lintasan yang sedang aktif
  List<TrailPoint> get activeTrail =>
      (_pose != null && _trails[_pose] != null) ? _trails[_pose]! : const [];

  /// Jejak lintasan ternormalisasi (0.0 - 1.0) untuk penggambaran canvas
  List<Offset> activeTrailNormalized(double w, double h) {
    if (_pose == null || _trails[_pose] == null || w <= 0 || h <= 0) {
      return const [];
    }
    return _trails[_pose]!
        .map((p) => Offset(p.x / w, p.y / h))
        .toList();
  }

  static Point2D _getPoint(dynamic p, double w, double h) {
    if (p is Landmark3D) {
      return Point2D(p.x * w, p.y * h);
    } else if (p is Offset) {
      return Point2D(p.dx * w, p.dy * h);
    } else {
      return Point2D((p.x as num).toDouble() * w, (p.y as num).toDouble() * h);
    }
  }

  bool _isUp(
    List<dynamic> pts,
    int tip,
    int pip,
    double w,
    double h, {
    double ratio = 1.1,
  }) {
    final wrist = _getPoint(pts[0], w, h);
    final ptTip = _getPoint(pts[tip], w, h);
    final ptPip = _getPoint(pts[pip], w, h);
    return ptTip.distanceTo(wrist) > ptPip.distanceTo(wrist) * ratio;
  }

  /// Pose dasar R BISINDO: telunjuk lurus, manis & kelingking terlipat (`_is_r_pose`).
  bool isRPose(List<dynamic> pts, double w, double h) {
    return _isUp(pts, 8, 6, w, h, ratio: 1.05) &&
        !_isUp(pts, 16, 14, w, h) &&
        !_isUp(pts, 20, 18, w, h);
  }

  /// Mengecek pose jari: J jika kelingking saja yang naik, Z jika telunjuk saja yang naik.
  String? getPose(List<dynamic> pts, double w, double h) {
    final idx = _isUp(pts, 8, 6, w, h);
    final mid = _isUp(pts, 12, 10, w, h);
    final ring = _isUp(pts, 16, 14, w, h);
    final pinky = _isUp(pts, 20, 18, w, h);

    if (pinky && !(idx || mid || ring)) return "J";
    if (idx && !(mid || ring || pinky)) return "Z";
    return null;
  }

  List<Point2D>? _resample(List<Point2D> points, {int n = 4}) {
    if (points.isEmpty) return null;
    final List<double> dist = [0.0];
    double total = 0.0;
    for (int i = 0; i < points.length - 1; i++) {
      total += points[i].distanceTo(points[i + 1]);
      dist.add(total);
    }
    if (total == 0) return null;

    final List<Point2D> resampled = [];
    final double step = total / (n - 1);

    for (int i = 0; i < n; i++) {
      final target = (i == n - 1) ? total : i * step;
      int k = 0;
      while (k < dist.length - 2 && dist[k + 1] < target) {
        k++;
      }
      final segDist = dist[k + 1] - dist[k];
      if (segDist <= 0) {
        resampled.add(points[k]);
      } else {
        final alpha = (target - dist[k]) / segDist;
        final rx = points[k].x + alpha * (points[k + 1].x - points[k].x);
        final ry = points[k].y + alpha * (points[k + 1].y - points[k].y);
        resampled.add(Point2D(rx, ry));
      }
    }
    return resampled;
  }

  bool _classify(String letter, List<TrailPoint> trail, double handSize) {
    if (trail.length < minPoints || handSize <= 0) return false;
    final double sx = flipX ? -1.0 : 1.0;
    final points = trail.map((p) => Point2D(p.x * sx, p.y)).toList();
    final p4 = _resample(points, n: 4);
    if (p4 == null || p4.length < 4) return false;

    double totalDist = 0.0;
    for (int i = 0; i < points.length - 1; i++) {
      totalDist += points[i].distanceTo(points[i + 1]);
    }
    final double path = totalDist / handSize;

    final d0 = Point2D((p4[1].x - p4[0].x) / handSize, (p4[1].y - p4[0].y) / handSize);
    final d1 = Point2D((p4[2].x - p4[1].x) / handSize, (p4[2].y - p4[1].y) / handSize);
    final d2 = Point2D((p4[3].x - p4[2].x) / handSize, (p4[3].y - p4[2].y) / handSize);

    if (letter == "J") {
      final double down = (p4[3].y - p4[0].y) / handSize;
      return (path >= minPathJ && down > 0.5 && d0.y > segMin && d2.x < -segMin);
    }

    if (letter == "Z") {
      return (path >= minPathZ &&
          d0.x > segMin &&
          d1.x < -segMin &&
          d1.y > segMin * 0.5 &&
          d2.x > segMin);
    }
    return false;
  }

  /// Deteksi jentikan jari tengah dari ibu jari/telunjuk (`_classify_r` di `gerak_jz.py`).
  bool _classifyR() {
    if (_rHist.length < minPointsR) return false;
    var maxE12 = double.negativeInfinity;
    var min412 = double.infinity;
    var min812 = double.infinity;

    for (var i = 0; i < _rHist.length; i++) {
      final s = _rHist[i];
      if (s.e12 > maxE12) maxE12 = s.e12;
      if (i < _rHist.length - 1) {
        if (s.d412 < min412) min412 = s.d412;
        if (s.d812 < min812) min812 = s.d812;
      }
    }
    if (maxE12 < 1.00) return false;

    final last = _rHist.last;
    if (min412 <= rD412Start && (last.d412 - min412) >= rJumpMin) {
      return true;
    }
    if (min412 <= 0.48 &&
        min812 <= rD812Start &&
        (last.d812 - min812) >= rJumpMin) {
      return true;
    }
    return false;
  }

  /// Mengecek apakah ujung jari sedang aktif bergerak menggambar J atau Z
  /// dalam jendela waktu singkat terakhir, untuk menahan huruf statis (I / L).
  String? activeDrawingPose({double? nowSec}) {
    final now = nowSec ?? (DateTime.now().millisecondsSinceEpoch / 1000.0);
    if (now - _lastTime <= cooldownSec || _lastHandSize <= 0) {
      return null;
    }

    String? bestPose;
    double bestMove = 0.0;

    for (final entry in _trails.entries) {
      // Hanya lintasan J dan Z yang menahan statis via gerak ujung jari;
      // R memakai jentikan singkat (4 frame) agar pose statis U/V/L/Z tidak terhambat.
      if (entry.key == "R") continue;
      final tr = entry.value;
      if (tr.length < 2) continue;
      if (now - tr.last.timestamp > 0.25) continue;

      final recentCutoff = now - motionWindowSec;
      final recent = tr.where((p) => p.timestamp >= recentCutoff).toList();
      if (recent.length < 2) continue;

      final start = recent.first;
      double maxDist = 0.0;
      for (int i = 1; i < recent.length; i++) {
        final dx = recent[i].x - start.x;
        final dy = recent[i].y - start.y;
        final d = sqrt(dx * dx + dy * dy);
        if (d > maxDist) maxDist = d;
      }

      final ratio = maxDist / _lastHandSize;
      if (ratio >= motionMinRatio && ratio > bestMove) {
        bestMove = ratio;
        bestPose = entry.key;
      }
    }
    return bestPose;
  }

  /// Panggil setiap frame saat ada data landmark.
  /// Mengembalikan 'J', 'Z', atau 'R' tepat saat pola gerak selesai terdeteksi, atau null.
  String? update(List<dynamic>? pts, double w, double h, {double? nowSec}) {
    final now = nowSec ?? (DateTime.now().millisecondsSinceEpoch / 1000.0);
    double handSize = 0.0;
    _pose = null;

    if (pts != null && pts.length >= 21) {
      final p0 = _getPoint(pts[0], w, h);
      final p9 = _getPoint(pts[9], w, h);
      handSize = p0.distanceTo(p9);
      if (handSize > 0) _lastHandSize = handSize;

      final pose = getPose(pts, w, h);
      if (pose != null && _trails.containsKey(pose)) {
        _pose = pose;
        if (now - _lastTime > cooldownSec) {
          final tipIndex = (pose == "J") ? 20 : 8;
          final tipPt = _getPoint(pts[tipIndex], w, h);

          final tr = _trails[pose]!;
          if (tr.isNotEmpty && (now - tr.last.timestamp > maxGapSec)) {
            tr.clear();
          }
          tr.add(TrailPoint(now, tipPt.x, tipPt.y));
        }
      }

      if (_trails.containsKey("R") && handSize > 1e-6 && isRPose(pts, w, h)) {
        _pose ??= "R";
        if (now - _lastTime > cooldownSec) {
          final p12 = _getPoint(pts[12], w, h);
          final p4 = _getPoint(pts[4], w, h);
          final p8 = _getPoint(pts[8], w, h);
          final p10 = _getPoint(pts[10], w, h);
          final trR = _trails["R"]!;
          if (trR.isNotEmpty && (now - trR.last.timestamp > maxGapSec)) {
            trR.clear();
            _rHist.clear();
          }
          trR.add(TrailPoint(now, p12.x, p12.y));
          final d412 = p4.distanceTo(p12) / handSize;
          final d812 = p8.distanceTo(p12) / handSize;
          final e12 = p12.distanceTo(p0) / (p10.distanceTo(p0) + 1e-6);
          _rHist.add(_RSample(now, d412, d812, e12));
        }
      }
    }

    for (final tr in _trails.values) {
      tr.removeWhere((p) => now - p.timestamp > windowSec);
    }
    _rHist.removeWhere((p) => now - p.timestamp > windowSec);

    if (now - _lastTime > cooldownSec) {
      for (final entry in _trails.entries) {
        final matched = (entry.key == "R")
            ? _classifyR()
            : _classify(entry.key, entry.value, handSize);
        if (matched) {
          _lastLetter = entry.key;
          _lastTime = now;
          for (final t in _trails.values) {
            t.clear();
          }
          _rHist.clear();
          return entry.key;
        }
      }
    }
    return null;
  }

  /// Mengecek apakah huruf J/Z/R sedang dalam masa aktif setelah terdeteksi (cooldown)
  String? current({double? nowSec}) {
    final now = nowSec ?? (DateTime.now().millisecondsSinceEpoch / 1000.0);
    if (_lastLetter != null && (now - _lastTime < cooldownSec)) {
      return _lastLetter;
    }
    return null;
  }

  void reset() {
    for (final tr in _trails.values) {
      tr.clear();
    }
    _rHist.clear();
    _lastLetter = null;
    _lastTime = -cooldownSec;
    _pose = null;
    _lastHandSize = 0.0;
  }
}
