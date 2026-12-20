import 'dart:math';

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

class TrailPoint {
  final double timestamp; // Waktu dalam detik
  final double x;
  final double y;
  const TrailPoint(this.timestamp, this.x, this.y);
}

class JzDetector {
  final bool flipX;
  Set<String> enabledLetters;
  final Map<String, List<TrailPoint>> _trails = {
    "J": [],
    "Z": [],
  };
  String? _lastLetter;
  double _lastTime = 0.0;

  static const double windowSec = 1.5;
  static const double maxGapSec = 0.35;
  static const double minPathJ = 1.2;
  static const double minPathZ = 2.0;
  static const double segMin = 0.3;
  static const double cooldownSec = 1.5;

  JzDetector({
    this.flipX = false,
    this.enabledLetters = const {'J', 'Z'},
  });

  bool _isUp(List<dynamic> pts, int tip, int pip, double w, double h) {
    final wrist = Point2D(pts[0].x * w, pts[0].y * h);
    final ptTip = Point2D(pts[tip].x * w, pts[tip].y * h);
    final ptPip = Point2D(pts[pip].x * w, pts[pip].y * h);
    return ptTip.distanceTo(wrist) > ptPip.distanceTo(wrist) * 1.1;
  }

  String? getPose(List<dynamic> pts, double w, double h) {
    final idx = _isUp(pts, 8, 6, w, h);
    final mid = _isUp(pts, 12, 10, w, h);
    final ring = _isUp(pts, 16, 14, w, h);
    final pinky = _isUp(pts, 20, 18, w, h);

    if (enabledLetters.contains('J') && pinky && !(idx || mid || ring)) {
      return "J";
    }
    if (enabledLetters.contains('Z') && idx && !(mid || ring || pinky)) {
      return "Z";
    }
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
    if (trail.length < 8 || handSize <= 0) return false;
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

  /// Panggil setiap frame saat ada data landmark.
  /// w dan h adalah lebar dan tinggi frame kamera (misal 640 x 480).
  String? update(List<dynamic>? pts, double w, double h, {double? nowSec}) {
    final now = nowSec ?? (DateTime.now().millisecondsSinceEpoch / 1000.0);
    double handSize = 0.0;

    if (pts != null && pts.length >= 21) {
      final p0 = Point2D(pts[0].x * w, pts[0].y * h);
      final p9 = Point2D(pts[9].x * w, pts[9].y * h);
      handSize = p0.distanceTo(p9);

      final pose = getPose(pts, w, h);
      if (pose != null && (now - _lastTime > cooldownSec)) {
        final tipIndex = (pose == "J") ? 20 : 8;
        final x = pts[tipIndex].x * w;
        final y = pts[tipIndex].y * h;

        final tr = _trails[pose]!;
        if (tr.isNotEmpty && (now - tr.last.timestamp > maxGapSec)) {
          tr.clear();
        }
        tr.add(TrailPoint(now, x, y));
      }
    }

    for (final tr in _trails.values) {
      tr.removeWhere((p) => now - p.timestamp > windowSec);
    }

    if (now - _lastTime > cooldownSec) {
      for (final entry in _trails.entries) {
        if (_classify(entry.key, entry.value, handSize)) {
          _lastLetter = entry.key;
          _lastTime = now;
          for (final t in _trails.values) {
            t.clear();
          }
          return entry.key;
        }
      }
    }
    return null;
  }

  /// Mengecek apakah huruf J atau Z sedang dalam masa aktif setelah terdeteksi
  String? current({double? nowSec}) {
    final now = nowSec ?? (DateTime.now().millisecondsSinceEpoch / 1000.0);
    if (_lastLetter != null && (now - _lastTime < cooldownSec)) {
      return _lastLetter;
    }
    return null;
  }

  void reset() {
    _trails["J"]?.clear();
    _trails["Z"]?.clear();
    _lastLetter = null;
    _lastTime = 0.0;
  }
}
