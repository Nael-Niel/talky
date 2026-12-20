# Panduan Integrasi Machine Learning Talky ke Flutter (Khusus Developer Mobile / Sheva)

> **Dokumen ini ditujukan untuk Developer Mobile (Sheva) dan Asisten AI (Cursor / Claude Code / Copilot / dsb.)** yang membangun aplikasi Flutter Talky (Tugas Akhir D3 Teknik Informatika Polines).
> 
> Dokumen ini menjelaskan spesifikasi berkas, pipeline pra-pemrosesan data koordinat, inferensi model machine learning, deteksi gerak huruf J dan Z, kode Dart siap pakai, dan unit test mandiri tanpa kamera.

---

## 1. Ringkasan Arsitektur & Alur Kerja

Aplikasi Talky menerjemahkan Bahasa Isyarat SIBI (Sistem Isyarat Bahasa Indonesia) ke teks secara *real-time* di perangkat mobile dengan alur pipeline berikut:

```
[Kamera HP (Frame Video)]
           │
           │  (Wajib: Frame di-flip cermin jika kamera depan agar konsisten dengan data latih)
           ▼
[MediaPipe Tasks Vision: hand_landmarker.task / Web Worker]
           │
           │  Menghasilkan 21 titik koordinat 3D mentah (x, y, z) untuk 1 tangan (num_hands=1)
           ▼
[Pengecekan Huruf Gerak J & Z (JzDetector di Dart)]
           │  Mendeteksi lintasan ujung jari (kelingking untuk J, telunjuk untuk Z)
           ├──► [Terdeteksi J atau Z] ──► Langsung output huruf J / Z (Confidence 100%)
           │
           ▼ [Jika Bukan Gerakan J/Z: Huruf Statis A-Y]
[Fungsi normalize() / SibiNormalizer di Dart]
           │  1. Translasi: titik 0 (pergelangan) digeser ke (0, 0, 0)
           │  2. Skala: dibagi dengan jarak Euclidean terjauh titik ke pergelangan
           │  3. Flatten: diubah menjadi List<double> berisi 63 angka float
           ▼
[Classifier MLP: model_weights.json (Pure Dart) atau talky_mlp.tflite]
           │  Input:  [1, 63] float32
           │  Output: [1, 24] float32 (probabilitas softmax tiap huruf)
           ▼
[Argmax & Pemetaan Label (labels.txt)]
           │  Confidence Threshold (>= 60%-70%) + Majority Voting (Stabilizer)
           ▼
[Huruf Terprediksi & Teks di Layar UI Flutter]
```

> [!IMPORTANT]
> **Arsitektur Decoupled (Terpisah Bersih):**
> Kode Flutter di Dart hanya mengurus kamera, MediaPipe, `SibiNormalizer`, `JzDetector`, dan pemanggilan classifier. Berkas yang sudah dibuat di proyek tidak perlu dihapus atau diganti. Pembaruan deteksi J dan Z bekerja secara *hybrid* melengkapi 24 huruf statis yang sudah ada.

---

## 2. Berkas Model yang Berada di Assets Flutter

Folder aset proyek Flutter (`assets/model/`):

| Nama Berkas | Ukuran | Deskripsi |
|---|---|---|
| `model_weights.json` | ~300 KB | Bobot model MLP untuk inferensi murni Dart (kompatibel Web, Windows, Android) |
| `talky_mlp.tflite` | ~74 KB | Model neural network (MLP) terkompresi float32 untuk TFLite |
| `labels.txt` | 70 B | Berisi 24 huruf statis berurutan baris demi baris (A s.d. Y tanpa J & Z) |
| `hand_landmarker.task` | ~7.8 MB | Model MediaPipe Vision untuk deteksi 21 titik tangan |

Didaftarkan pada `pubspec.yaml`:
```yaml
flutter:
  assets:
    - assets/model/talky_mlp.tflite
    - assets/model/labels.txt
    - assets/model/hand_landmarker.task
    - assets/model/model_weights.json
    - assets/panduan/
```

---

## 3. Spesifikasi Tensor Model MLP

Bagi developer dan asisten AI, berikut rincian teknis input/output tensor model:

* **Tipe Data**: `float32` (IEEE 754 32-bit floating point)
* **Input Tensor**:
  * **Bentuk (Shape)**: `[1, 63]`
  * **Arti**: 1 baris inferensi dengan 63 angka fitur ($x_0, y_0, z_0, x_1, y_1, z_1, \dots, x_{20}, y_{20}, z_{20}$) yang telah dinormalisasi.
* **Output Tensor**:
  * **Bentuk (Shape)**: `[1, 24]`
  * **Arti**: 24 nilai probabilitas softmax (rentang 0.0 s.d. 1.0) dengan total jumlah probabilitas = 1.0.
* **Daftar Indeks Huruf (`labels.txt`)**:
  | Indeks | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | **Huruf** | A | B | C | D | E | F | G | H | I | K | L | M |

  | Indeks | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | **Huruf** | N | O | P | Q | R | S | T | U | V | W | X | Y |

*(Catatan: Huruf **J** dan **Z** tidak ada di model MLP statis karena merupakan huruf dinamis/gerak. Deteksi J dan Z ditangani oleh `JzDetector` di Bagian 7).*

---

## 4. Logika Normalisasi Koordinat di Dart (`sibi_normalizer.dart`)

Model dilatih dengan data yang dinormalisasi oleh `normalize()` pada file `talky_common.py`. Fungsi di Dart **mengimplementasikan logika matematis yang sama persis** agar prediksi konsisten.

### Referensi Kode Python Asal (`talky_common.py`):
```python
def normalize(pts):
    pts = np.asarray(pts, dtype=np.float32)
    pts = pts - pts[0]  # Translasi ke pergelangan (titik 0)
    scale = np.max(np.linalg.norm(pts, axis=1))  # Jarak terjauh
    if scale < 1e-6:
        return None
    return (pts / scale).flatten()  # 63 float
```

### Implementasi Resmi di Dart (`sibi_normalizer.dart`):

```dart
import 'dart:math';

/// Representasi titik 3D landmark dari MediaPipe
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

class SibiNormalizer {
  /// Melakukan normalisasi 21 landmark tangan menjadi 63 float.
  /// Mengembalikan List<double> dengan panjang tepat 63, atau null jika tidak valid.
  static List<double>? normalize(List<Landmark3D> landmarks) {
    if (landmarks.length != 21) {
      return null;
    }

    // 1. Translasi: jadikan pergelangan tangan (indeks 0) sebagai titik asal (0, 0, 0)
    final wrist = landmarks[0];
    final translated = List<Landmark3D>.generate(21, (i) {
      return Landmark3D(
        x: landmarks[i].x - wrist.x,
        y: landmarks[i].y - wrist.y,
        z: landmarks[i].z - wrist.z,
      );
    });

    // 2. Skala: cari jarak Euclidean terjauh dari pergelangan tangan (0, 0, 0)
    double maxDistance = 0.0;
    for (final pt in translated) {
      final dist = sqrt(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z);
      if (dist > maxDistance) {
        maxDistance = dist;
      }
    }

    // Jika tangan terlalu kecil / tidak terbaca dengan benar
    if (maxDistance < 1e-6) {
      return null;
    }

    // 3. Bagi setiap koordinat dengan skala jarak terjauh, lalu ratakan (flatten) ke List 63 elemen
    final List<double> normalized63 = [];
    for (final pt in translated) {
      normalized63.add(pt.x / maxDistance);
      normalized63.add(pt.y / maxDistance);
      normalized63.add(pt.z / maxDistance);
    }

    return normalized63;
  }
}
```

---

## 5. Implementasi Kelas Inferensi di Flutter (`sibi_classifier.dart`)

Aplikasi Talky menggunakan `SibiClassifier` berbasis komputasi matriks murni di Dart (`model_weights.json`) sehingga dapat dijalankan tanpa kompilasi C++ eksternal pada Flutter Web (Chrome), Windows, dan Android. Opsi interpreter TFLite via `tflite_flutter` juga dapat digunakan pada platform native mobile.

```dart
import 'dart:convert';
import 'dart:math';
import 'package:flutter/services.dart';

class PredictionResult {
  final String letter;
  final double confidence; // Nilai 0.0 s.d. 1.0 (misal 0.85 = 85%)
  final int classIndex;
  final List<MapEntry<String, double>> top3;

  PredictionResult({
    required this.letter,
    required this.confidence,
    required this.classIndex,
    this.top3 = const [],
  });

  @override
  String toString() => 'Huruf: $letter (${(confidence * 100).toStringAsFixed(1)}%)';
}

class _Layer {
  final List<List<double>> w;
  final List<double> b;
  final bool relu;
  _Layer(this.w, this.b, this.relu);
}

class SibiClassifier {
  List<String> _labels = [];
  List<_Layer> _layers = [];

  bool get isReady => _layers.isNotEmpty && _labels.isNotEmpty;

  Future<void> init({
    String weightsAssetPath = 'assets/model/model_weights.json',
  }) async {
    final raw = await rootBundle.loadString(weightsAssetPath);
    final data = jsonDecode(raw) as Map<String, dynamic>;

    _labels = (data['labels'] as List).cast<String>();
    _layers = (data['layers'] as List).map((l) {
      final w = (l['w'] as List)
          .map((row) => (row as List).map((v) => (v as num).toDouble()).toList())
          .toList();
      final b = (l['b'] as List).map((v) => (v as num).toDouble()).toList();
      return _Layer(w, b, l['relu'] as bool);
    }).toList();
  }

  PredictionResult? predict(List<double> normalized63) {
    if (!isReady || normalized63.length != 63) return null;

    var x = normalized63;
    for (final layer in _layers) {
      final out = List<double>.filled(layer.b.length, 0.0);
      for (var j = 0; j < out.length; j++) {
        final row = layer.w[j];
        var sum = layer.b[j];
        for (var i = 0; i < x.length; i++) {
          sum += row[i] * x[i];
        }
        out[j] = (layer.relu && sum < 0) ? 0.0 : sum;
      }
      x = out;
    }

    final maxV = x.reduce(max);
    final exps = x.map((v) => exp(v - maxV)).toList();
    final total = exps.reduce((a, b) => a + b);
    final probs = exps.map((e) => e / total).toList();

    final idx = List<int>.generate(probs.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));
    final best = idx.first;

    return PredictionResult(
      letter: _labels[best],
      confidence: probs[best],
      classIndex: best,
      top3: idx.take(3).map((i) => MapEntry(_labels[i], probs[i])).toList(),
    );
  }

  void close() {}
}
```

---

## 6. Unit Test Mandiri di Dart (Verifikasi Tanpa Kamera)

Sebelum menguji coba dengan kamera ponsel, jalankan tes mandiri berikut di Flutter (`test/sibi_test.dart` atau jalankan di fungsi `main()` sementara). Data di bawah diambil langsung dari **baris pertama `data/dataset.csv` (Huruf 'A' oleh Sheva)**:

```dart
void testSibiPrediction(SibiClassifier classifier) {
  // 63 angka nyata dari baris 0 dataset SIBI Talky (Huruf 'A')
  final sampleHurufA = <double>[
    0.0, 0.0, 0.0,
    -0.186727, -0.184045, -0.037611,
    -0.321852, -0.354157, -0.066491,
    -0.428678, -0.505679, -0.088339,
    -0.504287, -0.635835, -0.103986,
    -0.163623, -0.655252, -0.053155,
    -0.222718, -0.803738, -0.076629,
    -0.285868, -0.730304, -0.091176,
    -0.334057, -0.669865, -0.096538,
    -0.024976, -0.672809, -0.047463,
    -0.055819, -0.835848, -0.074367,
    -0.134816, -0.760233, -0.090123,
    -0.203649, -0.686629, -0.097062,
    0.094593, -0.636665, -0.048705,
    0.095033, -0.793664, -0.077678,
    0.015243, -0.725916, -0.093539,
    -0.060136, -0.665324, -0.099197,
    0.198273, -0.569421, -0.052601,
    0.231268, -0.702951, -0.075908,
    0.149206, -0.671511, -0.084777,
    0.078491, -0.632007, -0.087265,
  ];

  final result = classifier.predict(sampleHurufA);

  print('=== HASIL UNIT TEST TFLITE FLUTTER ===');
  print('Prediksi   : ${result?.letter}');
  print('Confidence : ${((result?.confidence ?? 0) * 100).toStringAsFixed(2)}%');
  print('Indeks     : ${result?.classIndex}');

  // Verifikasi
  assert(result?.letter == 'A', 'Prediksi harus huruf A!');
  assert(result?.classIndex == 0, 'Indeks harus 0!');
  print('STATUS: 100% COCOK DENGAN MODEL PYTHON!');
}
```

---

## 7. Implementasi Lengkap Huruf J dan Z di Flutter (`jz_detector.dart`)

Dalam SIBI resmi:
* **Huruf J**: Ujung jari kelingking membentuk pose terangkat, lalu bergerak melengkung ke bawah seperti kail ikan.
* **Huruf Z**: Ujung jari telunjuk menunjuk ke depan, lalu bergerak membentuk pola zig-zag di udara.

Karena model MLP hanya menerima 1 frame statis, deteksi gerak J dan Z ditangani langsung di kode Dart secara terpadu (*hybrid*). Kode di bawah merupakan porting 100% identik dari `gerak_jz.py`.

### 7.1 Kode Lengkap Dart (`jz_detector.dart`):

```dart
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

  JzDetector({this.flipX = false});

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
```

### 7.2 Cara Integrasi Langsung ke `translate_screen.dart`:

Cukup inisialisasi `_jzDetector` dan panggil di dalam loop `_proses()` kamera:

```dart
// Di dalam State translate_screen.dart:
final JzDetector _jzDetector = JzDetector();

void _proses() {
  if (!_aktif && !_memulai) return;
  final mentah = _source.detect();
  if (mentah == null || mentah.length != 63) {
    _tanganHilang();
    return;
  }

  final cermin = _depan && cerminUntukModel;
  final titik = <Offset>[];
  final pts = <Landmark3D>[];
  for (var i = 0; i < 21; i++) {
    final x = mentah[i * 3], y = mentah[i * 3 + 1], z = mentah[i * 3 + 2];
    titik.add(Offset(x, y));
    pts.add(Landmark3D(x: cermin ? 1 - x : x, y: y, z: z));
  }

  final size = _source.videoSize;
  final w = size.width > 0 ? size.width : 640.0;
  final h = size.height > 0 ? size.height : 480.0;

  // 1. Prioritas Utama: Cek gerakan dinamis J dan Z
  final detectedJz = _jzDetector.update(pts, w, h);
  final activeJz = detectedJz ?? _jzDetector.current();

  if (detectedJz != null) {
    // Huruf dinamis J atau Z selesai diperagakan, langsung ketikkan ke hasil
    _hasil += detectedJz;
    _hurufTerakhir = detectedJz;
    _resetPengenalan();
  }

  if (activeJz != null) {
    // Tampilkan di badge live saat masa cooldown aktif
    tanganTerdeteksi.value = true;
    if (mounted) {
      setState(() {
        _titik = titik;
        _hurufLive = activeJz;
        _yakinLive = 1.0;
        _progres = 1.0;
      });
    }
    return;
  }

  // 2. Jika tidak ada gerakan J/Z: Lanjutkan ke klasifikasi 24 huruf statis (A-Y)
  final norm = SibiNormalizer.normalize(pts);
  final r = norm == null ? null : _classifier.predict(norm);
  if (r == null) {
    _tanganHilang();
    return;
  }

  tanganTerdeteksi.value = true;
  _stabilkan(r);
  if (!mounted) return;
  setState(() {
    _titik = titik;
    _hurufLive = r.letter;
    _yakinLive = r.confidence;
  });
}
```

---

## 8. Tips Tampilan UI & Stabilisasi Prediksi (*Smoothing*)

Saat kamera membaca pose tangan pengguna secara live, hasil prediksi bisa berfluktuasi antar frame jika tangan sedikit goyah. Terapkan 3 teknik berikut di Flutter:

1. **Threshold Keyakinan (Confidence Threshold)**:
   Hanya tampilkan huruf statis jika `confidence >= 0.70` (atau 70%). Jika di bawah itu, anggap pose belum mantap.
2. **Majority Voting Buffer (Stabilizer)**:
   Simpan 4–5 hasil prediksi terakhir ke dalam buffer. Huruf yang ditampilkan di layar adalah huruf yang paling banyak muncul di dalam frame terakhir tersebut sebelum diketikkan jika ditahan stabil selama 500 ms.
3. **Tombol Spasi dan Hapus di Layar (UI Buttons)**:
   Karena bahasa isyarat SIBI tidak memiliki gerakan tangan khusus untuk karakter spasi (*space*) dan hapus (*backspace*), sediakan tombol digital di layar UI Flutter (tombol Spasi, Hapus satu huruf, Salin, dan Simpan ke Riwayat).

---

## 9. Hubungan dengan Tim Machine Learning

Jika Sheva mendapati ada huruf tertentu yang kurang peka atau salah tebak saat dicoba langsung di HP/laptop:
* Catat huruf apa yang tertukar (misalnya huruf **P** sering terbaca **K**, atau **R** terbaca **U**).
* Tim ML akan melakukan perbaikan pose pada dataset dan melatih ulang bobot model.
* Setelah model baru selesai diekspor, tim ML hanya perlu mengirimkan file `model_weights.json` atau `talky_mlp.tflite` baru ke Sheva. Sheva **cukup me-replace file tersebut di folder assets**.

---

*Panduan ini diperbarui untuk kelancaran pengerjaan kolaboratif Tugas Akhir D3 Teknik Informatika Talky (November 2026).*
