# Handoff & Konteks Terbaru untuk Antigravity (`talky_app` Flutter)

> **Dokumen sinkronisasi** antara tim ML (`talky-ml` / VS Code) dan pengembang Flutter (`talky_app` / Antigravity).
> **Diperbarui:** 29 November 2026

---

## 1. Status Terbaru Sisi ML (`talky-ml`)

### Ringkasan Pasangan Model & Label untuk `talky_app/assets/model/`

Setiap model TFLite selalu berpasangan dengan file `.txt` label hasil training untuk menerjemahkan indeks probabilitas output (`0..N-1`) menjadi huruf atau kata:

| Mode | File Model | File Label (Hasil Training) | Khusus Chrome Web | Status di `talky_app` |
|---|---|---|---|---|
| **Abjad (`24` kelas statis)** | `model/talky_mlp.tflite` (`74.220` B / `72,48 KB`) | `model/labels.txt` (`72` B, `A`–`Y` tanpa `J`, `Z`) | `model_weights.json` (`362.765` B, pure Dart) | **Sudah lengkap & cocok** |
| **Kata (`29` kelas aktif)** | `model/talky_kata_1dcnn.tflite` (`247.156` B / `241,36 KB`) | `model/labels_kata.txt` (`216` B, `AIR`–`TULI`) | Belum ada JSON / WASM runner | **Tahap berikutnya (setelah Abjad Web beres)** |

> [!NOTE]
> - **`labels.txt` & `labels_kata.txt` adalah hasil otomatis dari script training** (`abjad/02_train_mlp.ipynb` dan `kata/02_train_1dcnn_kata.py`), **bukan** data sampel koordinat tangan. Keduanya hanya berisi daftar nama kelas berurutan baris per baris agar indeks argmax model terbaca benar.
> - **Huruf `J` dan `Z`** sengaja tidak masuk `labels.txt` maupun `talky_mlp.tflite` karena bersifat dinamis/gerak dan ditangani langsung oleh `lib/jz_detector.dart`.
> - **Android (`tflite_flutter`) vs Web (`Chrome`):** File `.tflite` bisa langsung dijalankan `tflite_flutter` di Android/mobile native. Namun di **Flutter Web (`Chrome`)**, `tflite_flutter` tidak berjalan sehingga `SibiClassifier` saat ini memakai pure Dart membaca `model_weights.json`. Jika `talky_kata_1dcnn.tflite` + `labels_kata.txt` sudah ikut ditaruh di `assets/model/` dan `pubspec.yaml`, biarkan sebagai aset persiapan — **jangan** memaksa `SibiClassifier` Web membaca file `.tflite` kata pada Tahap 1.

### A. Modul Abjad (Fase 1 — Aktif Sekarang di Flutter)
- **Model statis (`24` kelas: `A`–`Y` tanpa `J`, `Z`):**
  - Arsitektur MLP aktual: `Input (63)` -> `Dense(128, ReLU)` -> `Dense(64, ReLU)` -> `Dense(24, Softmax)`.
  - File di repo ML: `model/talky_mlp.keras` dan `model/talky_mlp.tflite` (`74.220` byte / `72,48 KB`, float32) + `model/labels.txt` (`24` baris).
- **Status sinkronisasi dengan `talky_app`:**
  - Bobot dan urutan label pada `talky_app/assets/model/model_weights.json` (`362.765` byte) dan `talky_app/assets/model/labels.txt` sudah diverifikasi **identik** dengan `model/talky_mlp.keras` terbaru (selisih numerik maks `2.38e-7` akibat presisi float). **Tidak perlu ganti bobot MLP abjad atau `labels.txt` saat ini.**
  - Catatan kecil: komentar docstring di `talky_app/lib/sibi_classifier.dart` masih tertulis `(63 -> 256 -> 128 -> 24 + softmax)` — perbaiki komentar tersebut agar sesuai dengan isi aktual JSON (`63 -> 128 -> 64 -> 24 + softmax`).
- **Huruf dinamis (`J` & `Z`):**
  - Tidak masuk MLP; dideteksi rule-based via `lib/jz_detector.dart` (porting dari `abjad/gerak_jz.py`).

### B. Modul Ucapan Sehari-hari / Kata (Fase 2 — Dikerjakan Setelah Tahap 1 Beres)
- **Model sudah siap di repo ML:**
  - `model/talky_kata_1dcnn.tflite` (`247.156` byte / `241,36 KB`, float32), `model/talky_kata_1dcnn.keras`, dan `model/labels_kata.txt`.
  - Dataset kata saat ini berjumlah `1.532` sampel `.npy` untuk **29 kelas aktif**:
    `AIR`, `APA`, `BAGAIMANA`, `BELAJAR`, `BERANGKAT`, `CARI`, `DATANG`, `DENGAR`, `DI_MANA`, `HALO`, `HARI`, `INGAT`, `KAPAN`, `KELUARGA`, `LAGI`, `MAAF`, `MAKAN`, `MALAM`, `MENGAPA`, `MOTOR`, `PAGI`, `RUMAH`, `SAYA`, `SIANG`, `SIAPA`, `SORE`, `TEMAN`, `TERIMA_KASIH`, `TULI`.
    *(Folder `SAMA_SAMA` saat ini masih `0` sampel sehingga belum termasuk di 29 kelas model terlatih).*
  - Spesifikasi tensor model kata:
    - Input: `[1, 30, 126]` float32 (`30` frame FIFO berurutan x `126` fitur ternormalisasi, `num_hands = 2`).
    - Indeks `0..62`: tangan kanan pengguna (label `"Left"` pada kamera depan bercermin MediaPipe); `63..125`: tangan kiri pengguna (label `"Right"`), zero-padding `0.0` jika hanya 1 tangan.
    - Output: `[1, 29]` float32 softmax, threshold acuan `>= 0.70`.
  - Arsitektur model kata memakai `Conv1D + BatchNormalization + Dense` (bukan MLP sederhana). **Jangan dikerjakan dulu pada tahap ini** sebelum mode Abjad Flutter Web beres.

---

## 2. Kondisi `talky_app` Saat Ini (Hasil Audit Kode)

Hal yang sudah berjalan baik:
- UI dasar (`SplashScreen`, `AppShell` 3 tab: `Terjemah`, `Panduan`, `Riwayat`) sudah rapi.
- Normalisasi di `lib/sibi_normalizer.dart` sudah cocok 100% dengan `normalize()` Python.
- `assets/model/model_weights.json` dan `assets/model/labels.txt` sudah sama dengan model MLP terbaru.

Masalah utama yang ditemukan pada **Mode Abjad di Flutter Web (Chrome)** saat ini:
1. **Freeze saat klik "Mulai kamera" (`_mulai()`):**
   - `talkyHand.init(...)` di `web/talky_hand.js` baru dipanggil saat tombol ditekan (mengunduh `@mediapipe/tasks-vision@0.10.14` dari CDN + memuat `hand_landmarker.task` + kompilasi GPU WebGL delegate di main thread JS) dan belum punya lock `initPromise`.
   - `SibiClassifier.init()` di `lib/sibi_classifier.dart` mem-parse JSON `362 KB` di main thread tepat saat mulai kamera.
2. **Freeze saat bolak-balik kamera (`_gantiKamera()`):**
   - `_gantiKamera()` memanggil `await _berhenti(); await _mulai();`, yang menurunkan `_aktif = false` -> **melepas (`unmount`) `HtmlElementView('talky-video')` lalu memasang ulang (`remount`)** dengan elemen `<video>` global yang sama, sekaligus memutus `video.srcObject = null` dan langsung memanggil `getUserMedia` tanpa jeda pelepasan track / pengecekan jumlah kamera.
   - `_depan` dan `_jzDetector.flipX` dibalik **sebelum** `_mulai()` berhasil, sehingga bila `facingMode: "environment"` gagal (misal laptop hanya punya 1 kamera), state terlanjur salah.
3. **Ngelag saat kamera berjalan:**
   - `Timer.periodic(Duration(milliseconds: 70), ...)` + `detectForVideo()` di main thread JS menumpuk jika 1 frame lambat (>70 ms).
   - `setState(...)` penuh di root `TranslateScreen` me-rebuild panel teks (`fontSize: 56`), tombol, dan `HtmlElementView` ~14x/detik.
   - `web/talky_hand.js` -> `lib/hand_source_web.dart` melakukan `JSON.stringify(a)` -> `jsonDecode(s)` pada 63 float setiap frame.
   - `landmarker.detectForVideo(video, performance.now())` belum menjamin `timestampMs` selalu naik ketat (*strictly monotonic*) dan belum dibungkus pengecekan dimensi video + `try/catch`.
4. **Bug visual *double mirror* jejak J & Z:**
   - Di `lib/screens/translate_screen.dart`, `_titik` menyimpan `x` mentah sementara `pts` sudah dimirror (`cerminUntukModel ? 1 - x : x`) lalu dimasukkan ke `_jzDetector.update(pts, vw, vh)`.
   - Akibatnya `_jzDetector.activeTrailNormalized(...)` sudah mengembalikan koordinat terbalik (`1 - x`), lalu `LiveHandPainter` (`lib/hand_painter.dart`) membalik ulang `trail` dengan `cermin ? 1 - t.dx : t.dx`: di kamera depan jejak kuning J/Z terbalik **2x** (di sisi berlawanan), dan di kamera belakang jejak J/Z tertinggal di `1 - x`.
5. **`SibiPipeline` belum dipakai & edge case stabilisasi:**
   - `lib/sibi_pipeline.dart` tidak dipanggil oleh `TranslateScreen` (logika diduplikasi di `_proses()`).
   - Di `_stabilkan()`, huruf kembar beruntun (misal `"AA"` pada `"MAAF"`) tidak bisa diketik sebelum tangan keluar frame karena `_kandidat` & `_sudahDitulis` tidak di-reset saat buffer netral.
   - Di `_lencanaLive()`, saat confidence `< ambangYakin`, huruf acak ber-confidence rendah tetap tampil.

---

## 3. Tugas Prioritas Saat Ini (Tahap 1 — Fokus Mode Abjad Flutter Web)

Kerjakan tugas berikut di `talky_app/` **secara berurutan tanpa merusak kompatibilitas model**:

1. **Perbaiki Freeze Startup (`web/talky_hand.js`, `lib/sibi_classifier.dart`, `lib/screens/translate_screen.dart`):**
   - Tambah `initPromise` guard di `talkyHand.init()` agar aman terhadap pemanggilan ganda/bersamaan, pertahankan fallback `"GPU"` -> `"CPU"`.
   - Preload `SibiClassifier.init()` dan `talkyHand.init(...)` secara asinkron setelah `TranslateScreen` terpasang (atau saat idle dengan status loading yang jelas), sehingga saat pengguna klik **Mulai kamera**, model sudah siap.
   - Perbaiki komentar docstring `SibiClassifier` menjadi `63 -> 128 -> 64 -> 24 + softmax`.

2. **Perbaiki Freeze Switch Kamera (`web/talky_hand.js`, `lib/hand_source.dart`, `lib/hand_source_web.dart`, `lib/hand_source_stub.dart`, `lib/screens/translate_screen.dart`):**
   - Hindari membongkar `HtmlElementView` saat ganti kamera; ganti `srcObject` stream kamera **in-place** (misal lewat method `switchCamera({required bool depan})` di `HandSource`), hentikan track lama cleanly sebelum memanggil `getUserMedia` baru, dan tambahkan pengecekan `navigator.mediaDevices.enumerateDevices()` (`videoinput`) agar tidak memaksa buka kamera belakang jika perangkat hanya punya 1 kamera.
   - Set `video.style.pointerEvents = "none"` di `talky_hand.js`.
   - Di `_gantiKamera()`: cegah tap ganda (`_sedangGantiKamera`), dan **rollback** `_depan` + `_jzDetector.flipX` jika ganti kamera gagal, disertai pesan SnackBar yang jelas.

3. **Perbaiki Lag Runtime (`web/talky_hand.js`, `lib/hand_source_web.dart`, `lib/screens/translate_screen.dart`):**
   - Hilangkan `JSON.stringify` / `jsonDecode` tiap frame: kirim 63 float lewat typed array (`JSFloat32Array` -> `Float32List` / `List<double>`) via `dart:js_interop`.
   - Di `detect()`: pastikan `timestampMs` pada `landmarker.detectForVideo(video, ts)` **selalu naik ketat** (`Math.max(Math.round(performance.now()), lastTs + 1)`), pastikan `video.videoWidth > 0 && video.videoHeight > 0`, dan bungkus `try/catch`.
   - Pertimbangkan resolusi `getUserMedia` yang lebih ringan untuk web (`ideal: 480x360` atau `320x240`, `frameRate: { ideal: 15, max: 20 }`) karena `SibiNormalizer` invarian terhadap skala.
   - Ganti `Timer.periodic(70 ms)` di `TranslateScreen` menjadi **loop adaptif non-overlapping** (`Future.delayed` singkat setelah `_proses()` selesai + guard `_sedangProses`, serta cek `mounted` & `_aktif`).
   - **Isolasi rebuild UI:** pisahkan state overlay (`_titik`, `trail`, `_hurufLive`, `_yakinLive`, `_progres`) memakai `ValueNotifier` + `ValueListenableBuilder`, sehingga `setState` root tidak terpanggil 14x/detik.

4. **Perbaiki Bug Double-Mirror J/Z, `SibiPipeline`, & Stabilisasi Abjad:**
   - Samakan sistem koordinat antara `titik` dan `trail` yang dikirim ke `LiveHandPainter` (`lib/hand_painter.dart`) sehingga di kamera depan (`scaleX(-1)`) maupun belakang (`none`), skeleton dan garis jejak kuning J/Z selalu menempel tepat di ujung jari. Tambahkan `canvas.clipRect(Offset.zero & size)` di `LiveHandPainter.paint`.
   - Pakai `SibiPipeline` (`lib/sibi_pipeline.dart`) di `TranslateScreen` (boleh menambahkan field opsional `isDynamic` dan `isFreshTrigger` dengan default `false` pada `PredictionResult` agar cooldown 1,5 detik J/Z tetap bekerja persis tanpa merusak `test/sibi_unit_test.dart`).
   - Di `_stabilkan()`: reset `_kandidat = null` dan `_sudahDitulis = false` bila seluruh jendela `_suara` berisi `'-'`, supaya huruf kembar beruntun (seperti `"AA"` pada `"MAAF"`) bisa ditulis setelah jeda pose netral singkat.
   - Di `_lencanaLive()`: tampilkan status tenang (`Membaca...` / `-`) ketika `_yakinLive < ambangYakin`.

---

## 4. Batasan Wajib (Guardrails)

- **JANGAN** mengubah rumus matematika normalisasi di `lib/sibi_normalizer.dart` (`wrist` translation + max Euclidean norm `63` fitur).
- **JANGAN** mengubah isi `assets/model/model_weights.json` atau urutan label `assets/model/labels.txt`.
- **JANGAN** mulai mengintegrasikan logika inferensi Mode Kata (`talky_kata_1dcnn`) atau kamera native Android pada tahap ini — selesaikan dan uji Mode Abjad Web dulu. Jika berkas aset `assets/model/talky_kata_1dcnn.tflite` dan `assets/model/labels_kata.txt` sudah disalin & didaftarkan di `pubspec.yaml`, **jangan dihapus** (biarkan sebagai aset persiapan).
- Setelah selesai mengedit, wajib jalankan `flutter analyze` dan `flutter test`, lalu laporkan hasilnya beserta panduan uji manual di Chrome (`flutter run -d chrome`).

---

## 5. Rencana Tahap Berikutnya (Setelah Mode Abjad Web Beres)

1. **Integrasi Mode Kata / Ucapan Sehari-hari (`29` kelas):** update `talky_hand.js` mendukung `numHands: 2` (`126` fitur), FIFO buffer `30` frame (`[1, 30, 126]`), dan runner inference 1D-CNN (`talky_kata_1dcnn`) + UI toggle Mode Ejaan / Ucapan Sehari-hari.
2. **Dukungan Android Native:** tambah permission `CAMERA` di `AndroidManifest.xml`, aktifkan `tflite_flutter` untuk `talky_mlp.tflite` & `talky_kata_1dcnn.tflite`, dan implementasikan `HandSource` native Android menggantikan stub.
