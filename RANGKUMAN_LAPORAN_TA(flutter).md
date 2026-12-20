# Rangkuman Lengkap Proyek TALKY (Dokumentasi Bahan Laporan Tugas Akhir)

Dokumen ini merangkum seluruh struktur folder, daftar file, spesifikasi model *Machine Learning*, algoritma normalisasi dan deteksi, arsitektur kode Flutter (Android & Chrome Web), konfigurasi platform, aset, serta pengujian yang ada di dalam repositori proyek **TALKY** berdasarkan inspeksi langsung kode sumber aktual.

---

## 1. Gambaran Umum Proyek

- **Nama Aplikasi**: `Talky` (`talky_app`, versi `1.0.0+1`)
- **Deskripsi**: Aplikasi penerjemah bahasa isyarat *real-time* (abjad dan kata sapaan dasar) berbasis komputer visi (*Hand Landmark Detection*) menjadi teks pada perangkat mobile dan web tanpa ketergantungan server inferensi eksternal (*on-device inference*).
- **Konteks Akademik**: Proyek Tugas Akhir D3 Teknik Informatika (tercantum pada dialog *Tentang* di `lib/main.dart` dan catatan dokumen arsitektur di `file.md/PROJECT_ARCHITECTURE.md`).
- **Platform Target**:
  - **Android / iOS**: Kamera native (`camera: 0.11.3`), deteksi landmark native (`hand_landmarker: 2.2.0`), inferensi model TFLite (`tflite_flutter: ^0.12.1`).
  - **Chrome Web**: Kamera browser (`getUserMedia` di `web/talky_hand.js?v=2.8`), deteksi landmark MediaPipe Tasks Vision (`@mediapipe/tasks-vision@0.10.14` CDN + WASM), dan inferensi **Pure Dart** membaca bobot JSON (`model_weights.json` dan `kata_weights.json`).
- **SDK & Versi**:
  - Dart SDK: `^3.9.2` (`talky_app/pubspec.yaml`)
  - Android `minSdk`: `maxOf(flutter.minSdkVersion, 24)` (`talky_app/android/app/build.gradle.kts`)
  - `applicationId` / `namespace`: `com.example.talky_app`

---

## 2. Struktur Direktori & Inventaris File Lengkap

### 2.1 Struktur Root Workspace (`d:\SEMESTER 5\TA\TALKY2\talky\`)

| Path | Jenis | Ukuran / Isi | Fungsi |
| :--- | :--- | :--- | :--- |
| `.gitignore` | File | 76 B | Mengecualikan `venv/`, `__pycache__/`, `*.py[cod]`, `data/*.csv`, `data_luar/`, `repomix-output.xml` |
| `RANGKUMAN_LAPORAN_TA.md` | File | - | Dokumen rangkuman lengkap proyek untuk penyusunan laporan TA |
| `data/` | Folder | 2 file CSV | Dataset landmark abjad (`dataset.csv`, `dataset_backup_sebelum_pull.csv`) |
| `data_kata/` | Folder | 1 subfolder (`HALO/`, 31 `.npy`) | Sampel sekuens landmark kata sapaan (`nathan_HALO_001.npy` s.d. `031.npy`) |
| `file.md/` | Folder | 4 file `.md` | Dokumen panduan & log histori pengembangan (`PANDUAN_FLUTTER_SHEVA.md`, `PROJECT_ARCHITECTURE.md`, `progres.md`, `projek.md`) |
| `model/` | Folder | 10 file | Artefak model hasil training, konfigurasi Keras, label, dan log eksperimen |
| `tests/` | Folder | 2 file | Utilitas pengujian Python kamera dua tangan (`test_dua_tangan.py`, `hand_landmarker.task`) |
| `talky_app/` | Folder | Proyek Flutter | Kode sumber aplikasi utama (Android, iOS, Web, Windows, aset, dan unit/widget test) |
| `venv/` | Folder | Python Virtual Env | Lingkungan Python lokal (OpenCV, NumPy, TensorFlow, MediaPipe, Pillow) |

### 2.2 Rincian Isi `data/`, `data_kata/`, `model/`, `file.md/`, dan `tests/`

- **`data/`**:
  - `data/dataset.csv` (`2.936.949` B): `4.803` baris data, `66` kolom (`person_id`, `label`, `handedness`, `x0..z20`), 2 kontributor (`sheva`: `2.401` baris, `nathan`: `2.402` baris), 24 kelas huruf `A–Y` tanpa `J` (masing-masing ~200 baris; `Left`: 4.793, `Right`: 10).
  - `data/dataset_backup_sebelum_pull.csv` (`2.936.949` B): Cadangan identik sebelum sinkronisasi data.
- **`data_kata/`**:
  - `data_kata/HALO/nathan_HALO_001.npy` s.d. `nathan_HALO_031.npy` (`31` file @ `7.688` B): Array NumPy `float32` berdimensi `(30, 63)`.
- **`model/`**:
  - `talky_mlp.tflite` (`276.436` B): Model TFLite MLP abjad (`input: [1, 126] float32`, `output: [1, 24] float32`).
  - `talky_mlp.keras` (`246.089` B): Model Keras MLP abjad.
  - `model.weights.h5` (`770.600` B): Bobot model HDF5.
  - `labels.txt` (`48` B): 24 kelas label abjad (`A`–`I`, `K`–`Q`, `S`–`Z`).
  - `talky_kata_1dcnn.tflite` (`249.164` B): Model TFLite 1D-CNN kata sapaan (`input: [1, 30, 132] float32`, `output: [1, 19] float32`).
  - `labels_kata.txt` (`147` B): 19 kelas label kata sapaan (`APA` s.d. `TULI`).
  - `config.json` (`11.496` B): Arsitektur Keras Functional `Talky_Kata_1DCNN` + optimizer `Adam (lr=0.001)` + loss `sparse_categorical_crossentropy`.
  - `metadata.json` (`64` B): Metadata penyimpanan model (`keras_version: 3.15.1`, `date_saved: 2026-12-07@00:52:25`).
  - `eksperimen.csv` (`303` B): Hasil 7 eksperimen tuning arsitektur & hyperparameter MLP pada dataset SIBI sebelumnya.
  - `learning_curve.csv` (`151` B): Kurva pembelajaran akurasi uji terhadap porsi data latih (25%–100% dari `36.102` sampel).
- **`file.md/`**:
  - `PANDUAN_FLUTTER_SHEVA.md` (`20.742` B)
  - `PROJECT_ARCHITECTURE.md` (`10.463` B)
  - `progres.md` (`42.126` B)
  - `projek.md` (`27.216` B)
- **`tests/`**:
  - `tests/test_dua_tangan.py` (`3.291` B): Skrip OpenCV + MediaPipe Python (`num_hands=2`) untuk memvalidasi pengurutan kiri-kanan pergelangan dan penggabungan vektor 126 fitur (`2 x 63`).
  - `tests/hand_landmarker.task` (`7.819.105` B): Model MediaPipe Hand Landmarker.

### 2.3 Rincian Isi `talky_app/`

- **Konfigurasi Proyek**:
  - `pubspec.yaml` (`4.296` B), `pubspec.lock` (`10.227` B), `analysis_options.yaml` (`1.448` B), `README.md` (`568` B).
- **Kode Sumber Dart (`talky_app/lib/`)**:
  - `lib/main.dart` (`4.222` B) — Entry point, `TalkyApp`, `AppShell` (AppBar + Drawer + Bottom NavigationBar 3 tab), `_StatusTangan`.
  - `lib/app_state.dart` (`527` B) — State global reaktif (`ValueNotifier`: `riwayat`, `tanganTerdeteksi`, `RiwayatItem`).
  - `lib/app_theme.dart` (`1.094` B) — Palet warna (`AppColors`) dan tema Material 3 (`appTheme()`).
  - `lib/sibi_normalizer.dart` (`19.908` B) — Inti matematika normalisasi 1 tangan (`63`), pemetaan 2 tangan (`126`), fitur spasio-temporal Kata Sapaan (`30 x 132`), stabilisasi slot, rotasi sensor Android, detektor gerak aktif, dan disambiguasi bentuk `C` vs `O`.
  - `lib/sibi_classifier.dart` (`6.668` B) — Classifier abjad (`talky_mlp.tflite` via `tflite_flutter` atau `model_weights.json` pure Dart), *Hand-Count Gate*, dan disambiguasi `C`/`O`.
  - `lib/kata_classifier.dart` (`7.730` B) — Classifier 1D-CNN 19 kata sapaan (`talky_kata_1dcnn.tflite` atau `kata_weights.json` pure Dart lengkap dengan implementasi `Conv1D`, `ReLU`, `BatchNorm`, `MaxPooling1D`, `GlobalAveragePooling1D`, `Dense`, dan `Softmax`).
  - `lib/jz_detector.dart` (`5.657` B) — Detektor heuristik berbasis lintasan (*trajectory tracking*) untuk huruf dinamis `J` dan `Z`.
  - `lib/hand_source.dart` (`686` B) — Abstraksi sumber kamera & landmark (`HandSource`, `HandSample`).
  - `lib/hand_source_factory.dart` (`139` B) — Conditional export pemilih implementasi platform (`io` vs `js_interop` vs `stub`).
  - `lib/hand_source_mobile.dart` (`5.508` B) — Implementasi Android/iOS menggunakan `camera` (`ResolutionPreset.medium`, `yuv420`) dan `hand_landmarker` (GPU delegate dengan fallback CPU).
  - `lib/hand_source_web.dart` (`3.696` B) — Implementasi Web (`dart:js_interop` & `HtmlElementView`) yang memanggil `window.talkyHand` di `web/talky_hand.js`.
  - `lib/hand_source_stub.dart` (`545` B) — Fallback untuk platform desktop selain Web/Mobile.
  - `lib/tflite_runner.dart` (`83` B), `lib/tflite_runner_io.dart` (`1.597` B), `lib/tflite_runner_stub.dart` (`504` B) — Pembungkus `Interpreter.fromAsset` (`tflite_flutter`) dengan conditional export agar tetap bisa dikompilasi di Web.
  - `lib/hand_painter.dart` (`3.225` B) — `HandPainter` (ilustrasi rangka tangan statis saat kamera belum aktif) dan `LiveHandPainter` (penggambar kerangka landmark 21 titik secara *live* bila dibutuhkan).
- **Halaman Antarmuka (`talky_app/lib/screens/`)**:
  - `lib/screens/splash_screen.dart` (`4.293` B) — Layar pembuka animasi fade (`2200 ms`, dapat dilewati dengan ketuk layar).
  - `lib/screens/translate_screen.dart` (`31.281` B) — Halaman utama Terjemah (pilihan 3 mode, kartu kamera, lencana prediksi live, stabilisasi abjad & kata sapaan, kontrol teks `Spasi`, `Backspace`, `Salin`, `Simpan`, `Hapus`).
  - `lib/screens/guide_screen.dart` (`11.254` B) — Halaman Panduan SIBI (pencarian, 4 filter chip: `Semua Huruf`, `Statis`, `Gerak (J, Z)`, `Kata Sapaan (19)`, grid 3 kolom, dan modal detail bawah).
  - `lib/screens/history_screen.dart` (`2.193` B) — Halaman Riwayat hasil terjemahan yang tersimpan (salin ke clipboard & hapus item).
- **Aset (`talky_app/assets/`)**:
  - `assets/model/`: `talky_mlp.tflite` (`276.436` B), `model_weights.json` (`1.399.020` B), `labels.txt` (`48` B), `talky_kata_1dcnn.tflite` (`249.164` B), `kata_weights.json` (`1.245.121` B), `labels_kata.txt` (`147` B), `hand_landmarker.task` (`7.819.105` B).
  - `assets/panduan/`: 24 gambar statis persegi `A.jpg`–`I.jpg`, `K.jpg`–`Y.jpg` (berukuran ~`26 KB`–`50 KB`) + 1 animasi GIF persegi `J.gif` (`240x240`, `51` frame, `100 ms/frame`, `1.510.088` B).
- **Web (`talky_app/web/`)**:
  - `web/index.html` (`1.315` B) — Memuat `talky_hand.js?v=2.8` dan `flutter_bootstrap.js`.
  - `web/talky_hand.js` (`11.862` B) — Jembatan MediaPipe Tasks Vision Web (`@mediapipe/tasks-vision@0.10.14`), downscaling canvas AI `MAKS_DIMENSI_AI = 480`, throttling `JEDA_MIN_MS = 80`, fallback GPU ke CPU otomatis setelah 5 error beruntun, serta pemilihan kamera depan/belakang (`exact facingMode` + pencocokan label perangkat).
  - `web/manifest.json` (`949` B), `web/favicon.png`, `web/icons/*`.
- **Native Shell (`android/`, `ios/`, `windows/`)**:
  - `android/app/src/main/AndroidManifest.xml` (`2.394` B) — Deklarasi izin `android.permission.CAMERA` dan fitur opsional `android.hardware.camera`.
  - `android/app/build.gradle.kts` — Konfigurasi `minSdk >= 24`, `JavaVersion.VERSION_11`, dan `androidResources { noCompress += listOf("tflite", "task") }` agar aset model tidak terkompresi di APK.
  - `android/app/src/main/kotlin/com/example/talky_app/MainActivity.kt` (`128` B) — `FlutterActivity` standar.
  - Template standar Flutter untuk `ios/` dan `windows/`.
- **Pengujian (`talky_app/test/`)**:
  - `test/talky_pipeline_test.dart` (`9.714` B) — 10 unit test pipeline normalisasi, rotasi sensor, alignment slot, segmentasi gerak kata, C vs O, dan `JzDetector`.
  - `test/appshell_render_test.dart` (`607` B) — Widget test rendering `AppShell` dan `TranslateScreen` pada ukuran layar ponsel `360x800`.
  - `test/widget_test.dart` (`334` B) — Smoke test rendering `SplashScreen` pada `TalkyApp`.

---

## 3. Arsitektur Sistem & Alur Pemrosesan *Real-Time*

Aplikasi dijalankan dalam loop periodik setiap `85 ms` (~11–12 FPS pemrosesan di Dart melalui `Timer.periodic` pada `TranslateScreen._proses`), sejalan dengan throttling penangkapan frame di Web (`80 ms`) dan Mobile (`65 ms`).

```mermaid
flowchart TD
    A["Kamera (Android Camera2 / Web getUserMedia)"] --> B["MediaPipe Hand Landmarker (maks 2 tangan, 21 titik 3D)"]
    B --> C["Transformasi Koordinat (Rotasi Sensor Android / Mirror Kamera Depan)"]
    C --> D["Pemetaan Slot Tangan (extractTwoHandSlots + alignWithPrevious)"]
    D --> E{"Entry Warm-up >= 320 ms?"}
    E -- "Belum" --> F["Badge: Siapkan pose..."]
    E -- "Sudah" --> G{"Mode Deteksi"}

    G -- "Otomatis / Huruf (1 tangan)" --> H["JzDetector (Lintasan kelingking J / telunjuk Z)"]
    H -- "Terdeteksi" --> I["Tulis Huruf + Reset Buffer"]
    H -- "Tidak" --> J{"Mode == Kata atau Gerak Kata Aktif?"}

    G -- "Mode Kata Sapaan" --> K["Jalur 1D-CNN Kata Sapaan [30, 132]"]
    J -- "Otomatis: adaGerakKata == true" --> K
    J -- "Tidak / Mode Huruf" --> L["Jalur MLP Abjad [1, 126]"]

    K --> K1{"Conf >= Threshold & Margin >= MinMargin & Voting Terpenuhi?"}
    K1 -- "Ya" --> K2["Tulis Kata + Cooldown 1500 ms"]

    L --> L1{"stepMotion <= 0.018?"}
    L1 -- "Bergerak" --> L2["Tunda Timer Tahan Pose"]
    L1 -- "Diam" --> L3["Majority Voting (4/5 frame) + Tahan >= 750 ms"]
    L3 --> L4["Tulis Huruf"]
```

### 3.1 Tiga Mode Deteksi pada `TranslateScreen`
Pengguna dapat memilih mode melalui bilah chip di atas tampilan kamera (`enum _ModeDeteksi`):
1. **`Otomatis` (`_ModeDeteksi.otomatis`)**: Menjalankan `JzDetector` (bila 1 tangan), mengevaluasi `KataClassifier` jika terdeteksi gerakan dinamis kata yang cukup kuat, dan memproses `SibiClassifier` saat pose diam.
2. **`Huruf (A-Z)` (`_ModeDeteksi.huruf`)**: Menonaktifkan buffer Kata Sapaan sepenuhnya sehingga fokus pada ejaan huruf statis (MLP) dan dinamis (`J`/`Z`).
3. **`Kata Sapaan` (`_ModeDeteksi.kata`)**: Menonaktifkan `JzDetector` dan `SibiClassifier`, menggunakan ambang deteksi kata yang lebih responsif (`minFrames = 16`, `minSuara = 3`, `minMargin = 0.20`).

### 3.2 Tabel Parameter Stabilisasi & *Anti-False-Trigger* (`TranslateScreen`)

| Parameter | Nilai | Peran dalam Pipeline |
| :--- | :--- | :--- |
| Loop proses Dart | `85 ms` | Interval pembacaan koordinat landmark dan inferensi |
| `cerminUntukModel` | `true` | Membalik sumbu X (`1 - x`) & menukar label `Left`/`Right` saat kamera depan aktif agar selaras dengan data latih |
| `warmupMs` | `320 ms` | *Entry Warm-up Guard*: menahan prediksi saat tangan baru masuk bingkai |
| `resetHilangMs` | `450 ms` | Batas toleransi tangan hilang sesaat sebelum seluruh state/buffer di-reset |
| `autoSpaceMs` | `1400 ms` | Menambahkan spasi otomatis setelah tangan keluar dari bingkai jika sebelumnya sedang mengeja huruf |
| `ambangDiam` | `0.018` | Batas gerak antarslot (`computeSlotMotion`) untuk memisahkan pose huruf diam vs gerakan kata |
| `ambangYakinAbjad` | `0.60` | Skor kepercayaan minimum prediksi MLP abjad agar masuk voting |
| `jendelaAbjad` / `minSuaraAbjad` | `5` / `4` | Majority voting: minimal `4` dari `5` frame terakhir identik |
| `tahanAbjadMs` | `750 ms` | Durasi pose harus ditahan stabil sebelum huruf tercetak ke hasil |
| `panjangSekuensKata` | `30` | Panjang jendela sekuens temporal input model 1D-CNN |
| `jendelaKata` | `5` | Panjang jendela voting kata; butuh `3` suara (mode Kata) atau `4` suara (mode Otomatis) |
| `cooldownKataMs` | `1500 ms` | Masa jeda setelah kata sapaan tertulis untuk mencegah pengulangan beruntun |
| Proteksi oklusi 2-tangan | `< 350 ms`, `< 3` frame | Menahan pembacaan 1 tangan sesaat jika baru saja ada 2 tangan agar huruf 2-tangan (mis. `D`) tidak berkedip ke huruf 1-tangan |

---

## 4. Rekayasa Fitur & Matematika Normalisasi (`SibiNormalizer`)

Seluruh prapemrosesan fitur diimplementasikan secara deterministik di [sibi_normalizer.dart](file:///d:/SEMESTER%205/TA/TALKY2/talky/talky_app/lib/sibi_normalizer.dart):

### 4.1 Normalisasi Lokal Per Tangan (`63` Fitur)
Untuk 21 titik landmark 3D $P_i = (x_i, y_i, z_i)$ dengan $i \in \{0, \dots, 20\}$:
1. **Translasi terhadap pergelangan ($P_0$)**:
   $$P'_i = P_i - P_0$$
2. **Penskalaan (*Scale Invariance*) terhadap jarak Euclidean terjauh**:
   $$d_{\max} = \max_{i=0}^{20} \sqrt{(x'_i)^2 + (y'_i)^2 + (z'_i)^2}$$
   Jika $d_{\max} < 10^{-6}$, frame dianggap tidak valid.
3. **Vektor fitur 63 elemen**:
   $$\mathbf{v}_i = \frac{P'_i}{d_{\max}}, \quad \text{di-flatten menjadi } [x_0, y_0, z_0, \dots, x_{20}, y_{20}, z_{20}] \in \mathbb{R}^{63}$$

### 4.2 Pemetaan Slot Dua Tangan (`126` Fitur)
Fungsi `extractTwoHandSlots` dan `slotsTo126` memetakan 1 atau 2 tangan ke vektor `126` elemen:
- **Indeks `0..62`**: Slot tangan kanan (*rightSlot*, sesuai label `'Left'` dari MediaPipe pada kamera cermin).
- **Indeks `63..125`**: Slot tangan kiri (*leftSlot*, sesuai label `'Right'` pada kamera cermin).
- **Heuristik pemetaan 2 tangan**: Jika jarak horizontal pergelangan `< 0.14` dan kedua label `handedness` berbeda, pemetaan memakai `handedness`; jika tidak, tangan diurutkan berdasarkan `wristX` (lebih kecil $\rightarrow$ `leftSlot`, lebih besar $\rightarrow$ `rightSlot`).
- **Konsistensi Temporal (`alignWithPrevious`)**: Saat `handedness` tidak tersedia (misalnya di Mobile) dan dua pergelangan berdekatan/menyilang (`|cr.wristX - cl.wristX| < 0.20`), atau ketika salah satu tangan tiba-tiba hilang dari deteksi, fungsi memilih pasangan slot dengan jarak Euclidean kuadrat minimum terhadap frame sebelumnya agar slot tidak tertukar.

### 4.3 Fitur Spasio-Temporal Kata Sapaan (`[30, 132]`)
Fungsi `buildKataSequenceFeatures` menyusun matriks `[30, 132]` untuk input model 1D-CNN:
- **Kolom `0..125`**: Vektor bentuk 2 tangan (`rightSlot` 0..62, `leftSlot` 63..125).
- **Kolom `126..128` (gerak global tangan kanan)** & **`129..131` (gerak global tangan kiri)**:
  $$\Delta x_t = \text{clamp}\left(\frac{\text{wristX}_t - \overline{\text{wristX}}}{\overline{\text{scale}}}, -4.0, 4.0\right)$$
  $$\Delta y_t = \text{clamp}\left(\frac{\text{wristY}_t - \overline{\text{wristY}}}{\overline{\text{scale}}}, -4.0, 4.0\right)$$
  $$\Delta s_t = \text{clamp}\left(\ln\left(\frac{\text{scale}_t}{\overline{\text{scale}}}\right), -2.0, 2.0\right)$$
- **Resampling jendela pendek (`resampleShort = true`)**: Bila segmen gerakan aktif berisi antara `16`–`29` frame, fungsi merentangkan urutan frame secara merata menjadi `30` langkah waktu sehingga tidak timbul *zero-padding* buatan di awal sekuens.

### 4.4 Pemisahan Gerak Aktif, Segmentasi Jendela, & Disambiguasi
- **`computeSlotMotion`**: Menghitung gerak per slot sebagai nilai maksimum dari perpindahan pergelangan (`wristMove`), rasio perubahan skala (`scaleMove * 0.35`), dan perubahan bentuk 21 titik (`shapeMove * 0.35`).
- **`extractActiveGestureWindow`**: Memangkas frame diam di awal buffer (jika terdapat `>= 3` frame tenang `< 0.015` sebelum sisa jendela minimal `minFrames`) agar gerakan terbaru berada tepat di fokus sekuens.
- **`isDynamicWordMotion`**: Memvalidasi gerakan nyata dengan kombinasi keaktifan terbaru (`recentAvg >= 0.012`, `recentMovingCount >= 4` atau `recentRange >= 0.045`) dan energi total salah satu dari: rentang posisi pergelangan (`computeSlotWristRange`), rasio kedalaman maju-mundur (`computeSlotScaleRatio`, mis. *SELAMAT*, *SAYA*, *TERIMA KASIH*), atau sebaran perubahan bentuk jari (`computeSlotShapeSpread`, mis. *MAAF*, *APA*, *TEMAN*).
- **`mirrorLeftToRightSlot`**: Cadangan cermin sumbu X (`-x`) jika pengguna memperagakan kata 1-tangan menggunakan tangan kiri.
- **`isOpenCShape`**: Aturan geometris pada vektor `norm63` (jarak jempol `#4` ke telunjuk `#8` dan tengah `#12` `>= 0.24`, jarak `#8` ke `#12` `<= 0.22`, jari terbuka terhadap buku jari `#5` & `#9`) untuk mencegah huruf **`C`** terbuka salah terdeteksi menjadi **`O`**.

---

## 5. Spesifikasi Model Machine Learning, Heuristik, & Dataset

### 5.1 Model 1 — Klasifikasi Abjad Statis (`SibiClassifier`)
- **Artefak**: `assets/model/talky_mlp.tflite` (`276.436` B) & `assets/model/model_weights.json` (`1.399.020` B)
- **Dimensi Tensor**: Input `[1, 126] float32`, Output `[1, 24] float32`
- **Arsitektur Layer (terverifikasi dari `model_weights.json`)**:
  1. Input Layer: `126` fitur (`2 x 63` koordinat ternormalisasi)
  2. Dense Layer 1: `256` unit, aktivasi `ReLU`
  3. Dense Layer 2: `128` unit, aktivasi `ReLU`
  4. Output Layer: `24` unit, aktivasi `Softmax`
- **Daftar 24 Kelas (`labels.txt`)**: `A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, S, T, U, V, W, X, Y, Z`
- **Logika Pasca-Inferensi**:
  - **Hand-Count Gate**: Memisahkan kelas 2-tangan (`A, B, D, F, G, H, K, M, N, P, Q, S, T, W, X, Y` = 16 huruf) dan kelas 1-tangan (`C, E, I, L, O, R, U, V, Z` = 9 huruf). Bila `handCount == 1`, probabilitas kelas 2-tangan dinolkan; bila `handCount >= 2`, probabilitas kelas 1-tangan dinolkan dan sisa probabilitas 2-tangan dinormalisasi ulang jika total massanya `>= 0.40`.
  - **Disambiguasi `C` vs `O`**: Jika prediksi teratas pada 1 tangan adalah `O` tetapi `SibiNormalizer.isOpenCShape` bernilai `true`, label dikoreksi menjadi `C` dengan skor kepercayaan `max(conf, 0.85)`.

### 5.2 Model 2 — Klasifikasi Kata Sapaan Dinamis (`KataClassifier`)
- **Artefak**: `assets/model/talky_kata_1dcnn.tflite` (`249.164` B), `assets/model/kata_weights.json` (`1.245.121` B), dan `model/config.json` (`Talky_Kata_1DCNN`)
- **Dimensi Tensor**: Input `[1, 30, 132] float32`, Output `[1, 19] float32`
- **Arsitektur Layer (terverifikasi dari `model/config.json` & `kata_weights.json`)**:
  1. `InputLayer`: `(30, 132)`
  2. `Conv1D`: `filters=64`, `kernel_size=3`, `padding='same'`, `activation='relu'` $\rightarrow$ `BatchNormalization` $\rightarrow$ `MaxPooling1D(pool_size=2, strides=2)` $\rightarrow$ `Dropout(0.2)` (output `[15, 64]`)
  3. `Conv1D`: `filters=128`, `kernel_size=3`, `padding='same'`, `activation='relu'` $\rightarrow$ `BatchNormalization` $\rightarrow$ `MaxPooling1D(pool_size=2, strides=2)` $\rightarrow$ `Dropout(0.3)` (output `[7, 128]`)
  4. `GlobalAveragePooling1D` (output `[128]`)
  5. `Dense`: `64` unit, `activation='relu'` $\rightarrow$ `Dropout(0.3)`
  6. `Dense` (`prediction`): `19` unit, `activation='softmax'`
- **Optimizer & Loss (`model/config.json`)**: `Adam (lr=0.001)`, `sparse_categorical_crossentropy`, metrik `accuracy`.
- **Daftar 19 Kelas (`labels_kata.txt`)**: `APA`, `BAGAIMANA`, `BERANGKAT`, `DENGAR`, `DI_MANA`, `HALO`, `KAPAN`, `MAAF`, `MALAM`, `MENGAPA`, `PAGI`, `SAYA`, `SELAMAT`, `SIANG`, `SIAPA`, `SORE`, `TEMAN`, `TERIMA_KASIH`, `TULI`.
- **Ambang Keputusan (`TranslateScreen`)**:
  - Mode **Kata Sapaan**: `minConfKata = 0.72` (2 tangan) / `0.76` (1 tangan), `minMargin = 0.20`, voting `3/5` frame.
  - Mode **Otomatis**: `minConfKata = 0.84` (2 tangan) / `0.86` (1 tangan), `minMargin = 0.28`, voting `4/5` frame.

### 5.3 Modul 3 — Detektor Huruf Dinamis `J` & `Z` (`JzDetector`)
- Menggunakan pelacakan koordinat ujung jari kelingking (landmark `#20` untuk `J`) dan telunjuk (landmark `#8` untuk `Z`) pada jendela `1.5 detik` (`maxGapSec = 0.35`, `cooldownSec = 1.5`).
- Kurva lintasan di-resample merata menjadi 4 titik (`p0..p3`) lalu dinormalisasi terhadap ukuran telapak (`jarak wrist #0 ke pangkal tengah #9`):
  - **Kriteria `J`**: `path >= 1.2`, turun vertikal total `> 0.5`, segmen awal bergerak ke bawah (`d0.y > 0.3`), dan segmen akhir melengkung ke kiri (`d2.x < -0.3`).
  - **Kriteria `Z`**: `path >= 2.0`, segmen awal ke kanan (`d0.x > 0.3`), segmen tengah diagonal kiri-bawah (`d1.x < -0.3`, `d1.y > 0.15`), dan segmen akhir ke kanan (`d2.x > 0.3`).
- Pada konfigurasi `labels.txt` saat ini (yang sudah memiliki kelas `Z` statis), `_konfigurasiJz()` otomatis mengaktifkan `JzDetector` hanya untuk huruf yang tidak ada di `labels.txt` (yakni `'J'`).

### 5.4 Data Eksperimen & Dataset Lokal di Workspace
1. **`data/dataset.csv`**: `4.803` baris landmark 1 tangan (`66` kolom) dari 2 orang (`sheva`: `2.401`, `nathan`: `2.402`) untuk 24 huruf `A–Y` (tanpa `J`).
2. **`model/eksperimen.csv`** (7 skenario eksperimen MLP pada arsitektur `n1, n2, dropout, lr`):
   - Terbaik berdasarkan `val_acc`: no. 4 (`128, 64, dropout 0.2, lr 0.001, 76 epoch` $\rightarrow$ `val_acc = 0.9958`, `test_acc = 0.7796`).
   - Terbaik berdasarkan `test_acc`: no. 3 (`256, 128, dropout 0.3, lr 0.001, 50 epoch` $\rightarrow$ `val_acc = 0.9927`, `test_acc = 0.7875`).
3. **`model/learning_curve.csv`** (`36.102` total sampel latih):
   - 25% (`9.025` sampel): rata-rata `test_acc = 0.7463` ($\sigma = 0.0056$)
   - 50% (`18.051` sampel): rata-rata `test_acc = 0.7622` ($\sigma = 0.0074$)
   - 75% (`27.076` sampel): rata-rata `test_acc = 0.7764` ($\sigma = 0.0031$)
   - 100% (`36.102` sampel): rata-rata `test_acc = 0.7788` ($\sigma = 0.0119$)
4. **`data_kata/HALO/`**: 31 sampel rekaman sekuens `(30, 63)` `float32`.

---

## 6. Antarmuka Pengguna (UI) & Modul Kode Flutter

### 6.1 Navigasi & Tema
- **`SplashScreen` ([splash_screen.dart](file:///d:/SEMESTER%205/TA/TALKY2/talky/talky_app/lib/screens/splash_screen.dart))**: Tampilan penuh berlatar `AppColors.teal` (`#0F6B74`), ikon tangan di lingkaran putih, transisi `FadeTransition` ke `AppShell` setelah `2.200 ms` (atau saat diketuk).
- **`AppShell` ([main.dart](file:///d:/SEMESTER%205/TA/TALKY2/talky/talky_app/lib/main.dart))**: Menggunakan `IndexedStack` agar state ketiga halaman tetap terjaga saat berpindah tab:
  1. Tab **Terjemah** (`TranslateScreen`) + lencana live `_StatusTangan` (`Tangan terdeteksi` / `Tangan tidak terdeteksi`).
  2. Tab **Panduan** (`GuideScreen`).
  3. Tab **Riwayat** (`HistoryScreen`).
- **`AppColors` ([app_theme.dart](file:///d:/SEMESTER%205/TA/TALKY2/talky/talky_app/lib/app_theme.dart))**: `teal` (`#0F6B74`), `tealGelap` (`#1D3A3F`), `panel` (`#EAF1F3`), `chip` (`#E6EEF1`), `teks` (`#12303A`), `emas` (`#F2B53B`), `hijau` (`#2EAD62`).

### 6.2 Halaman Terjemah (`TranslateScreen`)
- **Bilah Mode**: Pilihan 3 mode (`Otomatis`, `Huruf (A-Z)`, `Kata Sapaan`) di bagian atas.
- **Kartu Kamera (`flex: 9`)**:
  - Menampilkan pratinjau kamera dengan proporsi penuh (`BoxFit.contain` di Android via `FittedBox` pada `hand_source_mobile.dart`, dan `objectFit: contain` pada elemen `<video>` di `talky_hand.js`) agar area pandang tidak terpotong (*crop zoom*) berlebihan.
  - Tombol bulat kanan atas: Mulai/Berhenti kamera dan Ganti Kamera (Depan/Belakang).
  - Lencana live kiri atas (`_lencanaLive`): Menampilkan kandidat huruf/kata, skor persentase kepercayaan, dan indikator progres tahan pose (`LinearProgressIndicator` warna emas untuk huruf, hijau untuk kata).
  - Catatan visual: `LiveHandPainter` tersedia di `hand_painter.dart`, namun pada tampilan kamera live saat ini kerangka titik kuning tidak digambar di atas video sesuai preferensi UI yang bersih.
- **Panel Hasil (`flex: 10`)**:
  - Header `HASIL TERJEMAHAN` + chip `Terakhir: ...`.
  - Teks hasil responsif (`26.0` untuk `<= 10` karakter, `22.0` untuk `<= 24` karakter, `19.0` untuk teks lebih panjang) di dalam `SingleChildScrollView` yang otomatis scroll ke bawah saat karakter baru masuk.
  - Tombol edit cepat (`Spasi` & `Backspace`) serta 3 tombol aksi utama: `Salin`, `Simpan` (ke `riwayat`), dan `Hapus`.

### 6.3 Halaman Panduan (`GuideScreen`) & Riwayat (`HistoryScreen`)
- **`GuideScreen`**: Menampilkan daftar abjad `A`–`Z` (26 huruf) dan `19` kata sapaan (`APA`–`TULI`) dengan filter chip (`Semua Huruf`, `Statis`, `Gerak (J, Z)`, `Kata Sapaan (19)`) serta pencarian teks.
  - Huruf statis (`A`–`I`, `K`–`Y` termasuk `R`) menampilkan foto persegi `1:1` dari `assets/panduan/<HURUF>.jpg`.
  - Huruf **`J`** menampilkan animasi GIF persegi `1:1` looping [J.gif](file:///d:/SEMESTER%205/TA/TALKY2/talky/talky_app/assets/panduan/J.gif) (`240x240`, `51` frame) yang seragam dengan kotak kartu huruf lain.
  - Huruf **`Z`** menampilkan ikon `Icons.gesture`, sedangkan kata sapaan menampilkan ikon `Icons.waving_hand_outlined` disertai deskripsi cara peragaan pada pop-up modal `_buka`.
- **`HistoryScreen`**: Membaca `ValueNotifier<List<RiwayatItem>>` (`app_state.dart`) secara reaktif (penyimpanan in-memory selama sesi aplikasi berjalan), menampilkan timestamp `DD/MM/YYYY HH:mm`, serta tombol salin dan hapus.

### 6.4 Integrasi Platform Web (`web/talky_hand.js`) & Mobile (`hand_source_mobile.dart`)
- **Web (`talky_hand.js` v2.8)**:
  - Menggunakan `requestVideoFrameCallback` (fallback `requestAnimationFrame`) dan menyalin video ke `procCanvas` dengan sisi terpanjang maksimal `480px` sebelum dikirim ke `HandLandmarker.detectForVideo`.
  - Menghentikan seluruh track dan menunggu `250 ms` saat pergantian kamera (`start`) agar driver kamera (termasuk Camera2 HAL di browser HP) melepas sensor dengan bersih.
  - Mencoba constraint `facingMode: { exact: facing }` (`640x480`), lalu pencocokan `deviceId` via `enumerateDevices()`, lalu fallback `ideal`.
- **Android/iOS (`hand_source_mobile.dart`)**:
  - Menggunakan `ResolutionPreset.medium` (`yuv420`) dengan throttling `65 ms` dan `HandLandmarkerDelegate.gpu` (fallback `cpu`).
  - Memutar koordinat sensor mentah dengan `SibiNormalizer.rotateNormalizedPoint` sesuai `controller.description.sensorOrientation` (`0`, `90`, `180`, `270`).

---

## 7. Pengujian & Verifikasi Kode

Seluruh pengujian otomatis pada proyek Flutter diuji di direktori `talky_app/` dan dinyatakan lulus setelah perubahan terakhir:

1. **`flutter analyze --no-pub`**: `No issues found!`
2. **`flutter test --no-pub`**: **`12` test lulus seluruhnya (`All tests passed!`)**, terdiri dari:
   - `test/talky_pipeline_test.dart` (10 test):
     1. `normalize` menghasilkan 63 angka dan titik pergelangan `(0, 0, 0)`.
     2. `normalizeTwoHands` menghasilkan 126 angka dengan padding nol untuk 1 tangan.
     3. `buildKataSequenceFeatures` menghasilkan `[30, 132]` beserta gerak global `dx, dy, dscale`.
     4. `rotateNormalizedPoint` memutar koordinat sensor Android (90° dan 270°) ke potret tegak.
     5. `computeSlotWristRange` & `isDynamicWordMotion` menolak pose diam bergetar maupun oklusi 1 frame, serta menerima gerakan kata nyata.
     6. `alignWithPrevious` menjaga slot 2 tangan tidak tertukar saat pergelangan menyilang.
     7. `buildKataSequenceFeatures(..., resampleShort: true)` merentangkan 16 frame menjadi 30 frame tanpa *zero-padding*.
     8. `isOpenCShape` membedakan pose `C` terbuka vs `O` tertutup.
     9. `extractActiveGestureWindow` memangkas frame diam awal (termasuk noise kedipan) dan menerima gerak maju-mundur skala.
     10. `JzDetector`: `enabledLetters` membatasi deteksi hanya ke `'J'` ketika `'Z'` dinonaktifkan.
   - `test/appshell_render_test.dart` (1 test): Render `AppShell` & `TranslateScreen` pada resolusi `360x800` tanpa overflow.
   - `test/widget_test.dart` (1 test): Render `SplashScreen` pada `TalkyApp`.
3. **`tests/test_dua_tangan.py`**: Skrip verifikasi manual Python + webcam untuk menguji ekstraksi 2 tangan (`2 x 63 = 126` fitur).

---

## 8. Catatan Penting & Batasan Teknis (Untuk Bab Pembahasan / Evaluasi Laporan TA)

Beberapa fakta teknis di kode saat ini penting dicatat agar selaras saat ditulis di laporan TA atau dijelaskan saat sidang:

1. **Sinkronisasi Versi Model vs Dokumen Arsitektur Awal**:
   - Dokumen awal `file.md/PROJECT_ARCHITECTURE.md` mendeskripsikan model abjad SIBI 1 tangan (`1x63`, `Dense 128->64`) dan Kata Sapaan `(30, 63)`.
   - Pada implementasi final di `talky_app/assets/model/`, model telah berkembang menjadi **2 tangan BISINDO (`[1, 126]`, `Dense 256->128->24`)** dan **Kata Sapaan spasio-temporal (`[1, 30, 132]`, 19 kelas)**. Dataset mentah lokal di `data/dataset.csv` (`4.803` baris 1 tangan) dan `data_kata/HALO/` (`31` `.npy` `30x63`) merupakan arsip pengumpulan data fase sebelumnya, sedangkan bobot model final (`talky_mlp.tflite`, `talky_kata_1dcnn.tflite`, serta `.json`) diintegrasikan ke folder `model/` dan `talky_app/assets/model/`.
2. **Label Kelas Abjad (`labels.txt`) vs `GuideScreen`**:
   - File `labels.txt` dan `model_weights.json` berisi **24 kelas**: `A–I`, `K–Q`, `S–Z` (sudah menyertakan `Z`, tanpa `J` dan `R`).
   - Karena `Z` sudah ada di `labels.txt`, `TranslateScreen._konfigurasiJz()` secara otomatis mengaktifkan `JzDetector` hanya untuk huruf `'J'`. Sementara itu, `GuideScreen` tetap menampilkan seluruh 26 huruf `A–Z` beserta aset `R.jpg` (dan `Z` memakai ikon gerak).
3. **Persistensi Riwayat**:
   - Daftar riwayat di `app_state.dart` disimpan menggunakan `ValueNotifier` di memori RAM (belum menggunakan penyimpanan lokal permanen seperti `SharedPreferences` atau SQLite), sehingga riwayat ter-reset ketika aplikasi ditutup penuh.
4. **Ketergantungan CDN MediaPipe di Versi Web**:
   - Versi Web memuat modul WASM `@mediapipe/tasks-vision@0.10.14` dari `cdn.jsdelivr.net` pada `web/talky_hand.js`, sehingga browser memerlukan koneksi internet saat inisialisasi awal Web (sedangkan versi Android/iOS memakai `assets/model/hand_landmarker.task` dan `.tflite` secara penuh *offline*).
