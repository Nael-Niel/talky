# Handoff & Konteks Terbaru untuk Antigravity (`talky_app` Flutter)

> **Dokumen sinkronisasi** antara tim ML (`talky-ml` / VS Code) dan pengembang Flutter (`talky_app` / Antigravity).
> **Diperbarui:** 14 Desember 2026 (Abjad BISINDO `24` kelas `[1, 126]` + heuristik `J/R`, Kata `19` kelas `[1, 30, 138]` + `PoseLandmarker` bahu + `Selamat (nathan)` + `BAGAIMANA` baru `nathan/sheva` — sudah tersinkron penuh ke `talky-flutter` dengan Mode `Kata | Abjad` 1:1 `04_test_realtime_kata.py` + auto-switch instan ke Abjad)

---

## 1. Status Terbaru Sisi ML (`talky-ml`)

### Ringkasan Pasangan Model & Label untuk `talky_app/assets/model/`

Setiap model TFLite selalu berpasangan dengan file `.txt` label hasil training untuk menerjemahkan indeks probabilitas output (`0..N-1`) menjadi huruf atau kata:

| Mode | File Model (`talky-ml`) | File Label (Hasil Training) | Runner Chrome Web (Pure Dart) | Status di `talky_app` |
|---|---|---|---|---|
| **Abjad BISINDO (`24` kelas `A–I, K–Q, S–Z` + `J, R` heuristik)** | `model/talky_mlp.tflite` (`276.436` B / `269,96 KB`, input **`[1, 126]`**) | `model/labels.txt` (`70` B, **`24` kelas**) | `model_weights.json` + `abjad_bounds.json` (`126` fitur, `24` kelas) | **Tersinkron (`126` fitur, `AbjadOodBounds`, `JzDetector` `J/R`)** |
| **Kata (`19` kelas aktif `APA`–`TULI`)** | `model/talky_kata_1dcnn.tflite` (`255.448` B / `249,46 KB`, input **`[1, 30, 138]`**) | `model/labels_kata.txt` (`147` B, `APA`–`TULI`) | `kata_weights.json` (`641.495` B, `138` fitur + `inputBnScale/Offset` + `pose_landmarker_lite.task`) | **Tersinkron (`[30, 138]`, `PoseLandmarker` bahu, Mode `Kata` 1:1 Python + auto-switch `Abjad`)** |

> [!NOTE]
> - **`labels.txt` & `labels_kata.txt` adalah hasil otomatis dari script training** (`abjad/02_train_mlp_bisindo.py` dan `kata/02_train_1dcnn_kata.py`), **bukan** data sampel koordinat tangan.
> - **Huruf `J` & `R` (Heuristik) vs `Z` (MLP) pada BISINDO (`24` kelas):** Huruf **`J`** (ayunan kelingking) dan **`R`** (jentikan jari tengah) ditangani oleh `abjad/gerak_jz.py` / `lib/jz_detector.dart` dengan **`enabledLetters = {'J', 'R'}`**, sedangkan **`Z`** BISINDO berupa pose statis sehingga **tetap di `talky_mlp.tflite`**.
> - **Android (`tflite_flutter`) vs Web (`Chrome`):** Di Web (`Chrome`), `SibiClassifier` dan `KataClassifier` berjalan pure Dart memakai `model_weights.json` dan `kata_weights.json`. Untuk Android native nanti, `tflite_flutter` memakai `talky_mlp.tflite` dan `talky_kata_1dcnn.tflite`.

### Spesifikasi Kedua Model

1. **Model Abjad BISINDO (`talky_mlp` — `24` kelas `A–I, K–Q, S–Z`, `[1, 126]` + `J/R` heuristik):**
   - **Data BISINDO Murni (Tanpa Data SIBI):** Dilatih 100% dari rekaman BISINDO webcam tim `data/dataset_bisindo_rekam.csv` (`13.802` baris dari 6 orang: `hafiid`, `lawan`, `zidna`, `ahmad`, `nathan`, `mayang`), menyisihkan `J` & `R` (heuristik).
   - Evaluasi *unseen person* `lawan`: **`96,72%`**; model final `--mode split`: Val Total **`99,96%` (`2.596/2.597`)**.
   - **Hand-Count Gate & OOD Distance Gate (`abjad_bounds.npz` / `abjad_bounds.json`):** `hand_signature_63()` memakai `9` fitur per tangan (termasuk `d(4,9)` dan proyeksi jempol `out_p`) dengan batas `[p3, p97]` untuk huruf 1 tangan agar pose telunjuk-saja/kepalan/telapak terbuka tidak salah terbaca sebagai `L`/`C`/`I`.
   - Arsitektur MLP: `Input (126)` -> `Dense(256, ReLU)` -> `Dropout(0.25)` -> `Dense(128, ReLU)` -> `Dropout(0.20)` -> `Dense(24, Softmax)`.
   - Normalisasi: `SibiNormalizer.normalizeTwoHands(...)` (`126` float: `0..62` tangan kanan, `63..125` tangan kiri). Rumus dasar `SibiNormalizer.normalize(landmarks)` (`63` float) **tidak berubah**.

2. **Model Kata Sapaan Dasar (`talky_kata_1dcnn` — `19` kelas aktif, `[1, 30, 138]`):**
   - **Dataset terbaru (`14 Des 2026`, total `1.347` sampel `.npy` `[30, 138]`, `9` perekam):**
     - Penambahan video tim: `Apa/Bagaimana/Siang` (`mayang`, `nathan`, `sheva`), `Kapan (nathan)` (`29` klip), `Selamat (nathan)` (`25` klip, total `SELAMAT = 80` klip dari 4 orang).
     - Pembaruan `BAGAIMANA` ke gerakan rentangan kedua tangan lebar ke samping + *shrug* bahu (`nathan 29` + `sheva 17` = `46` klip, `hand_gap_max = 1.81–1.98` vs `APA = 1.10–1.31`); seluruh klip `BAGAIMANA` versi lama (`mayang` & WL-BISINDO) telah dihapus agar tidak tumpang tindih dengan `APA`.
   - **Evaluasi Model Terbaru:** Akurasi Uji **`99,26%` (`268/270`)** (`BAGAIMANA 9/9`, `KAPAN 16/16`, `APA 22/23`, `SELAMAT 15/16`). Selisih Keras vs TFLite: **`0.00000013`**.
   - **Rincian `138` fitur per frame (`build_kata_sequence_features()` di `talky_common.py` & `SibiNormalizer.buildKataSequenceFeatures()` di `lib/sibi_normalizer.dart`):**
     - `0..62`: tangan kanan (`normalize(pts)`, label `'Left'` di kamera cermin, `0.0` jika kosong)
     - `63..125`: tangan kiri (`normalize(pts)`, label `'Right'` di kamera cermin, `0.0` jika kosong)
     - `126..131`: `(dx_r, dy_r, dscale_r, dx_l, dy_l, dscale_l)` relatif rata-rata aktif sekuens `30` frame
     - **`132..137` (`PoseLandmarker` bahu + jarak antar-tangan):** `sh_dy` (naik-turun bahu), `sh_nose_dy` (jarak bahu ke hidung), `sh_tilt` (kemiringan bahu), `hand_gap_x` (rentangan horizontal kedua pergelangan dibagi lebar bahu), `wr_r_rel_sh_y` & `wr_l_rel_sh_y` (tinggi pergelangan relatif garis bahu).
   - **Arsitektur (`kata/02_train_1dcnn_kata.py`):** `Input(30, 138)` -> `BatchNorm(input_bn)` -> `Conv1D(64, k=3, relu)` -> `BN` -> `MaxPool(2)` -> `Conv1D(128, k=3, relu)` -> `BN` -> `MaxPool(2)` -> `GlobalAvgPool1D` -> `Dense(64, relu)` -> `Dense(19, softmax)`.

---

## 2. Status Implementasi & Sinkronisasi di `talky_app` (Flutter Web)

Semua pembaruan sudah diimplementasikan dan terverifikasi di repo `d:\PROJEK GIT\talky-flutter\talky_app`:

1. **Deteksi Tangan + Pose Bahu Web (`web/talky_hand.js`, `lib/hand_source_web.dart`):**
   - Memuat `HandLandmarker` (`numHands: 2`) dan `PoseLandmarker` (`assets/model/pose_landmarker_lite.task`, stride tiap 2 frame) dengan buffer transfer `multiBuf` sepanjang `135` float (`130` hand data + `5` `poseMeta5`).
2. **Router Mode `Kata | Abjad` + Auto-Switch Instan (`lib/hybrid_router.dart`, `lib/screens/translate_screen.dart`):**
   - Default masuk di **Mode `Kata`** (`DetectionMode.kata`) dengan pipeline `_runDirectKataRealtime` yang **identik 1:1 dengan `kata/04_test_realtime_kata.py`**:
     - Setiap frame tangan langsung masuk FIFO `30` frame (tanpa *motion-gate wipe* saat jeda singkat di dagu).
     - `kataMinFrames = 16`, `kataJendelaSuara = 3`, `kataMinSuara = 3` beruntun identik, `graceHilangMs = 350`.
     - Ambang umum `conf >= 0.75, margin >= 0.25`; guard khusus `APA`/`BAGAIMANA` `conf >= 0.85, margin >= 0.35`.
   - **Auto-Switch Instan ke `Abjad`:** Saat tangan berhenti (`rawStep <= 0.014`) membentuk pose Abjad BISINDO valid (`conf >= 0.85`, lolos `AbjadOodBounds` + Hand-Count Gate) selama `2` frame, atau mulai menggambar `J`/`R`, mode otomatis pindah ke `DetectionMode.abjad`.
   - **Isolasi Penuh Mode `Abjad`:** Selama di Mode `Abjad`, pipeline Kata dimatikan total sehingga pengejaan huruf beruntun bebas tabrakan. Pengguna cukup tap pill **`Kata`** di bawah kamera (dengan *grace period* `900 ms`) untuk kembali ke deteksi Kata. Kedua mode tetap menulis ke **1 kotak teks kalimat yang sama** (`SmartTextComposer`).
3. **Verifikasi Otomatis Terbaru (`14 Des 2026`):**
   - `flutter test`: **`+29: All tests passed!`**

---

## 3. Catatan & Rencana Tahap Berikutnya

1. **Penguatan Data `SELAMAT` (`sheva`):** Pada data `sheva` saat ini, sampel `SELAMAT` baru `8` klip dan arah geraknya masih sangat dekat dengan `TERIMA_KASIH` (`sheva 8`). Menambah ~20–25 klip `Selamat (sheva)` (dorong lurus mendatar dari dagu) akan menghilangkan sisa kebingungan `SELAMAT`↔`TERIMA_KASIH` pada `sheva`.
2. **Dukungan Android Native:** Tambah `<uses-permission android:name="android.permission.CAMERA"/>` di `android/app/src/main/AndroidManifest.xml`, implementasikan `HandSource` native Android menggantikan `hand_source_stub.dart`, dan jalankan `talky_mlp.tflite` & `talky_kata_1dcnn.tflite` via `tflite_flutter`.

---

## 4. Batasan Wajib (Guardrails)

- **JANGAN** mengubah rumus matematika `normalize()` (`63` fitur per tangan) di `talky_common.py` maupun `lib/sibi_normalizer.dart`.
- **JANGAN** mengubah bobot/isi `assets/model/model_weights.json`, `assets/model/kata_weights.json`, atau urutan label `assets/model/labels.txt` dan `assets/model/labels_kata.txt` secara manual (selalu ekspor dari hasil training).
- Setiap perubahan pada `lib/` wajib diverifikasi dengan `flutter analyze` dan `flutter test`.
