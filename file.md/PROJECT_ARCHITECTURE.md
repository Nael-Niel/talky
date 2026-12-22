# 📘 TALKY: Real-Time Sign Language Recognition Engine (Bahasa Isyarat ke Teks)
> **Spesifikasi Arsitektur Sistem, Rekayasa Pipeline ML, dan Desain Mobile Deployment**
> *Judul TA: Rancang Bangun Aplikasi Bahasa Isyarat ke Teks Menggunakan Algoritma 1D-CNN dan MLP*
> *Author: Tim Pengembang TALKY (Nathaniel Andyno Gunawan & Sheva Padhista Putri Sanny)*
> *Versi Dokumen: 3.0 (Pembaruan 14 Desember 2026: Abjad BISINDO 24 Kelas [1, 126] + J/R Heuristik, Kata 19 Kelas [1, 30, 138] + PoseLandmarker Bahu, & Mode Kata|Abjad Flutter)*
> *Status: Production-Ready Architectural Blueprint*

---

## 1. Pendahuluan & Batasan Masalah

Proyek **TALKY** adalah sistem penerjemah Bahasa Isyarat ke teks secara *real-time* berbasis perangkat bergerak (*mobile edge-computing*). Sistem dirancang agar dapat berjalan secara mandiri (*offline-first*) langsung di CPU smartphone tanpa memerlukan server eksternal, meminimalkan latensi, dan menjaga privasi pengguna.

### 1.1 Batasan Masalah Penelitian

1. **Modul Ejaan Alfabet (Fingerspelling - Fase 1):**
   * **24 Huruf Statis BISINDO (`A–I, K–Q, S–Z`, 2 Tangan):** Sesuai validasi narasumber tunarungu agar konsisten **BISINDO semua** (selaras dengan modul Kata), abjad menggunakan arsitektur **Multilayer Perceptron (MLP)** dengan vektor fitur **$1 \times 126$** (`63` koordinat tangan kanan + `63` koordinat tangan kiri; slot kosong di-pad nol) yang dilatih **100% dari rekaman BISINDO murni tim** (`data/dataset_bisindo_rekam.csv`, `13.802` baris dari 6 orang) dan dilindungi *Hand-Count Gate* serta *OOD Distance Gate* (`abjad_bounds.npz`).
   * **Modul Dinamis `J`/`R` (Heuristik):** Huruf **`J`** (ayunan kelingking) dan **`R`** (jentikan jari tengah) ditangani secara heuristik oleh `gerak_jz.py` / `jz_detector.dart` (`enabledLetters = {'J', 'R'}`), sedangkan **`Z`** BISINDO berupa pose statis sehingga ditangani langsung oleh `talky_mlp`.
2. **Modul Kata Sapaan Dasar (Dynamic Gestures - Fase 2):**
   * Mengklasifikasikan ungkapan kata sapaan dan komunikasi dasar berbasis waktu (**19 kelas aktif**: `APA`, `BAGAIMANA`, `BERANGKAT`, `DENGAR`, `DI_MANA`, `HALO`, `KAPAN`, `MAAF`, `MALAM`, `MENGAPA`, `PAGI`, `SAYA`, `SELAMAT`, `SIANG`, `SIAPA`, `SORE`, `TEMAN`, `TERIMA_KASIH`, `TULI` pada `labels_kata.txt`).
   * Gerakan mencakup gestur yang lazim digunakan dalam sapaan & tanya dasar baik **1 tangan maupun 2 tangan**.
   * Memproses sekuens deret koordinat **30 frame $\times$ 138 fitur** (`126` bentuk jari 2 tangan + `6` fitur gerak global `dx, dy, dscale` per tangan + **`6` fitur `PoseLandmarker` bahu & rentangan antar-tangan**) menggunakan arsitektur **1D-CNN (Temporal Convolution)** dengan `BatchNormalization(input_bn)` di atas koordinat MediaPipe, **bukan 2D-CNN berbasis citra piksel/video mentah**.
3. **Hardware Target:** Perangkat Android kelas menengah ke bawah (*mid-to-low end*) dengan batasan komputasi memori dan daya baterai, dibangun menggunakan kerangka kerja **Flutter (Dart)** dan `tflite_flutter`.

---

## 2. Diagram Alur Sistem (System Architecture)

Pipeline pemrosesan data dirancang modular dan deterministik untuk menghindari *bottleneck* performa di runtime mobile:

```text
+-----------------------------------+
|        Kamera HP (30 FPS)         |
+-----------------------------------+
                  │ (Flip Cermin Kamera Depan)
                  ▼
+-----------------------------------+
|   MediaPipe Hands (2T) + PoseLite   |
| (21 Titik 3D/Tangan + Bahu/Hidung)  |
+-----------------------------------+
                  │
                  ▼
+-----------------------------------+
|  Mode Kata | Abjad (+Auto-Switch) |
+-----------------------------------+
                  │
        +---------┴-----------------------+
        │ [Mode Abjad / Auto-Switch]      │ [Mode Kata (Default, 1:1 Python)]
        ▼                                 ▼
+-----------------------+         +-----------------------+
| Normalisasi 1x126     |         | Ring Buffer (30x138)  |
+-----------------------+         +-----------------------+
        │                                 │
        ├──► 24 Huruf Statis (A-I,K-Q,S-Z)▼
        │    └─► [MLP Engine + OOD Gate]  +-----------------------+
        │        (+ Hold-to-Type)         | 1D-CNN Temporal Eng.  |
        └──► Huruf Dinamis (J, R)         | (19 Kelas Sapaan)     |
             └─► [Trajectory/Flick]       +-----------------------+
                        │                         │
                        ▼                         ▼
+─────────────────────────────────────────────────────────+
| Stabilisasi Output & Smart Spacing (Anti-Salah-Tembak)  |
| - Warm-up (~300ms), Voting (4/5), Margin top1-top2      |
| - Hold-to-Type 650-800ms (Abjad) & Buffer Isolation     |
+─────────────────────────────────────────────────────────+
                            │
                            ▼
+---------------------------------------------------------+
|    UI Rendering + Smart Text Composer ("SAYA NATHAN")   |
+---------------------------------------------------------+
```

---

## 3. Matematika & Algoritma Normalisasi Data

Guna menjamin model invarian terhadap jarak tangan ke kamera (*scale invariance*) dan posisi tangan di layar (*translation invariance*), setiap frame koordinat wajib melalui tahapan normalisasi kanonikal berikut sebelum diumpankan ke model:

### 3.1 Translasi (Origin Invariance)
Memindahkan titik acuan (origin $(0,0,0)$) ke titik pergelangan tangan (Wrist Landmark $P_0$):
$$P'_i = P_i - P_0, \quad \forall i \in \{0, 1, 2, \dots, 20\}$$
Di mana $P_i = [x_i, y_i, z_i]^T$.

### 3.2 Penskalaan (Scale Invariance)
Menghitung jarak Euclidean maksimum dari titik origin ke titik landmark terjauh:
$$d_{\max} = \max_{i=0}^{20} \left( \sqrt{(x'_i)^2 + (y'_i)^2 + (z'_i)^2} \right)$$

Lalu menormalkan seluruh koordinat:
$$P_{\text{final}, i} = \frac{P'_i}{d_{\max}}, \quad \forall i \in \{0, 1, 2, \dots, 20\}$$

### 3.3 Perataan Vektor (Flattening)
Hasil akhir di-flatten menjadi vektor 1D berukuran $63$ elemen float:
$$\mathbf{V} = [x_0, y_0, z_0, x_1, y_1, z_1, \dots, x_{20}, y_{20}, z_{20}]$$

---

## 4. Rincian Arsitektur Model Machine Learning

### 4.1 Modul Ejaan Abjad BISINDO: Multi-Layer Perceptron (MLP)
* **Tujuan**: Klasifikasi instan bentuk tangan (`1` atau `2` tangan) untuk **26 huruf BISINDO (`A–Z`)** (`abjad/02_train_mlp_bisindo.py`).
* **Input Dimension**: Matriks $(1, 126)$ bertipe float32 (`normalize_two_hands()` dari `talky_common.py`).
* **Output**: 26 probabilitas kelas `A–Z` (Softmax).
* **Struktur Layer**:
  ```python
  model = Sequential([
      Input(shape=(126,)),
      Dense(256, activation='relu'),
      Dropout(0.3),
      Dense(128, activation='relu'),
      Dropout(0.20),
      Dense(24, activation='softmax')
  ])
  ```
* **Karakteristik & Status (`11–14 Des 2026` — BISINDO Murni `24` Kelas + `J/R` Heuristik)**:
  * Dilatih pada `data/dataset_bisindo_rekam.csv` (`13.802` baris dari 6 orang: `hafiid`, `lawan`, `zidna`, `ahmad`, `nathan`, `mayang`), menyisihkan `J` & `R` ke heuristik. Akurasi *unseen person* `lawan` **`96,72%`**; model final `--mode split` meraih Val Total **`99,96%` (`2.596/2.597`)**.
  * Dilengkapi *Hand-Count Gate* (masking 1-tangan vs 2-tangan tanpa re-normalisasi Softmax) dan *OOD Distance Gate* (`abjad_bounds.npz`, `9` fitur/tangan dengan batas `[p3, p97]` untuk huruf 1 tangan).
  * Latensi inferensi $< 3\text{ ms}$ di smartphone Android (serta didukung runner pure Dart `model_weights.json` + `abjad_bounds.json` pada Flutter Web).
  * Ukuran model `.tflite`: **269,96 KB (`276.436` B)** pada `model/talky_mlp.tflite` (input `[1, 126]`, output `[1, 24]`). *(Model SIBI `63` fitur sebelumnya diarsipkan beserta `data/dataset.csv` `14.400` baris.)*

### 4.2 Modul Huruf J & Z: Heuristic Trajectory Analyzer (`gerak_jz.py` & `jz_detector.dart`)
* **Tujuan**: Menghindari galat klasifikasi pada huruf J dan Z yang membutuhkan komponen gerak, serta mempertahankan akurasi tinggi model MLP pada 24 huruf statis tanpa merusak fitur huruf I dan D.
* **Mekanisme & Formulasi Matematis**:
  1. **Validasi Pose Jari**:
     * $d_{\text{tip}} > 1.1 \times d_{\text{pip}}$ relatif terhadap pergelangan tangan.
     * Huruf J: Kelingking aktif (Landmark 20), telunjuk-tengah-manis mengepal.
     * Huruf Z: Telunjuk aktif (Landmark 8), tengah-manis-kelingking mengepal.
  2. **Buffer Spasio-Temporal**:
     * Melacak posisi $(t, x, y)$ dalam jendela waktu $1,5\text{ detik}$, membersihkan buffer jika jeda deteksi $> 0,35\text{ detik}$.
  3. **Interpolasi 4 Titik Ekuidistan & Penskalaan Ukuran Tangan**:
     * Jarak Euclidean dinormalisasi dengan $hand\_size = \|P_0 - P_9\|$.
     * Lintasan diinterpolasi merata menjadi 4 titik kontrol $P_0, P_1, P_2, P_3$ dan 3 vektor pergeseran segmen: $\Delta P_0, \Delta P_1, \Delta P_2$.
  4. **Aturan Keputusan Heuristik**:
     * **Huruf J**: Panjang lintasan $\ge 1.2 \times hand\_size$, pergeseran vertikal $(y_3 - y_0) > 0.5 \times hand\_size$, segmen awal ke bawah $\Delta y_0 > 0.3 \times hand\_size$, dan segmen akhir melengkung ke kiri/kait $\Delta x_2 < -0.3 \times hand\_size$.
     * **Huruf Z**: Panjang lintasan $\ge 2.0 \times hand\_size$, dan memenuhi sekuens 3 segmen: $\Delta x_0 > 0.3 \times hand\_size$ (kanan), $\Delta x_1 < -0.3 \times hand\_size$ dan $\Delta y_1 > 0.15 \times hand\_size$ (diagonal kiri-bawah), serta $\Delta x_2 > 0.3 \times hand\_size$ (kanan).
  5. **Anti-Spam Cooldown**:
     * Interval jeda $1,5\text{ detik}$ setelah deteksi sukses.
* **Integrasi Flutter**: Diimplementasikan murni di Dart (`jz_detector.dart`) dan digabungkan di kelas `SibiPipeline` sebelum memicu inferensi model TFLite MLP.

### 4.3 Modul Kata Sapaan Dasar: 1D-CNN (Temporal Convolutional Network - Fase 2)
* **Tujuan**: Memahami pola gestur dinamis kata sapaan dasar (**19 kelas aktif**: `APA` s.d. `TULI` termasuk `SELAMAT` & `BAGAIMANA` baru) dalam rentang waktu.
* **Input Dimension**: Matriks sekuens $(30, 138)$ (`30` frame berturut-turut $\times$ `138` fitur: slot `0..62` tangan kanan + slot `63..125` tangan kiri + `126..131` trajektori relatif `(dx, dy, dscale)` per slot tangan + **`132..137` fitur `PoseLandmarker` bahu & jarak antar-tangan** `sh_dy, sh_nose_dy, sh_tilt, hand_gap_x, wr_r_rel_sh_y, wr_l_rel_sh_y`).
* **Mengapa 1D-CNN, bukan 2D-CNN?**
  1. Mengabaikan piksel visual (kebal gangguan latar belakang, warna kulit, dan pencahayaan).
  2. Kernel konvolusi 1D meluncur sepanjang sumbu waktu (*time-step*), menangkap pola akselerasi, orientasi, rentangan tangan, dan angkatan bahu.
  3. Sangat hemat daya baterai smartphone.
* **Topologi Model (`kata/02_train_1dcnn_kata.py`)**:
  ```python
  model = Sequential([
      Input(shape=(30, 138), name="sequence_input"),
      BatchNormalization(name="input_bn"),
      Conv1D(filters=64, kernel_size=3, padding='same', activation='relu'),
      BatchNormalization(),
      MaxPooling1D(pool_size=2),
      Dropout(0.2),
      Conv1D(filters=128, kernel_size=3, padding='same', activation='relu'),
      BatchNormalization(),
      MaxPooling1D(pool_size=2),
      Dropout(0.3),
      GlobalAveragePooling1D(),
      Dense(64, activation='relu'),
      Dropout(0.3),
      Dense(19, activation='softmax', name="prediction")
  ])
  ```
* **Ukuran Model `.tflite` & Runner Web (`14 Des 2026`)**: `model/talky_kata_1dcnn.tflite` berukuran **249,46 KB (`255.448` B)** (selisih `0,00000013` dengan Keras; dataset **`1.347` sampel** `19` kelas dari `9` perekam; akurasi uji **`99,26%` (`268/270`)**), dan di Flutter Web (`Chrome`) dijalankan pure Dart menggunakan `KataClassifier` + `kata_weights.json` (`641.495` B) bersama `pose_landmarker_lite.task`.
* **Justifikasi Empiris (`benchmark_*_9alg.ipynb`, Pembaruan 7 Des 2026)**:
  * Pada benchmark 9 algoritma Abjad (`6-Fold LOSO`, 100% dataset sendiri `14.400` baris): tanpa augmentasi, `SVM` mencapai `88,10%` (`1,5 MB` non-TFLite) dan `MLP` `85,00%` (`0,008 ms`, `72,55 KB`); saat keduanya diberi **Augmentasi Rotasi**, **`MLP + Augmentasi`** naik ke **`89,78%`** (`Macro F1 = 0,8975`, tetap **`72,55 KB` Native TFLite** & **`0,008 ms`**), nyaris imbang dengan `SVM + Augmentasi` (`89,83%`, `Macro F1 = 0,8974`) yang ukurannya membengkak menjadi **`2.843,94 KB` (~39x lebih besar)** dan **`1,173 ms` (~147x lebih lambat)** serta tidak mendukung TFLite native.
  * Pada benchmark 9 algoritma Kata (`19` kelas, `1.175` sampel `[30, 132]`): **`1D-CNN`** meraih **`97,87%`** (`Macro F1 = 0,9801`, **`0,15 ms`**, **`242,77 KB` Native TFLite**), membuktikan keunggulan arsitektur konvolusi temporal di atas **`MLP Flatten 3960` yang turun ke peringkat terakhir `96,17%` (`4.101,29 KB`)** saat variasi fase gerak `HALO` & `MALAM` bertambah, serta mengungguli `GRU`/`LSTM`/`BiLSTM`/`CNN-LSTM` (`94–170 ms` & butuh Flex Ops) maupun `Random Forest`/`SVM` (`15–70 MB` Non-TFLite). *(Sementara `Transformer` `98,72%` tidak memiliki runner layer attention di `KataClassifier` Dart. Model piksel/video RGB seperti `MobileNetV2/V3`, `YOLOv8`, dan `MViTv2` tidak menerima vektor koordinat landmark dan diposisikan sebagai pembanding studi literatur Bab 2).*

---

## 5. Strategi Deployment & Rekayasa Performa Mobile (Flutter)

1. **State Management Ring Buffer (FIFO)**:
   Pada Flutter (Dart), streaming frame untuk modul ucapan sehari-hari dialokasikan dengan kapasitas tetap $30 \times 138$ menggunakan buffer terukur serta loop adaptif non-overlapping + `JSFloat32Array` (`135` float termasuk `poseMeta5`) & `ValueNotifier` pada platform Web guna menghindari lag UI maupun *Garbage Collector (GC Thrashing)*.
2. **Mode `Kata | Abjad` dalam 1 Layar + Auto-Switch Instan ke Abjad**:
   Untuk mendukung kalimat campuran kata dan ejaan nama dalam satu sesi (misal `"SAYA"` [kata] $\rightarrow$ `"N-A-T-H-A-N"` [abjad]) tanpa tabrakan antara transisi huruf dan gerakan kata:
   * **Mode `Kata` (Default — 1:1 dengan `04_test_realtime_kata.py`)**: Setiap frame tangan langsung masuk FIFO `30` frame (`kataMinFrames = 16`, `VOTE_WINDOW = 3` beruntun, `graceHilangMs = 350`, ambang `conf >= 0.75 / margin >= 0.25`, dan guard ketat `0.85 / 0.35` untuk `APA`/`BAGAIMANA`). Begitu tangan berhenti (`rawStep <= 0.014`) membentuk pose Abjad BISINDO valid (`conf >= 0.85`, lolos `AbjadOodBounds`) selama `2` frame atau mulai gerak `J`/`R`, router otomatis berpindah ke **Mode `Abjad`**.
   * **Mode `Abjad` (Isolasi Penuh)**: Pipeline Kata dinonaktifkan 100% sehingga pengejaan huruf beruntun (`24` kelas statis `[1, 126]` + `J/R` heuristik) bebas dari false-trigger Kata. Pengguna cukup tap pill **`Kata`** di bawah kamera (dengan *grace period* `900 ms`) untuk kembali ke deteksi Kata.
   * **Smart Text Composer**: Kedua mode menulis ke satu kotak teks yang sama; hasil Kata otomatis diberi spasi (`"SAYA "`), sedangkan hasil ejaan Abjad dirangkai menyambung (`"NATHAN"`).

---

## 6. Struktur Direktori Repositori TALKY

```text
talky-ml/
├── data/
│   ├── backup_sibi/                       # Arsip dataset SIBI & campuran lama
│   ├── dataset.csv                        # 14.400 baris arsip SIBI 6 orang (tetap utuh untuk benchmark LOSO)
│   └── dataset_bisindo_rekam.csv          # 13.802 baris dataset abjad BISINDO murni tim (6 orang)
├── data_kata/                             # 1.347 sampel sekuens .npy [30, 138] (19 kelas aktif APA..TULI)
├── video_asset/                           # Arsip video rekaman tim (ahmad/, mayang/, nathan/, sheva/)
├── model/
│   ├── talky_mlp.keras                    # Model Keras terlatih abjad BISINDO (Input 126 -> 24 kelas)
│   ├── talky_mlp.tflite                   # Model TFLite abjad BISINDO (269,96 KB / 276.436 B)
│   ├── labels.txt                         # Daftar 24 label kelas huruf BISINDO (70 B; J/R heuristik)
│   ├── abjad_bounds.npz                   # Profil OOD Distance Gate 9D/tangan + prototipe 126D
│   ├── talky_kata_1dcnn.keras             # Model Keras 1D-CNN kata sapaan dasar ([30, 138] + input_bn)
│   ├── talky_kata_1dcnn.tflite            # Model TFLite kata sapaan (249,46 KB / 255.448 B)
│   ├── labels_kata.txt                    # Daftar 19 label kelas kata (APA..TULI)
│   ├── benchmark_abjad_9alg.csv           # Benchmark 9 algoritma abjad (6-Fold LOSO)
│   └── benchmark_kata_9alg.csv            # Benchmark 9 algoritma kata (19 kelas)
├── file.md/
│   ├── PANDUAN_FLUTTER_SHEVA.md           # Panduan implementasi Dart untuk Flutter
│   ├── HANDOFF_ANTIGRAVITY_FLUTTER.md     # Dokumen sinkronisasi ML <-> Antigravity Flutter
│   ├── progres.md                         # Catatan progres teknis & hasil eksperimen
│   ├── projek.md                          # Dokumen acuan tunggal terpadu
│   └── PROJECT_ARCHITECTURE.md            # Dokumen blueprint arsitektur ini
├── abjad/                                 # Modul Abjad (01, 01b, 02_train_mlp_bisindo.py, 03..05, gerak_jz.py)
├── kata/                                  # Modul Kata 2 Tangan + Pose Bahu (01a..05 benchmark)
├── tools/                                 # Skrip check_data, diagnose_data, ekstrak_gambar, hapus_huruf
├── tests/                                 # Pengujian mandiri (test_abjad_bisindo.py, test_dua_tangan.py, test_kata_features.py)
├── hand_landmarker.task                   # Model MediaPipe HandLandmarker
├── pose_landmarker_lite.task              # Model MediaPipe PoseLandmarker Lite (bahu & hidung)
└── talky_common.py                        # normalize (63), normalize_two_hands (126), & build_kata_sequence_features (138)
```

---

## 7. Rujukan Ilmiah (Academic References)

1. Lugaresi, C., et al. (2019). *MediaPipe: A Framework for Building Perception Pipelines*. arXiv preprint arXiv:1906.08172.
2. Sugiantari, dkk. (2025). *Klasifikasi Bahasa Isyarat SIBI Menggunakan Algoritma Multilayer Perceptron dan Ekstraksi Fitur Landmark MediaPipe*.
3. Kindy, G. O., Leonali, G., & Lucky, H. (2025). *Word-Level BISINDO: A Novel Video Indonesian Sign Language Dataset and Baseline Methods*. Procedia Computer Science, 269, 249–258. DOI: `10.1016/j.procs.2025.08.277`.
4. Kementerian Pendidikan dan Kebudayaan RI. *Kamus Sistem Isyarat Bahasa Indonesia (SIBI)*.
