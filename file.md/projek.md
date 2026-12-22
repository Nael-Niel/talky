# 📘 PROJEK TALKY: Konteks & Arsitektur Sistem Terpadu

> **Dokumen Acuan Tunggal (Single Source of Truth) Proyek Tugas Akhir TALKY**
> Mengintegrasikan Konteks Akademik (`PROJECT_CONTEXT.md`), Desain Arsitektur Sistem (`PROJECT_ARCHITECTURE.md`), dan Catatan Status Progres Riil (`progres.md`).
> Terakhir diperbarui: 14 Desember 2026

---

## 1. Identitas Proyek & Konteks Akademik

| Item | Deskripsi |
|---|---|
| **Judul TA** | **TALKY: Aplikasi Mobile Penerjemah Bahasa Isyarat Indonesia (BISINDO) ke Teks Menggunakan MediaPipe, Multilayer Perceptron (MLP), dan 1D-CNN** |
| **Jenjang** | D3 Teknik Informatika, Jurusan Teknik Elektro, Politeknik Negeri Semarang (Polines) |
| **Pelaksana I** | **Nathaniel Andyno Gunawan** (NIM: 3.34.24.3.16) — *Fokus: Machine Learning, Pipeline Data & Deployment TFLite* |
| **Pelaksana II** | **Sheva Padhista Putri Sanny** (NIM: 3.34.24.3.19) — *Fokus: Aplikasi Mobile Flutter, UI/UX & Integrasi Model* |
| **Pembimbing I** | **Dr. Liliek Triyono, S.T., M.Kom.** |
| **Pembimbing II** | **Dr. Sukamto, S.Kom., M.T.** |
| **Jadwal Kerja** | September 2026 s.d. Januari 2027 (Persetujuan Proposal: 22 September 2026) |

### 1.1 Tujuan Proyek
1. Membangun aplikasi mobile yang mampu menerjemahkan bahasa isyarat BISINDO (abjad dan kata sapaan dasar) ke teks secara *real-time* langsung di smartphone (*edge-computing*, tanpa internet).
2. Melatih model MLP untuk mengklasifikasikan 126 koordinat landmark 2 tangan (`normalize_two_hands`) hasil deteksi MediaPipe dengan **target akurasi pengujian $\ge 85\%$**. *(Pada fase awal SIBI 1 tangan `63` fitur, evaluasi memakai 6 orang tim; per 8 Des 2026 sistem diselaraskan ke BISINDO seluruhnya sesuai masukan narasumber tunarungu dengan mempertahankan huruf `C, I, L, O, V`.)*
3. Mengembangkan antarmuka aplikasi mobile (Flutter) yang responsif, stabil, dan lolos uji fungsionalitas (*Black Box Testing*).

### 1.2 Metodologi Pengembangan (Hibrida)
* **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*): Untuk rekayasa kecerdasan buatan (pengumpulan data 5 orang, pra-pemrosesan normalisasi, pelatihan iteratif MLP, evaluasi per huruf, dan ekspor TFLite).
* **Waterfall**: Untuk rekayasa perangkat lunak aplikasi mobile (analisis kebutuhan, perancangan UI, integrasi TFLite ke Flutter, pengujian *black box*, dan penyusunan laporan TA).

---

## 2. Batasan Masalah & Lingkup Sistem

1. **Modul Ejaan Alfabet (Fingerspelling - Fase 1 / Target Utama TA)**:
   * **24 Huruf Statis BISINDO (`A–I, K–Q, S–Z`, 2 Tangan)**: Diproses per *single-frame* menggunakan algoritma **Multilayer Perceptron (MLP)** dengan masukan **$1 \times 126$ fitur** (`normalize_two_hands()`) yang dilatih **100% dari rekaman BISINDO murni tim** (`data/dataset_bisindo_rekam.csv`, `13.802` baris dari 6 orang) serta dilindungi *Hand-Count Gate* dan *OOD Distance Gate* (`abjad_bounds.npz`).
   * **Modul Dinamis `J` dan `R` (`gerak_jz.py` / `jz_detector.dart`)**: Menangani huruf gerak BISINDO **`J`** (ayunan kelingking) dan **`R`** (jentikan jari tengah) secara heuristik, sedangkan **`Z`** BISINDO berupa pose statis sehingga ditangani langsung oleh `talky_mlp`.
2. **Modul Kata Sapaan Dasar (Dynamic Gestures - Fase 2):**
   * Mengklasifikasikan **19 kelas kata sapaan dan komunikasi dasar** (`APA` s.d. `TULI`: *Halo, Selamat, Terima Kasih, Maaf, Saya, Pagi, Siang, Sore, Malam, Apa, Siapa, Kapan, Di Mana, Mengapa, Bagaimana, Teman, Dengar, Berangkat, Tuli*) baik 1 tangan maupun 2 tangan.
   * Memproses sekuens deret koordinat spasio-temporal ($30 \text{ frame} \times 138 \text{ fitur}$: `126` bentuk jari 2 tangan + `6` gerak global `dx, dy, dscale` per tangan + **`6` fitur `PoseLandmarker` bahu & rentangan antar-tangan**) menggunakan arsitektur **1D-CNN (Temporal Convolution)** dengan `BatchNormalization(input_bn)` di atas koordinat MediaPipe, **bukan 2D-CNN berbasis citra piksel** agar tetap ringan di smartphone dan web.
3. **Platform & Hardware Target:**
   * Aplikasi berbasis **Flutter (Dart)** menggunakan package `tflite_flutter` (target Android *offline-first*) serta runner pure Dart (`model_weights.json` & `kata_weights.json`) untuk pengujian **Flutter Web (Chrome)**.
   * Dirancang ringan untuk perangkat Android kelas menengah ke bawah (*mid-to-low end*).
4. **Input & Kendali Teks:**
   * Input berasal dari kamera dengan deteksi hingga **2 tangan** (`num_hands = 2`, kamera depan bercermin).
   * Spasi pemisah antar-kata dan setelah ejaan huruf ditangani otomatis oleh **`SmartTextComposer`** (*smart spacing*, tanpa tombol `Spasi` atau `Salin` manual), sedangkan kendali teks di layar UI Flutter difokuskan pada tombol **Hapus satu karakter (`⌫`)**, **Simpan** (ke Riwayat), dan **Hapus** (bersihkan semua teks).

---

## 3. Diagram Alur Sistem (System Architecture)

```
[Kamera HP (Frame Video)]
           │
           │  (Wajib: Frame di-flip cermin jika kamera depan agar konsisten dengan data latih)
           ▼
[MediaPipe Tasks Vision: hand_landmarker.task (num_hands = 2) + pose_landmarker_lite.task]
           │
           │  Mengekstraksi 21 landmark 3D per tangan + titik bahu & hidung
           ▼
[Router Mode Kata | Abjad (+ Auto-Switch Instan ke Abjad)]
           │  1. Default Mode Kata (1:1 dengan 04_test_realtime_kata.py)
           │  2. Normalisasi 1x126 (Abjad BISINDO) atau sekuens 138 fitur (Kata)
           ▼
     ┌─────┴───────────────────────────────────────────────────────┐
     │                                                             │
     ▼ [Mode Abjad / Auto-Switch Valid]                            ▼ [Mode Kata (Default)]
[Single Frame: (1, 126)]                                      [Ring Buffer FIFO: (30, 138)]
     │                                                             │
     ├───────────► 24 Huruf Statis BISINDO (A-I, K-Q, S-Z)         ▼
     │             └─► [Model MLP (269,96 KB / JSON) + OOD Gate] [Model 1D-CNN (249,46 KB / JSON)]
     │                                                             │
     └───────────► Huruf Dinamis BISINDO (J, R)                    │
                   └─► [Heuristic Trajectory / Flick]              │
     │                                                             │
     └─────────────────────────────┬───────────────────────────────┘
                                   │
                                   ▼
                    [Stabilisasi Output & Isolasi Mode]
                    - Hold-to-Type + OOD Bounds + Hand-Count Gate untuk Abjad
                    - MIN_INFER_FRAMES=16, VOTE_WINDOW=3, & Guard APA/BAGAIMANA
                                   │
                                   ▼
                    [UI Rendering + Smart Text Composer ("SAYA NATHAN")]
```

### Mode `Kata | Abjad` dalam 1 Layar + Auto-Switch Instan
Aplikasi berjalan dalam **1 layar kamera & 1 kotak teks kalimat yang sama** dengan pill cepat **`Kata | Abjad`**:
* **Mode `Kata` (Default — `1D-CNN` `[1, 30, 138]`)**: Menjalankan pipeline 1:1 dengan `kata/04_test_realtime_kata.py` (`kataMinFrames = 16`, `VOTE_WINDOW = 3`, `graceHilangMs = 350`). Begitu tangan berhenti membentuk pose Abjad BISINDO valid (`conf >= 0.85`, lolos `AbjadOodBounds`) selama `2` frame atau mulai gerak `J`/`R`, mode otomatis berpindah ke **Mode `Abjad`**.
* **Mode `Abjad` (`MLP` `[1, 126]` + `J/R`)**: Pipeline Kata dimatikan 100% sehingga pengejaan huruf beruntun (`N-A-T-H-A-N`) bebas tabrakan. Pengguna cukup tap pill **`Kata`** di bawah kamera (dengan *grace period* `900 ms`) untuk kembali ke deteksi Kata.

---

## 4. Formulasi Matematika Normalisasi Data (Canonical Invariance)

Guna menjamin model invarian terhadap jarak tangan ke kamera (*scale invariance*) dan posisi tangan di layar (*translation invariance*), setiap frame 21 landmark wajib melalui tahapan normalisasi matematis berikut:

### 4.1 Translasi (Origin Invariance)
Memindahkan titik acuan (origin $(0,0,0)$) ke titik pergelangan tangan (Wrist Landmark $P_0$):
$$P'_i = P_i - P_0, \quad \forall i \in \{0, 1, 2, \dots, 20\}$$
Di mana $P_i = [x_i, y_i, z_i]^T$.

### 4.2 Penskalaan (Scale Invariance)
Menghitung jarak Euclidean maksimum dari pergelangan tangan ke landmark terjauh:
$$d_{\max} = \max_{i=0}^{20} \left( \sqrt{(x'_i)^2 + (y'_i)^2 + (z'_i)^2} \right)$$

Jika $d_{\max} < 10^{-6}$ (tangan tidak valid / terlalu kecil), sampel diabaikan. Jika valid, seluruh koordinat diskalakan:
$$P_{\text{final}, i} = \frac{P'_i}{d_{\max}}, \quad \forall i \in \{0, 1, 2, \dots, 20\}$$

### 4.3 Perataan Vektor (Flattening)
Hasil akhir diratakan menjadi vektor 1D berukuran tepat **63 elemen float**:
$$\mathbf{V} = [x_0, y_0, z_0, x_1, y_1, z_1, \dots, x_{20}, y_{20}, z_{20}]$$

> [!IMPORTANT]
> **ATURAN KERAS:** Logika matematis ini harus **identik 100%** di Python (`talky_common.py`), notebook training (`02_train_mlp.ipynb`), skrip ekspor (`03_export_tflite.py`), dan implementasi Dart di Flutter (`PANDUAN_FLUTTER_SHEVA.md`).

### 4.4 Formulasi Matematika Evaluasi Model (Metrik Uji Bab 3 & Bab 4)

Guna menguji performa klasifikasi 26 kelas huruf BISINDO ($K = 26$; atau $K = 24$ pada fase awal SIBI), digunakan formulasi metrik evaluasi standar berbasis matriks konfusi (*Confusion Matrix*):

1. **Akurasi Global (Accuracy)**:
   Perbandingan antara jumlah total sampel yang ditebak secara benar terhadap seluruh total sampel data uji ($N$):
   $$\text{Accuracy} = \frac{\sum_{k=1}^K TP_k}{N} = \frac{\text{Jumlah Sampel Benar Terklasifikasi}}{\text{Total Seluruh Sampel Uji}}$$

2. **Presisi per Huruf (Precision)**:
   Rasio ketepatan saat model memprediksi suatu huruf kelas $k$ (dari semua sampel yang ditebak sebagai huruf $k$, berapa yang benar):
   $$\text{Precision}_k = \frac{TP_k}{TP_k + FP_k}$$

3. **Recall / Sensitivitas per Huruf (Recall)**:
   Kemampuan model menjaring huruf kelas $k$ dari seluruh kenyataan huruf $k$ yang ada (dari semua huruf $k$ asli, berapa yang berhasil dikenali):
   $$\text{Recall}_k = \frac{TP_k}{TP_k + FN_k}$$

4. **F1-Score per Huruf**:
   Rata-rata harmonik antara presisi dan recall untuk mengukur keseimbangan deteksi kelas $k$:
   $$\text{F1-Score}_k = 2 \times \frac{\text{Precision}_k \times \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$

5. **Rata-Rata Makro (Macro Average F1)**:
   Rata-rata tidak berbobot dari seluruh nilai F1 kelas huruf (mengevaluasi keadilan performa model di seluruh 24 huruf tanpa bias):
   $$\text{Macro F1} = \frac{1}{K} \sum_{k=1}^K \text{F1-Score}_k$$

---

## 5. Rincian Arsitektur Model Machine Learning

### 5.1 Modul Ejaan Abjad: Multilayer Perceptron (MLP — BISINDO 26 Kelas)
* **Tujuan**: Klasifikasi instan bentuk tangan (`1` atau `2` tangan) untuk **26 huruf BISINDO (`A–Z`)** (`abjad/02_train_mlp_bisindo.py`).
* **Input Tensor**: `[1, 126]` bertipe `float32` (`normalize_two_hands()` dari `talky_common.py`).
* **Output Tensor**: `[1, 26]` bertipe `float32` (probabilitas softmax tiap kelas huruf `A–Z`).
* **Topologi Jaringan** (`68.762` parameter):
  ```
  Input(shape=(126,))
    │
  Dense(256, activation='relu')
    │
  Dropout(0.3)
    │
  Dense(128, activation='relu')
    │
  Dropout(0.20)
    │
  Dense(24, activation='softmax')
  ```
* **Status Deployment (`11–14 Des 2026`)**: **SUDAH SELESAI DIEKSPOR & TERSINKRON KE FLUTTER**. Dilatih **100% dari data BISINDO murni tim** `data/dataset_bisindo_rekam.csv` (`13.802` baris dari 6 orang: `hafiid`, `lawan`, `zidna`, `ahmad`, `nathan`, `mayang`), menyisihkan `J` & `R` ke heuristik (`gerak_jz.py`). Hasil evaluasi: *unseen person* `lawan` **`96,72%`**; model final `--mode split` meraih **Val Total `99,96%` (`2.596/2.597`)**. Berkas `model/talky_mlp.tflite` berukuran **269,96 KB (`276.436` B)** (`model/labels.txt` `70` B, `24` kelas `A–I, K–Q, S–Z`) + `model/abjad_bounds.npz` (*OOD Distance Gate* `9` fitur/tangan). *(Model & eksperimen SIBI `63` fitur 6 orang `14.400` baris tetap didokumentasikan pada Bab 6 sebagai arsip Fase 1 dan benchmark LOSO).*

### 5.2 Modul Huruf Dinamis J & R: Heuristic Trajectory & Flick Analyzer (`gerak_jz.py` & `jz_detector.dart`)
* **Tujuan**: Mendeteksi huruf dinamis BISINDO **`J`** (ayunan kelingking membentuk kait) dan **`R`** (jentikan jari tengah menjauhi jempol) tanpa membebani model MLP, serta mencegah tabrakan fitur (*feature collision*) antara pose awal `J` dengan `I`. *(Huruf **`Z`** pada BISINDO berupa pose statis sehingga ditangani langsung oleh `talky_mlp.tflite`.)*
* **Mengapa Tidak Membutuhkan Training / Dataset Latih?**:
  Modul ini beroperasi secara *rule-based / deterministic heuristic geometry* — mengukur langsung vektor perpindahan ujung jari terhadap waktu dan ukuran tangan tanpa memerlukan pembobotan *neural network*.
* **Mekanisme Algoritma**:
  1. **Huruf `J` (Ayunan Kelingking):**
     * Validasi pose awal: hanya jari kelingking (Landmark 20) yang tegak ($d_{\text{tip}} > 1.1 \times d_{\text{pip}}$), jari telunjuk–tengah–manis mengepal.
     * Melacak lintasan $(t, x, y)$ dalam jendela $1,5\text{ detik}$ (reset jika jeda $> 0,35\text{ detik}$), di-resample menjadi 4 titik ekuidistan $P_0..P_3$ dan dinormalisasi dengan $hand\_size = \|P_0 - P_9\|$:
       $$\frac{L}{hand\_size} \ge 1.2, \quad \frac{y_3 - y_0}{hand\_size} > 0.5, \quad \frac{\Delta y_0}{hand\_size} > 0.3, \quad \frac{\Delta x_2}{hand\_size} < -0.3$$
  2. **Huruf `R` (Jentikan Jari Tengah BISINDO):**
     * Validasi pose: jari telunjuk lurus, manis & kelingking terlipat, lalu jari tengah (Landmark 12) dimulai menempel dekat jempol (Landmark 4, $d_{4,12} \le 0.42 \times hand\_size$) dan menjentik lurus ke atas menjauhi jempol (lompatan $\ge 0.30 \times hand\_size$).
  3. **Stabilisasi Cooldown**:
     * Interval jeda $1,5\text{ detik}$ (`cooldownSec = 1.5`) setelah `J` atau `R` terpicu agar tidak terjadi deteksi ganda (*anti-spam*).
* **Implementasi Sistem**:
  * **Python (Prototyping & Laptop)**: `abjad/gerak_jz.py` dengan `JZDetector(letters=("J", "R"))`, diuji pada `tests/test_abjad_bisindo.py` (`6/6` orang terdeteksi, `0` false trigger pada `U/Z/L/O`).
  * **Flutter (Mobile & Web)**: Di-porting 100% ke Dart di `lib/jz_detector.dart` (`enabledLetters: const {'J', 'R'}`) dan digabungkan di `SibiPipeline` & `HybridTranslationRouter`.

### 5.3 Modul Kata Sapaan Dasar: 1D-CNN Temporal (19 Kelas, 2 Tangan + Pose Bahu — Fase 2)
* **Tujuan**: Memahami pola gestur dinamis kata sapaan dasar (`19` kelas aktif `APA` s.d. `TULI` termasuk `SELAMAT` & `BAGAIMANA` baru) dalam rentang waktu tertentu.
* **Input Tensor**: Matriks sekuens `(30, 138)` (`30` frame berurutan $\times$ `138` fitur: `0..62` tangan kanan, `63..125` tangan kiri, `126..131` gerak global `(dx, dy, dscale)` per tangan, dan **`132..137` fitur `PoseLandmarker` bahu & rentangan antar-tangan** `sh_dy, sh_nose_dy, sh_tilt, hand_gap_x, wr_r_rel_sh_y, wr_l_rel_sh_y`).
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
* **Ukuran & Akurasi Aktual (`14 Des 2026`)**: `model/talky_kata_1dcnn.tflite` berukuran **249,46 KB (`255.448` B)** (selisih Keras vs TFLite `0.00000013`), dilatih pada **`1.347` sampel** (`19` kelas, `9` perekam termasuk `Selamat (nathan)` & `BAGAIMANA` baru `nathan`/`sheva`) dengan akurasi uji **`99,26%` (`268/270`)** (`BAGAIMANA 9/9`, `KAPAN 16/16`, `APA 22/23`, `SELAMAT 15/16`).

---

## 6. Kondisi Dataset & Hasil Eksperimen Riil

Semua angka laporan berasal dari eksperimen nyata di repositori:

### 6.0 Dataset Aktif BISINDO (Model Final Aplikasi — `14 Des 2026`)
1. **Abjad BISINDO 2 Tangan (`data/dataset_bisindo_rekam.csv` — `13.802` baris, 6 orang):**
   * **Perekam:** `hafiid` (`2.501`), `lawan` (`2.500`), `mayang` (`2.500`), `zidna` (`2.401`), `ahmad` (`2.000`), `nathan` (`1.900`).
   * **Hasil MLP `24` kelas statis (`J/R` heuristik):** evaluasi *unseen person* `lawan` mencapai **`96,72%`**; model final `--mode split` mencapai Val Total **`99,96%` (`2.596/2.597`)** dengan *Hand-Count Gate* & *OOD Distance Gate* (`abjad_bounds.npz`).
2. **Kata Sapaan BISINDO (`data_kata/` — `1.347` klip `.npy` `[30, 138]`, `19` kelas, `9` perekam):**
   * **Sumber:** WL-BISINDO `archive.zip` (`800` klip dari `signer0..4`) + rekaman video mandiri tim (`547` klip: `nathan 206`, `ahmad 133`, `mayang 122`, `sheva 86`).
   * **Hasil 1D-CNN (`[1, 30, 138]` + `input_bn`):** Akurasi Uji **`99,26%` (`268/270`)** (`BAGAIMANA 9/9`, `KAPAN 16/16`, `APA 22/23`, `SELAMAT 15/16`).

### 6.1 Arsip Dataset Fase Awal SIBI (`data/dataset.csv` — Khusus Benchmark LOSO Bab 4)
* **Total Sampel**: **14.400 baris data** (24 huruf $\times$ 100 sampel $\times$ 6 orang perekam).
* **Perekam**: `sheva` (2.400), `nathan` (2.400), `hafiid` (2.400), `zidna` (2.400), `mayang` (2.400), `ahmad` (2.400).
* **Kualitas Data**: 66 kolom valid, 0 nilai hilang (NaN), skala maksimum $1.000$, 0% duplikat, dan keterpisahan KNN 5-fold internal mencapai **98,1% - 99,5%**.

### 6.2 Hasil Evaluasi MLP Mode `per_orang` (`abjad/02_train_mlp.ipynb`)

Pemisahan data dilakukan secara ketat berbasis subjek (*Leave-One-Person-Out / Cross-Subject Split*) tanpa ada kebocoran data (*data leakage*):
* **Skema Split 6 Orang (Total 14.400 Sampel)**:
  * **Train Pool (5 Orang Rekaman Sendiri + Dataset Luar + Augmentasi = 42.582 Sampel)**: `ahmad` + `hafiid` + `mayang` + `nathan` + `sheva` + `Combine_SIBI` + `sibi_1`.
  * **Validasi (Stratified 10% dari Rekaman Sendiri = 1.200 Sampel)**: Mencapai **Val Acc 99,67% (loss 0.0130)**.
  * **Test (20% / 2.400 Sampel)**: `zidna` (Orang baru / *unseen subject* murni) $\rightarrow$ Mencapai **Test Acc 78,92% (puncak konfigurasi 6 di 79,83%)**, **Macro Precision 81%**, **Macro F1 0,79**.

---

#### 6.2.1 Pembuktian & Cara Menghitung Akurasi Validasi Sheva (85,87%)
Akurasi validasi diperoleh dari pengujian model terhadap seluruh **2.400 baris data milik Sheva** yang belum pernah dilihat bobot model:
* **Formulasi Perhitungan Matematis**:
  $$\text{Akurasi Validasi (Sheva)} = \frac{\sum_{i=1}^{N_{\text{val}}} \mathbb{I}(\hat{y}_i = y_i)}{N_{\text{val}}} = \frac{2.061}{2.400} = 0,85875 \rightarrow \mathbf{85,87\%}$$
  * Di mana $N_{\text{val}} = 2.400$ sampel (24 huruf $\times$ 100 sampel).
  * $\hat{y}_i$ adalah tebakan model untuk sampel ke-$i$, dan $y_i$ adalah label kunci jawaban asli milik Sheva.
  * Model berhasil menebak benar sebanyak **2.061 sampel**, dan hanya salah sebanyak 339 sampel.
* **Letak Bukti Riil di Repositori**:
  1. Notebook `02_train_mlp.ipynb` pada output **Bagian 4 (Pencarian Hyperparameter)**:
     `[5/7] {'n1': 128, 'n2': 64, 'dropout': 0.5, 'lr': 0.001} -> val 0.8587 | test 0.6908 | epoch 37`
  2. Berkas CSV riwayat **`model/eksperimen.csv`** baris ke-5 (`val_acc: 0.8587`).
* **Analisis Pembanding (Kenaikan terhadap Baseline 4 Orang)**:
  * Pada eksperimen 4 orang terdahulu (Train hanya 2 orang: Nathan + Hafiid = 4.800 sampel), akurasi validasi Sheva adalah **78,87%** (1.893 sampel benar).
  * Ketika Train ditambah 1 orang lagi (`mayang` = total 7.200 sampel), akurasi validasi Sheva melonjak ke **85,87%** (2.061 sampel benar).
  * **Peningkatan murni:** $+7,00\%$ ($+168$ sampel benar tambahan), membuktikan secara ilmiah bahwa bertambahnya variasi tangan di data latih meningkatkan daya generalisasi model terhadap tangan validator.

---

#### 6.2.2 Pembuktian & Cara Menghitung Akurasi Test Orang Baru Zidna (70,42%)
Akurasi test dihitung pada data orang baru yang sepenuhnya independen (`zidna`):
* **Formulasi Perhitungan Matematis**:
  $$\text{Akurasi Test (Zidna)} = \frac{\sum_{i=1}^{N_{\text{test}}} \mathbb{I}(\hat{y}_i = y_i)}{N_{\text{test}}} = \frac{1.690}{2.400} = 0,70416 \rightarrow \mathbf{70,42\%}$$
  * Model berhasil menebak benar **1.690 sampel** dari 2.400 sampel Zidna (pada Konfigurasi no. 7: `n1=128, n2=64, dropout=0.3, lr=0.003`).
* **Analisis Pembanding**:
  * Baseline terdahulu (2 orang di train) menghasilkan akurasi test Zidna sebesar **61,67%** (1.480 sampel benar).
  * Model baru 5 orang menghasilkan akurasi test Zidna sebesar **70,42%** (1.690 sampel benar).
  * **Peningkatan:** $+8,75\%$ ($+210$ sampel benar tambahan).

---

#### 6.2.3 Analisis Kesenjangan Ilmiah (Mengapa Akurasi Sheva 85,87% vs Zidna 70,42%?)
Perbedaan akurasi antara Sheva ($85,87\%$) dan Zidna ($70,42\%$) disebabkan oleh faktor empiris yang sangat jelas untuk dijelaskan saat ujian sidang:
1. **Anomali Kritis Huruf U pada Zidna (Ketiadaan Kontribusi Akurasi)**:
   * Pada data Sheva, huruf U direkam tegak lurus dan berhasil ditebak dengan benar oleh model.
   * Pada data Zidna, **100% sampel huruf U salah total ($F1 = 0.00$, 0/100 benar)** karena tertukar ke K (56 sampel) dan R (44 sampel) akibat jari yang agak condong ke depan atau menyilang.
   * *Dampak Matematis:* Kehilangan 100 poin ini menyunat $\frac{100}{2.400} = 4,17\%$ akurasi Zidna. Jika huruf U diperbaiki (misal 85 benar), akurasi Zidna langsung melonjak ke:
     $$\text{Akurasi}_{\text{revisi}} = \frac{1.690 + 85}{2.400} = \frac{1.775}{2.400} = \mathbf{73,96\% \approx 74\%}$$
2. **Keterbatasan Normalisasi Terhadap Kemiringan Tangan (*Tilt Angle Gap*)**:
   * Fungsi `normalize()` bersifat *scale-invariant* (tahan jarak) dan *translation-invariant* (tahan posisi), tetapi **tidak *rotation-invariant*** (tidak tahan kemiringan sudut putar tangan).
   * Sheva merekam dengan sudut tegak yang sangat konsisten dengan para perekam train.
   * Zidna memiliki sudut kemiringan tangan pada huruf berbentuk lengkung/lingkaran (O, Y, G, M, N) sehingga koordinat 63 fiturnya bergeser dari distribusi data latih.

---

#### 6.2.4 Evolusi Eksperimen (4 Variasi Validator $\rightarrow$ Train 4 Orang + Augmentasi Rotasi)

Untuk membuktikan keandalan dan progresivitas arsitektur MLP secara akademis di Bab 4, sistem diuji secara bertahap:

| Setup | Data Latih (*Train*) | Validator (*Validation*) | Akurasi Validasi | Akurasi Test Orang Baru (`zidna`) | Analisis & Dampak |
|:---:|:---:|:---:|:---:|:---:|---|
| Baseline | Nathan + Hafiid (4.800) | **Sheva** (2.400) | $78,87\%$ | $61,67\%$ | Baseline awal 4 orang |
| A | Nathan + Hafiid + Mayang (7.200) | **Sheva** (2.400) | $85,87\%$ | $70,42\%$ | Huruf U Zidna tertukar K & R ($0\%$) |
| B | Nathan + Sheva + Mayang (7.200) | **Hafiid** (2.400) | $85,83\%$ | $69,50\%$ | Butuh neuron besar (256-128) |
| C | Nathan + Hafiid + Sheva (7.200) | **Mayang** (2.400) | $94,33\%$ | $70,79\%$ | Huruf U Zidna mulai terdeteksi ($21\%$) |
| D | Hafiid + Mayang + Sheva (7.200) | **Nathan** (2.400) | $94,00\%$ | $72,58\%$ | Huruf U bangkit ke $60\%$ |
| E | 4 Orang + Augmentasi Rotasi (25.920) | Stratified 10% (960) | $99,37\%$ | $77,33\%$ | 23/24 huruf F1 $\ge 0,69$; O masih $0,59$ |
| **G (FINAL)** | **5 Orang + `Combine_SIBI` + `sibi_1` + Augmentasi (42.582)** | **Stratified 10% (1.200)** | **$99,67\%$** | **$78,92\%$** *(puncak $79,83\%$)* | **REKOR TERTINGGI! Val Acc 99,67%, Test Acc 78,92% (puncak 79,83%), Macro F1 0,79, Model TFLite 72,52 KB** |

* **Tabel 7 Konfigurasi Hyperparameter pada Setup G (5 Orang + `Combine_SIBI` + `sibi_1` + Augmentasi Roll $\pm 12^\circ$, Yaw $\pm 6^\circ$, Jitter)**:

| no | n1 | n2 | dropout | learning rate | epoch | **val_acc (loss)** | **test_acc (Zidna)** | Keterangan |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **1** | 128 | 64 | 0.3 | 0.0010 | 100 | **0.9967 (0.0130)** | **0.7892** | **TERPILIH VIA VAL (Val 99,67%, Test 78,92%)** |
| 2 | 64 | 32 | 0.3 | 0.0010 | 98 | 0.9858 (0.0419) | 0.7837 | Arsitektur ringkas |
| 3 | 256 | 128 | 0.3 | 0.0010 | 52 | 0.9950 (0.0116) | 0.7954 | Kapasitas besar |
| 4 | 128 | 64 | 0.2 | 0.0010 | 65 | 0.9942 (0.0130) | 0.7979 | Dropout ringan |
| 5 | 128 | 64 | 0.5 | 0.0010 | 100 | 0.9892 (0.0341) | 0.7858 | Regularisasi ketat |
| 6 | 128 | 64 | 0.3 | 0.0005 | 81 | 0.9950 (0.0164) | **0.7983** | **Puncak Test (79,83%)** |
| 7 | 128 | 64 | 0.3 | 0.0030 | 32 | 0.9867 (0.0273) | 0.7925 | Learning rate tinggi |

* **Laporan Klasifikasi Per Huruf pada Test Set Zidna (Model Final — Setup G Konfig 1, Macro Precision $0.81$, Macro F1 $0.79$)**:
  * **Pencapaian Tertinggi pada Orang Baru**: I ($F1 = 0.94$), Q ($F1 = 0.91$, Recall **$100\%$**), Y ($F1 = 0.89$), V ($F1 = 0.86$), A ($F1 = 0.86$, Recall **$98\%$**), F ($F1 = 0.85$, Precision **$99\%$**), W ($F1 = 0.85$), P ($F1 = 0.84$, Recall **$100\%$**), D ($F1 = 0.82$), B ($F1 = 0.80$), X ($F1 = 0.80$, Recall **$100\%$**).
  * **Huruf Kuat ($F1\text{ }0.70 - 0.79$)**: N ($0.78$), C ($0.78$), M ($0.77$), R ($0.76$), K ($0.76$, Recall **$98\%$**), G ($0.74$), H ($0.74$), E ($0.72$), U ($0.72$).
  * **Huruf Sedang ($F1\text{ }0.65 - 0.69$)**: T ($0.69$), L ($0.69$), O ($0.68$), S ($0.65$). **(Tidak ada satu pun huruf di bawah $0.65$!)**
  * **Status Model TFLite**: Diekspor ke `model/talky_mlp.tflite` (**72,52 KB**, `float32`, selisih probabilitas Keras vs TFLite $= 0.00000000$).

### 6.3 Eksperimen & Status Dataset Luar (Khusus Train, Wajib Disitasi di Laporan TA)
1. **Dataset `sibi_1` (Kaggle `alvinbintang/sibi-dataset` — 2.372 baris di `data/dataset_luar_sibi1.csv`)**:
   * Sebelum ada augmentasi rotasi (pada dataset 2–4 orang), penggabungan `sibi_1` belum mendongkrak akurasi karena perbedaan sudut orientasi. Setelah dipadukan dengan 4 orang sendiri + augmentasi rotasi + `Combine_SIBI`, `sibi_1` berkontribusi meningkatkan generalisasi multikelas ke $77,96\% - 78,75\%$.
2. **Dataset `Combine_SIBI` (Kaggle M. Lanang Afkaar / Muhammad Rifal — 1.022 baris valid `Left` dari 1.125 foto, $90,8\%$ terbaca di `data/dataset_luar_combinesibi.csv`)**:
   * Terbukti secara empiris menyembuhkan huruf **O** pada data test Zidna dari $F1 = 0,59 \rightarrow 0,77$ (*Recall* $49\% \rightarrow 79\%$).
*(Status akhir Abjad: kedua dataset luar Abjad tersebut kini telah dibersihkan dari repositori; model final Abjad `talky_mlp.keras`/`tflite` dilatih **100% murni dari 6 orang sendiri (`data/dataset.csv` = 14.400 baris)**. Sementara pada modul Kata, dataset eksternal memakai **WL-BISINDO** [Kindy, Leonali, & Lucky, 2025, *Procedia Computer Science* 269, DOI `10.1016/j.procs.2025.08.277`] yang diunduh dari Kaggle + rekaman sendiri tim.)*

### 6.4 Benchmark Perbandingan 9 Algoritma (Abjad 3 Des & Kata 7 Des 2026)

Untuk memvalidasi pemilihan arsitektur secara empiris di Bab 4, dijalankan dua notebook benchmark pada kondisi data dan split identik:

1. **Benchmark Abjad (`abjad/05_benchmark_abjad_9alg.ipynb`, `6-Fold LOSO` 100% 6 orang sendiri `14.400` baris -> `model/benchmark_abjad_9alg.csv`):**
   * `SVM (RBF)`: `88,10%` (`0,312 ms`, `1.526,84 KB` non-TFLite) | **`MLP (Talky)`**: `85,00%` (**`0,008 ms`**, **`72,55 KB` Native TFLite**) | `Logistic Regression`: `84,86%` | `HistGradientBoosting`: `83,75%` (`25,441 ms`) | `Random Forest`: `82,48%` (`32,398 ms`, `33.634,25 KB`) | `KNN`: `81,93%` | `Extra Trees`: `81,38%` (`83.821,05 KB`) | `Decision Tree`: `74,16%` | `Gaussian NB`: `64,76%`.
   * Dengan **Augmentasi Rotasi** pada skema 6-Fold LOSO murni yang sama (Cell 5 `abjad/05_benchmark_abjad_9alg.ipynb`), akurasi **`MLP + Augmentasi`** naik ke **`89,78%` ± `6,34%`** (`Macro F1 = 0,8975`, tetap **`72,55 KB` Native TFLite** & **`0,008 ms`**), sedangkan **`SVM (RBF) + Augmentasi`** mencapai **`89,83%` ± `4,90%`** (`Macro F1 = 0,8974`, selisih hanya `0,05%`), tetapi ukurannya membengkak hampir 2x menjadi **`2.843,94 KB` (~39x lebih besar dari MLP)**, inferensinya melambat ke **`1,173 ms` (~147x lebih lambat)**, serta tidak kompatibel Native TFLite.
2. **Benchmark Kata (`kata/05_benchmark_kata_9alg.ipynb`, `19` kelas `1.175` sampel `[30, 132]` -> `235` uji -> `model/benchmark_kata_9alg.csv`):**
   * `Transformer (Siformer-style)`: `98,72%` (`0,07 ms`, `211,25 KB`, `37,71 s` train) | **`1D-CNN (Talky)`**: **`97,87%`** (`Macro F1 = 0,9801`, **`0,15 ms`**, **`242,77 KB` Native TFLite**, `38,40 s` train — siap di `KataClassifier` Dart) | `Random Forest (Flatten 3960)`: `97,87%` (`15.192,15 KB` non-TFLite, `40,82 ms`) | `CNN-LSTM Hybrid`: `97,87%` (`101,49 ms`, butuh Flex Ops) | `BiLSTM`: `97,87%` (`102,44 ms`, butuh Flex Ops) | `SVM (RBF, Flatten 3960)`: `97,45%` (`70.933,97 KB` non-TFLite, `9,32 ms`) | `LSTM`: `97,45%` (`94,64 ms`, butuh Flex Ops) | `GRU`: `96,60%` (`169,54 ms`, butuh Flex Ops) | `MLP (Flatten 3960)`: `96,17%` (`0,17 ms`, **`4.101,29 KB`**, peringkat terakhir saat variasi fase `HALO` & `MALAM` bertambah).
   * Kesimpulan empiris: **`MLP` (Abjad)** dan **`1D-CNN` (Kata)** tetap paling optimal untuk *deployment* edge/mobile (`Native TFLite`, ukuran ringan, dan inferensi paling cepat). *(Model berbasis piksel/video RGB seperti `MobileNetV2/V3`, `YOLOv8`, dan `MViTv2` tidak dapat menerima fitur koordinat MediaPipe dan ditempatkan pada komparasi literatur Bab 2).*

---

## 7. Integrasi Mobile & Web Flutter (`talky_app`)

Dokumentasi lengkap dan kode sumber Dart tersedia di berkas **[PANDUAN_FLUTTER_SHEVA.md](file:///d:/PROJEK%20GIT/talky-ml/file.md/PANDUAN_FLUTTER_SHEVA.md)** serta sinkronisasi terbaru di **[HANDOFF_ANTIGRAVITY_FLUTTER.md](file:///d:/PROJEK%20GIT/talky-ml/file.md/HANDOFF_ANTIGRAVITY_FLUTTER.md)**.

### 7.1 Berkas yang Diserahkan ke Flutter:
1. `model/talky_mlp.tflite` (**269,96 KB** / `276.436` B, float32, input `[1, 126]`) & `model/labels.txt` (`70` B, `24` huruf statis BISINDO `A–I, K–Q, S–Z`; `J/R` heuristik).
2. `model/talky_kata_1dcnn.tflite` (**249,46 KB** / `255.448` B, float32, input `[1, 30, 138]`) & `model/labels_kata.txt` (`19` kelas kata sapaan dasar `APA` s.d. `TULI`).
3. `hand_landmarker.task` & `pose_landmarker_lite.task` (Model MediaPipe Tasks Vision).
4. Untuk runner **Flutter Web (`Chrome`)**, bobot diekspor ke JSON pure Dart (`model_weights.json`, `abjad_bounds.json`, dan `kata_weights.json` `641.495` B).

### 7.2 Struktur Kode Dart Inti:
* `SibiNormalizer`: Mengimplementasikan `normalize()` (63 fitur Abjad, **tetap tidak berubah**), `normalizeTwoHands()` (`126` fitur), dan `buildKataSequenceFeatures()` (`138` fitur termasuk `6` fitur pose bahu & jarak antar-tangan) identik dengan `talky_common.py`.
* `SibiClassifier` & `KataClassifier`: Inferensi pure Dart di Web (`model_weights.json` + `AbjadOodBounds` / `kata_weights.json` + `inputBn`) dan siap dipasangkan ke `tflite_flutter` pada target Android native.
* `JzDetector`, `SibiPipeline`, & `HybridTranslationRouter`: Deteksi huruf dinamis `J`/`R` serta Mode **`Kata | Abjad`** (Mode `Kata` 1:1 `04_test_realtime_kata.py` + auto-switch instan ke `Abjad` + isolasi Mode `Abjad`).

---

## 8. Status Saat Ini & Roadmap Kerja

- [x] Proposal disetujui (22 September 2026).
- [x] Lingkungan Python 3.11, MediaPipe Tasks, TensorFlow 2.21, OpenCV terkonfigurasi.
- [x] Fungsi normalisasi kanonikal (`normalize`, `normalize_two_hands`, & `build_kata_sequence_features` `138` fitur) terverifikasi di `talky_common.py`.
- [x] Dataset arsip SIBI 6 orang (`14.400` baris di `data/dataset.csv`, tetap utuh) + **Abjad BISINDO Murni `24` Kelas + Heuristik `J/R` (`11 Des 2026`)**: `data/dataset_bisindo_rekam.csv` (`13.802` baris, 6 orang), *unseen* `lawan` **`96,72%`**, Val Total **`99,96%` (`2.596/2.597`)**, `model/talky_mlp.tflite` (**`269,96 KB`** / `276.436` B, input `[1, 126]`) + `abjad_bounds.npz`.
- [x] Skrip inferensi webcam real-time abjad `abjad/04_test_realtime.py` (2 tangan `126` fitur + Hand-Count Gate + OOD Gate + `JZDetector(letters=("J","R"))`) terverifikasi via `tests/test_abjad_bisindo.py`.
- [x] Pipeline Kata Sapaan Dasar 2 Tangan + Pose Bahu (`[30, 138]`, **`1.347` sampel / `19` kelas** dari `9` perekam termasuk `Kapan (nathan)`, `Selamat (nathan)`, & `BAGAIMANA` baru `nathan`/`sheva`, uji **`99,26%`** [`268/270`]) & ekspor `model/talky_kata_1dcnn.tflite` (**`249,46 KB`**) + `kata_weights.json` (`641.495` B).
- [x] Benchmark perbandingan **9 algoritma** untuk Abjad (`abjad/05_benchmark_abjad_9alg.ipynb`) dan Kata (`kata/05_benchmark_kata_9alg.ipynb`) selesai dijalankan untuk pembuktian Bab 4.
- [x] **Sinkronisasi Penuh Web Flutter (`talky_app`, `14 Des 2026`)**: Aset Abjad `24` kelas (`[1, 126]` + `AbjadOodBounds` + `J/R`), aset Kata `19` kelas (`[1, 30, 138]` + `PoseLandmarker` bahu + `inputBn`), Mode **`Kata | Abjad`** 1:1 `04_test_realtime_kata.py` + auto-switch instan ke Abjad, serta verifikasi `flutter test` (**`+29: All tests passed!`**).
- [ ] **Tahap Berikutnya (Android Native & UI Panduan)**: Tambah izin `CAMERA` Android, aktivasi `tflite_flutter` native (`talky_mlp.tflite` + `talky_kata_1dcnn.tflite`), tambah rekaman `Selamat (sheva)` (~20–25 klip), serta lengkapi panduan 19 kata sapaan di `GuideScreen`.
- [ ] **Tahap Akhir**: Uji Coba Lapangan, *Black Box Testing*, Penyusunan Laporan TA, dan Sidang Pendadaran.

---

## 9. Struktur Berkas Repositori

```text
talky-ml/
├── venv/                                # Lingkungan virtual Python (diabaikan Git)
├── data/
│   ├── backup_sibi/                     # Arsip dataset SIBI & campuran lama
│   ├── dataset.csv                      # Dataset arsip SIBI 6 orang (14.400 baris, tetap utuh, .gitignore)
│   └── dataset_bisindo_rekam.csv        # Dataset abjad BISINDO murni tim 6 orang (13.802 baris, .gitignore)
├── data_kata/                           # Dataset sekuens kata sapaan dasar (1.347 sampel .npy [30, 138], 19 kelas aktif + SAMA_SAMA 0)
├── contoh_video_wlbisindo/              # Video acuan kata WL-BISINDO (.mp4)
├── video_asset/                         # Arsip video aset rekaman tim (ahmad/, mayang/, nathan/, sheva/)
├── video_raw/                           # Input video mentah untuk kata/01b_extract_kata_video.py
├── model/                               # Output training & ekspor TFLite
│   ├── talky_mlp.keras                  # Model Keras terlatih abjad BISINDO (Input 126 -> 24 kelas)
│   ├── talky_mlp.tflite                 # Model TFLite abjad BISINDO (269,96 KB / 276.436 B)
│   ├── labels.txt                       # 24 label kelas huruf BISINDO (70 B; J/R heuristik)
│   ├── abjad_bounds.npz                 # Profil OOD Distance Gate 9D/tangan + prototipe 126D
│   ├── talky_kata_1dcnn.keras           # Model Keras 1D-CNN kata sapaan dasar ([30, 138] + input_bn)
│   ├── talky_kata_1dcnn.tflite          # Model TFLite 1D-CNN (249,46 KB / 255.448 B)
│   ├── labels_kata.txt                  # 19 label kelas kata (APA s.d. TULI)
│   ├── eksperimen.csv                   # Riwayat konfigurasi hyperparameter abjad
│   ├── learning_curve.csv               # Riwayat kurva belajar
│   ├── benchmark_abjad_9alg.csv         # Hasil benchmark 9 algoritma abjad (6-Fold LOSO)
│   └── benchmark_kata_9alg.csv          # Hasil benchmark 9 algoritma kata (19 kelas)
├── file.md/                             # Dokumen master acuan & sinkronisasi
│   ├── progres.md                       # Log progres teknis detail & hasil eksperimen
│   ├── projek.md                        # DOKUMEN INI (Konteks & Arsitektur Terpadu)
│   ├── PROJECT_ARCHITECTURE.md          # Spesifikasi arsitektur teknis sistem
│   ├── PANDUAN_FLUTTER_SHEVA.md         # Panduan integrasi mobile Flutter untuk Sheva
│   └── HANDOFF_ANTIGRAVITY_FLUTTER.md   # Sinkronisasi status & checklist Antigravity Flutter
├── hand_landmarker.task                 # Model MediaPipe HandLandmarker
├── pose_landmarker_lite.task            # Model MediaPipe PoseLandmarker Lite (bahu & hidung)
├── talky_common.py                      # normalize (63), normalize_two_hands (126), & build_kata_sequence_features (138)
├── requirements.txt                     # Daftar dependensi library Python
├── CARA_MENJALANKAN.txt                 # Panduan cepat perintah eksekusi setiap modul
├── abjad/                               # MODUL ABJAD BISINDO 2 TANGAN (A-Z) + arsip SIBI
│   ├── 01_collect_data.py
│   ├── 01b_collect_bisindo.py           # Perekam webcam BISINDO 2 tangan (126 fitur)
│   ├── 02_train_mlp.ipynb               # Notebook historis SIBI 6 orang
│   ├── 02_train_mlp_bisindo.py          # Training MLP BISINDO 2 tangan 24 kelas (Input 126)
│   ├── 03_export_tflite.py              # Ekspor Keras -> TFLite otomatis deteksi 63/126 fitur
│   ├── 04_test_realtime.py              # Uji webcam real-time 2 tangan (126 fitur + Hand/OOD Gate + J/R)
│   ├── 05_benchmark_abjad_9alg.ipynb    # Benchmark 9 algoritma (6-Fold LOSO SIBI)
│   ├── gerak_jz.py
│   └── test_gerak_jz.py
├── kata/                                # MODUL UCAPAN SEHARI-HARI (1D-CNN 2 Tangan + Pose Bahu)
│   ├── 01a_collect_kata_webcam.py
│   ├── 01b_extract_kata_video.py
│   ├── 01c_extract_wlbisindo_zip.py
│   ├── 02_train_1dcnn_kata.py
│   ├── 03_export_kata_tflite.py
│   ├── 04_test_realtime_kata.py
│   └── 05_benchmark_kata_9alg.ipynb
├── tools/                               # SKRIP UTILITAS & DIAGNOSTIK
│   ├── check_data.py
│   ├── diagnose_data.py
│   ├── ekstrak_gambar.py
│   ├── hapus_huruf.py
│   └── hapus_huruf_bisindo.py
└── tests/
    ├── test_abjad_bisindo.py            # Unit test Abjad BISINDO 24 kelas + OOD Gate + R-flick
    ├── test_dua_tangan.py               # Pengujian deteksi dua tangan
    └── test_kata_features.py            # Unit test fitur spasio-temporal 138 dimensi + pose bahu
```
