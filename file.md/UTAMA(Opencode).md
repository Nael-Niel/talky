# UTAMA (Opencode) - Catatan Sesi

> Dibuat: 9 Desember 2026
> Tujuan: menyimpan konteks sesi OpenCode agar tetap tersedia setelah tab ditutup
> (karena asisten tidak punya memori antar-sesi).

---

## Ringkasan Proyek

`talky-ml` = pipeline ML penerjemah **BISINDO** ke teks (landmark tangan MediaPipe):

- **Abjad (statis)** -> MLP `[1, 126]` fitur (2 tangan), 26 kelas `A-Z`. Train: `abjad/02_train_mlp_bisindo.py`, dataset: `data/dataset_bisindo.csv`.
- **Kata sapaan (dinamis)** -> 1D-CNN `[30, 132]` (126 bentuk + 6 gerak global). Folder `kata/`, data `.npy` di `data_kata/<LABEL>/`.
- Fungsi bersama: `talky_common.py` (`normalize_two_hands`, `detect_all`, `create_landmarker`, `build_kata_sequence_features`, dll).

### Peta skrip perekaman (collect)
| Skrip | Modul | Alur |
|---|---|---|
| `abjad/01_collect_data.py` | Abjad **SIBI** (arsip, 1 tangan, 63 fitur) | input `person_id` saja, auto-interval, tulis `data/dataset.csv` |
| `kata/01a_collect_kata_webcam.py` | Kata **SIBI/BISINDO** (sekuens 30 frame) | input `person_id` saja, countdown -> rekam 30 frame -> `.npy` |
| `abjad/01b_collect_bisindo.py` | Abjad **BISINDO** (2 tangan, 126 fitur) | (diubah sesi ini) |

---

## Perubahan yang Dilakukan Sesi Ini

**File:** `abjad/01b_collect_bisindo.py`

**Tujuan:** samakan alur input BISINDO dengan skrip collect SIBI (cukup `person_id`),
menghapus 3 prompt tambahan: `File output`, `Label source`, `Split`.

Sebelumnya (interaktif):
```
Masukkan person_id ...
File output [Enter = dataset_bisindo_rekam.csv]:
Label source [Enter = webcam_tim]:
Split (train/val/test) [Enter = train]:
```

Sekarang hanya:
```
Masukkan person_id (contoh: nathan / sheva):
```

Nilai tetap (hardcoded), lihat `abjad/01b_collect_bisindo.py:78-80`:
```python
out_path = DEFAULT_OUTPUT   # data/dataset_bisindo_rekam.csv
source = "webcam_tim"
split = "train"
```

Catatan:
- Logika rekam tetap: 2 tangan (`detect_all`), `normalize_two_hands` -> 126 fitur,
  auto-interval 0.10 s, SPASI = mulai/jeda, ESC = simpan & keluar.
- Header CSV tetap sama dengan `data/dataset_bisindo.csv`:
  `r_x0..r_z20, l_x0..l_z20, label, person, source, split, n_hands`.
- Hanya 21 huruf (kecuali `C, I, L, O, V`, karena sudah ada data tim).
- Sudah diverifikasi `py_compile` (OK).

---

## Status Data Rekaman (per 9 Des 2026)

**`data/dataset_bisindo_rekam.csv`** (output skrip BISINDO) — total 600 baris:
- `nathan`: 600 sampel, 6 huruf -> **A, B, D, E, F, G** (masing-masing 100)
- `source`: `webcam_tim` | `split`: `train`

**`data/dataset_bisindo.csv`** (master, 4.588 baris) — sumber huruf `C,I,L,O,V` lama:
- person: `ahmad, hafiid, mayang, nathan, sheva, zidna` (+ `archive_2`, `mendeley`)
- source: `tim_sibi_cilov: 3000`, `archive_2: 1563`, `mendeley: 25`

Jadi baru **1 orang** (nathan) yang punya rekaman BISINDO baru.

---

## Cara Pakai

```powershell
# aktifkan venv dulu
venv\Scripts\Activate.ps1

# rekam abjad BISINDO baru
python abjad\01b_collect_bisindo.py
#   -> input person_id
#   -> tekan huruf A-Z (kecuali C,I,L,O,V)
#   -> SPASI mulai/jeda, ESC simpan & keluar

# hapus satu huruf (untuk rekam ulang), default file _rekam
python tools\hapus_huruf_bisindo.py A nathan
```

Output masuk ke `data/dataset_bisindo_rekam.csv`. Untuk ikut training, data perlu
digabung ke `data/dataset_bisindo.csv`, lalu jalankan:

```powershell
python abjad\02_train_mlp_bisindo.py
python abjad\03_export_tflite.py
```

---

## Langkah Berikutnya (belum dikerjakan)

- [ ] Lengkapi 21 huruf BISINDO untuk beberapa person (target 100/huruf).
- [ ] Tentukan/otomasi proses merge `dataset_bisindo_rekam.csv` -> `dataset_bisindo.csv`.
- [ ] Putuskan kebijakan `split` (saat ini semua rekaman baru = `train`; data `val`
      diambil dari master yang sudah ada).
- [ ] Retrain + export TFLite setelah data cukup.

---

## Tips Melanjutkan di Sesi Baru

Buka file ini + `file.md/PROJECT_ARCHITECTURE.md` dan `file.md/progres.md` untuk
konteks lengkap. Perubahan kode sudah permanen di repo; ringkasan ini hanya untuk
konteks percakapan.

---

## Log Chat (update per pesan)

> Instruksi user: "Pada saat chat kita ini sudah mencapai token limitnya sampai 90% update terus md nya setiap saya memberikan chatnya." 
> Artinya: file ini harus diperbarui setiap ada chat baru dari user, terutama karena konteks chat ini sudah mendekati limit (~90%).

### 2026-12-09 (sesi ini, konteks ~90%)
- User meminta: tambahkan catatan ke file MD utama OpenCode bahwa chat sudah mencapai token limit ~90% dan minta file ini di-update terus setiap ada chat baru.
- Tindakan: menambahkan bagian "Log Chat" ini ke `file.md/UTAMA(Opencode).md` sebagai file MD utama sesi OpenCode.
