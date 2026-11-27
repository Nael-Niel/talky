"""
01b_extract_kata_video.py
Ekstraksi sekuens landmark tangan (30 frame x 63 fitur) dari file video rekaman HP (.mp4, .mov, dll).
Hasil diekstrak otomatis dan disimpan sebagai file .npy di folder data_kata/<LABEL>/

Struktur folder yang diharapkan:
  video_raw/
    ├── HALO/
    │   ├── nathan_01.mp4
    │   ├── sheva_01.mp4
    │   └── ...
    ├── TERIMA_KASIH/
    │   └── ...
    ├── SAMA_SAMA/
    └── MAAF/

Atau video langsung ditaruh di folder video_raw/ dengan format nama:
  <person_id>_<KATA>_<nomor>.mp4 (contoh: nathan_HALO_01.mp4)

Karakteristik ekstraksi:
  - Menggunakan MediaPipe Tasks (hand_landmarker.task) & normalisasi baku Talky.
  - Uniform Temporal Sampling: Otomatis meresampling gerakan menjadi tepat 30 frame
    (cocok untuk video 30 FPS, 60 FPS, maupun durasi bervariasi 1-2 detik).
"""
import os
import sys
import glob
import cv2
import numpy as np

# Pastikan folder root proyek selalu ada di sys.path
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from talky_common import (FOLDER, create_landmarker, detect_all, normalize_two_hands)

VIDEO_RAW_DIR = os.path.join(FOLDER, "video_raw")
DATA_KATA_DIR = os.path.join(FOLDER, "data_kata")
SEQUENCE_LENGTH = 30  # 30 frame target 1D-CNN
MIN_FRAMES_REQUIRED = 15  # minimal frame tangan terdeteksi dalam 1 video

KATA_LIST = [
    "HALO",
    "TERIMA_KASIH",
    "SAMA_SAMA",
    "MAAF",
]

# Ekstensi video yang didukung
SUPPORTED_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def siapkan_folder():
    """Pastikan semua folder video_raw dan data_kata tersedia."""
    os.makedirs(VIDEO_RAW_DIR, exist_ok=True)
    os.makedirs(DATA_KATA_DIR, exist_ok=True)
    for k in KATA_LIST:
        os.makedirs(os.path.join(VIDEO_RAW_DIR, k), exist_ok=True)
        os.makedirs(os.path.join(DATA_KATA_DIR, k), exist_ok=True)


def hitung_sampel_tersimpan(kata, p_id):
    """Hitung jumlah file .npy yang sudah ada untuk person_id dan kata tertentu."""
    folder = os.path.join(DATA_KATA_DIR, kata)
    if not os.path.exists(folder):
        return 0
    files = [f for f in os.listdir(folder) if f.startswith(f"{p_id}_") and f.endswith(".npy")]
    return len(files)


def deteksi_kata_dari_path(file_path):
    """Mencari nama kata sapaan berdasarkan nama folder atau nama file."""
    path_upper = file_path.upper().replace("-", "_").replace(" ", "_")
    for kata in KATA_LIST:
        if kata in path_upper:
            return kata
    return None


def deteksi_person_dari_filename(filename, default_person="user"):
    """
    Menebak person_id dari nama file.
    Contoh: 'sheva_halo_01.mp4' -> 'sheva'
            'nathan_002.mp4'    -> 'nathan'
    """
    nama_bersih = os.path.splitext(os.path.basename(filename))[0]
    bagian = nama_bersih.split("_")
    calon = bagian[0].lower().strip()
    if calon and not calon.isdigit() and calon not in [k.lower() for k in KATA_LIST]:
        return calon
    return default_person


def ekstrak_video_ke_array(video_path, landmarker):
    """
    Membaca video, mendeteksi landmark per frame (hingga 2 tangan), dan meresampling menjadi tepat 30 frame.
    Return: array shape (30, 126) float32 atau None jika tangan tidak cukup terdeteksi.
    """
    cap = cv2.VideoCapture(video_path)
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    if not cap.isOpened():
        print(f"  [ERROR] Gagal membuka video: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    frame_time_ms = 1000.0 / fps
    current_timestamp_ms = 0

    valid_frames = []
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        # Resize jika video berukuran sangat besar (misal 4K/1080p) agar ekstraksi cepat
        h, w = frame.shape[:2]
        if max(h, w) > 720:
            scale = 720.0 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        # Timestamp harus integer yang selalu naik untuk MediaPipe VIDEO mode
        ts = int(current_timestamp_ms)
        current_timestamp_ms += frame_time_ms

        tangan_list = detect_all(landmarker, frame, ts)
        if tangan_list:
            norm = normalize_two_hands(tangan_list)
            if norm is not None:
                valid_frames.append(norm)

    cap.release()

    n_valid = len(valid_frames)
    if n_valid < MIN_FRAMES_REQUIRED:
        print(f"  [SKIP] Hanya {n_valid}/{total_frames} frame tangan terdeteksi (minimal {MIN_FRAMES_REQUIRED}).")
        return None

    # Resample sekuens temporal secara seragam menjadi tepat SEQUENCE_LENGTH (30) frame
    indices = np.linspace(0, n_valid - 1, SEQUENCE_LENGTH).round().astype(int)
    sampled = [valid_frames[i] for i in indices]
    arr = np.array(sampled, dtype=np.float32)

    return arr, n_valid, total_frames


def main():
    siapkan_folder()
    print("=" * 65)
    print("TALKY - Ekstraksi Sekuens Kata Sapaan dari Video HP (.mp4)")
    print("=" * 65)
    print(f"Folder input video : {VIDEO_RAW_DIR}")
    print(f"Folder output data : {DATA_KATA_DIR}")
    print("Daftar kata sapaan : " + ", ".join(KATA_LIST))
    print("-" * 65)

    # Cari semua file video di folder video_raw/ dan subfoldernya
    daftar_video = []
    for root, _, files in os.walk(VIDEO_RAW_DIR):
        for f in files:
            if f.lower().endswith(SUPPORTED_EXT):
                daftar_video.append(os.path.join(root, f))

    if not daftar_video:
        print("\nBelum ada file video yang ditemukan di folder video_raw/!")
        print("\nPetunjuk:")
        print("1. Taruh file rekaman video HP (.mp4) ke dalam folder:")
        for k in KATA_LIST:
            print(f"   - video_raw/{k}/")
        print("2. Contoh nama file video:")
        print("   - video_raw/HALO/nathan_halo_01.mp4")
        print("   - video_raw/TERIMA_KASIH/sheva_01.mp4")
        print("3. Jalankan kembali skrip ini: python 01b_extract_kata_video.py\n")
        return

    print(f"Ditemukan {len(daftar_video)} file video untuk diproses.\n")
    p_id_input = input("Masukkan person_id default (tekan ENTER jika sudah ada di nama file): ").strip().lower()
    if not p_id_input:
        p_id_input = "nathan"

    print(f"\nMemulai ekstraksi landmark (Target sekuens: {SEQUENCE_LENGTH} frame)...")
    landmarker = create_landmarker(num_hands=1)

    berhasil = 0
    gagal = 0

    for idx, vpath in enumerate(daftar_video, 1):
        rel_path = os.path.relpath(vpath, VIDEO_RAW_DIR)
        print(f"\n[{idx}/{len(daftar_video)}] Memproses: {rel_path}")

        # Tentukan kata
        kata = deteksi_kata_dari_path(vpath)
        if not kata:
            print(f"  [ERROR] Tidak dapat menentukan label kata untuk '{rel_path}'. Pastikan ada di folder {KATA_LIST}.")
            gagal += 1
            continue

        # Tentukan person_id
        p_id = deteksi_person_dari_filename(vpath, default_person=p_id_input)

        # Buat instance landmarker baru per video agar timestamp reset aman (deteksi hingga 2 tangan)
        lm = create_landmarker(num_hands=2)
        hasil = ekstrak_video_ke_array(vpath, lm)
        lm.close()

        if hasil is None:
            gagal += 1
            continue

        arr, n_valid, n_total = hasil

        # Simpan ke data_kata/<LABEL>/
        nomor_baru = hitung_sampel_tersimpan(kata, p_id) + 1
        nama_npy = f"{p_id}_{kata}_{nomor_baru:03d}.npy"
        simpan_path = os.path.join(DATA_KATA_DIR, kata, nama_npy)
        np.save(simpan_path, arr)

        print(f"  [OK] Terdeteksi {n_valid}/{n_total} frame -> di-resample ke shape {arr.shape}")
        print(f"  -> Disimpan: data_kata/{kata}/{nama_npy}")
        berhasil += 1

    print("\n" + "=" * 65)
    print(f"PROSES SELESAI: {berhasil} video berhasil diekstrak, {gagal} dilewati/gagal.")
    print("=" * 65)

    # Tampilkan rekap data terkini
    print("\nRekap Jumlah Data Sekuens di folder data_kata/:")
    for k in KATA_LIST:
        folder_k = os.path.join(DATA_KATA_DIR, k)
        n_file = len([f for f in os.listdir(folder_k) if f.endswith(".npy")]) if os.path.exists(folder_k) else 0
        print(f"  - {k:<15}: {n_file} sampel")

    print("\nLangkah selanjutnya:")
    print("Jalankan 'python 02_train_1dcnn_kata.py' untuk melatih model 1D-CNN!")


if __name__ == "__main__":
    main()
