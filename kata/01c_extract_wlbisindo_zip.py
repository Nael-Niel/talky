"""
01c_extract_wlbisindo_zip.py
Ekstraksi paralel sekuens landmark tangan (30 frame x 126 fitur) langsung dari archive.zip
(dataset WL-BISINDO) ke folder data_kata/<LABEL>/.

Secara bawaan mengecualikan kelas warna (18: Merah, 19: Kuning, 20: Hijau, 21: Hitam)
dan mem-flip frame secara horizontal agar orientasinya seragam dengan kamera depan/webcam.

Cara pakai (dari root proyek, venv aktif):
  python kata/01c_extract_wlbisindo_zip.py
  python kata/01c_extract_wlbisindo_zip.py --ikut-warna
  python kata/01c_extract_wlbisindo_zip.py --maks-video 16   # uji cepat
"""
import argparse
import os
import re
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from talky_common import FOLDER, create_landmarker, detect_all, normalize_two_hands

ARCHIVE_PATH = os.path.join(FOLDER, "archive.zip")
DATA_KATA_DIR = os.path.join(FOLDER, "data_kata")
SEQUENCE_LENGTH = 30
MIN_FRAMES_REQUIRED = 15
MAX_DIM = 480

# Pemetaan 32 label resmi WL-BISINDO -> nama folder standar TALKY
LABEL_MAP = {
    0: "AIR",
    1: "BELAJAR",
    2: "CARI",
    3: "HARI",
    4: "INGAT",
    5: "LAGI",
    6: "MAAF",
    7: "MAKAN",
    8: "MOTOR",
    9: "SAYA",
    10: "TERIMA_KASIH",
    11: "TULI",
    12: "APA",
    13: "SIAPA",
    14: "KAPAN",
    15: "DI_MANA",
    16: "MENGAPA",
    17: "BAGAIMANA",
    18: "MERAH",
    19: "KUNING",
    20: "HIJAU",
    21: "HITAM",
    22: "DENGAR",
    23: "BERANGKAT",
    24: "DATANG",
    25: "TEMAN",
    26: "KELUARGA",
    27: "RUMAH",
    28: "PAGI",
    29: "SIANG",
    30: "SORE",
    31: "MALAM",
}
COLOR_LABELS = {18, 19, 20, 21}

# Variabel global per proses worker agar model MediaPipe hanya dibuat sekali per worker
_WORKER_LANDMARKER = None
_WORKER_TS = 0


def _init_worker():
    """Inisialisasi satu instance HandLandmarker per proses worker dengan thread hemat memori."""
    global _WORKER_LANDMARKER, _WORKER_TS
    cv2.setNumThreads(1)
    _WORKER_LANDMARKER = create_landmarker(num_hands=2)
    _WORKER_TS = 0


def _process_chunk(tasks):
    """Mengekstrak sekumpulan entry dari archive.zip di dalam satu worker."""
    global _WORKER_LANDMARKER, _WORKER_TS
    archive_path, out_root, items, do_flip, overwrite = tasks
    ok = 0
    skip = 0
    fail = 0

    with zipfile.ZipFile(archive_path, "r") as zf, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        for entry_name, signer, label_name, sample_num in items:
            out_dir = os.path.join(out_root, label_name)
            os.makedirs(out_dir, exist_ok=True)
            out_name = f"{signer}_{label_name}_{sample_num:03d}.npy"
            out_path = os.path.join(out_dir, out_name)

            if os.path.exists(out_path) and not overwrite:
                skip += 1
                continue

            tmp_video = zf.extract(entry_name, tmpdir)
            cap = cv2.VideoCapture(tmp_video)
            valid_frames = []
            try:
                if not cap.isOpened():
                    fail += 1
                    continue

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    h, w = frame.shape[:2]
                    if max(h, w) > MAX_DIM:
                        scale = MAX_DIM / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    if do_flip:
                        frame = cv2.flip(frame, 1)

                    _WORKER_TS += 33
                    tangan_list = detect_all(_WORKER_LANDMARKER, frame, _WORKER_TS)
                    if tangan_list:
                        norm = normalize_two_hands(tangan_list)
                        if norm is not None:
                            valid_frames.append(norm)
            finally:
                cap.release()
                if os.path.exists(tmp_video):
                    try:
                        os.remove(tmp_video)
                    except OSError:
                        pass

            n_valid = len(valid_frames)
            if n_valid < MIN_FRAMES_REQUIRED:
                fail += 1
                continue

            indices = np.linspace(0, n_valid - 1, SEQUENCE_LENGTH).round().astype(int)
            arr = np.array([valid_frames[i] for i in indices], dtype=np.float32)
            np.save(out_path, arr)
            ok += 1

    return ok, skip, fail


def collect_entries(archive_path, include_colors=False):
    """Membaca daftar video target dari archive.zip."""
    pattern = re.compile(r"^(signer\d+)_label(\d+)_sample(\d+)\.mp4$")
    entries = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for name in sorted(zf.namelist()):
            m = pattern.match(name)
            if not m:
                continue
            signer = m.group(1)
            label_id = int(m.group(2))
            sample_num = int(m.group(3))
            if not include_colors and label_id in COLOR_LABELS:
                continue
            if label_id not in LABEL_MAP:
                continue
            entries.append((name, signer, LABEL_MAP[label_id], sample_num))
    return entries


def parse_args():
    p = argparse.ArgumentParser(description="Ekstrak video WL-BISINDO dari archive.zip ke data_kata/")
    p.add_argument("--archive", default=ARCHIVE_PATH)
    p.add_argument("--out", default=DATA_KATA_DIR)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ikut-warna", action="store_true")
    p.add_argument("--tanpa-flip", action="store_true")
    p.add_argument("--timpa", action="store_true")
    p.add_argument("--maks-video", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.archive):
        print(f"[ERROR] File arsip tidak ditemukan: {args.archive}")
        sys.exit(1)

    entries = collect_entries(args.archive, include_colors=args.ikut_warna)
    if args.maks_video:
        entries = entries[: args.maks_video]

    n_labels = len(set(e[2] for e in entries))
    print("=" * 65)
    print("TALKY - Ekstraksi Paralel WL-BISINDO (archive.zip -> data_kata/)")
    print("=" * 65)
    print(f"Total video target : {len(entries)} video ({n_labels} kata)")
    print(f"Mirror flip        : {not args.tanpa_flip}")
    print(f"Workers paralel    : {args.workers}")
    print("-" * 65)

    # Bagi menjadi chunk kecil (10 video/chunk) agar semua worker aktif paralel
    chunk_size = 10
    chunks = [
        (args.archive, args.out, entries[i : i + chunk_size], not args.tanpa_flip, args.timpa)
        for i in range(0, len(entries), chunk_size)
    ]

    t0 = time.time()
    total_ok = total_skip = total_fail = done_videos = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futures = {ex.submit(_process_chunk, ch): len(ch[2]) for ch in chunks}
        for fut in as_completed(futures):
            ok, skip, fail = fut.result()
            total_ok += ok
            total_skip += skip
            total_fail += fail
            done_videos += futures[fut]
            elapsed = time.time() - t0
            rate = done_videos / max(elapsed, 0.1)
            eta = (len(entries) - done_videos) / max(rate, 0.01)
            print(
                f"Progres: {done_videos:4d}/{len(entries)} | "
                f"OK={total_ok} Skip={total_skip} Gagal={total_fail} | "
                f"Elapsed={elapsed:.0f}s ETA={eta:.0f}s",
                flush=True,
            )

    print("=" * 65)
    print(f"SELESAI dalam {time.time() - t0:.1f} detik: OK={total_ok}, Skip={total_skip}, Gagal={total_fail}")
    print("=" * 65)


if __name__ == "__main__":
    main()
