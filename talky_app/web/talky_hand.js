import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

// Canvas pemrosesan internal agar input ke MediaPipe AI selalu ringan (maks sisi terpanjang 480px).
// Mencegah GPU/CPU HP kewalahan saat kamera belakang mengirim stream 1080p atau 4K.
const procCanvas = document.createElement("canvas");
const procCtx = procCanvas.getContext("2d", { willReadFrequently: false });
const MAKS_DIMENSI_AI = 480;

// Jeda minimal antar deteksi (ms). 80 ms = ~12.5 FPS deteksi, ringan di HP & sinkron dengan Dart 100ms.
const JEDA_MIN_MS = 80;

const video = document.createElement("video");
video.autoplay = true;
video.muted = true;
video.playsInline = true;
video.setAttribute("playsinline", "true");
video.style.width = "100%";
video.style.height = "100%";
video.style.objectFit = "contain";

let landmarker = null;
let visionFileset = null;
let modelAssetTerakhir = "";
let stream = null;
let delegatePakai = "";
let sudahFallbackCpu = false;
let errorBeruntun = 0;
let idLoop = 0;
let tokenMulai = 0;
let tsTerakhir = 0;
let waktuTerakhirProses = 0;
let sedangProsesFrame = false;
let handleJadwal = null;
let tipeJadwal = "";
let hasilJson = "";
let hasilMultiJson = "";
let hasilMultiMetaJson = "";
let urutan = 0;
let urutanDibaca = 0;
const durasi = [];
const stempel = [];

function jadwal(fungsi) {
  if (video.requestVideoFrameCallback) {
    tipeJadwal = "vfc";
    handleJadwal = video.requestVideoFrameCallback((now) => {
      handleJadwal = null;
      fungsi(now);
    });
  } else {
    tipeJadwal = "raf";
    handleJadwal = requestAnimationFrame((now) => {
      handleJadwal = null;
      fungsi(now);
    });
  }
}

async function alihkanKeCpuJikaMacet() {
  if (sudahFallbackCpu || !visionFileset || !modelAssetTerakhir) return;
  sudahFallbackCpu = true;
  console.warn("[Talky] Deteksi GPU bermasalah beruntun, beralih ke CPU (WASM)...");
  try {
    if (landmarker && landmarker.close) landmarker.close();
  } catch (_) {}
  try {
    landmarker = await HandLandmarker.createFromOptions(visionFileset, {
      baseOptions: { modelAssetPath: modelAssetTerakhir, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
    delegatePakai = "CPU";
    errorBeruntun = 0;
    console.log("[Talky] MediaPipe berhasil beralih ke CPU (WASM)");
  } catch (e) {
    console.warn("[Talky] Gagal fallback ke CPU:", e);
  }
}

function mulaiLoop() {
  const id = ++idLoop;
  const langkah = (sekarang) => {
    if (id !== idLoop || !stream) return;
    jadwal(langkah);

    if (!landmarker || video.readyState < 2 || !video.videoWidth || sedangProsesFrame) return;
    if (sekarang - waktuTerakhirProses < JEDA_MIN_MS) return;
    waktuTerakhirProses = sekarang;
    sedangProsesFrame = true;

    try {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (vw > 0 && vh > 0) {
        let cw = vw;
        let ch = vh;
        if (vw > vh) {
          if (vw > MAKS_DIMENSI_AI) {
            cw = MAKS_DIMENSI_AI;
            ch = Math.max(1, Math.round((vh / vw) * MAKS_DIMENSI_AI));
          }
        } else {
          if (vh > MAKS_DIMENSI_AI) {
            ch = MAKS_DIMENSI_AI;
            cw = Math.max(1, Math.round((vw / vh) * MAKS_DIMENSI_AI));
          }
        }

        if (procCanvas.width !== cw || procCanvas.height !== ch) {
          procCanvas.width = cw;
          procCanvas.height = ch;
        }
        procCtx.drawImage(video, 0, 0, cw, ch);

        const t0 = performance.now();
        let ts = Math.floor(t0);
        if (ts <= tsTerakhir) ts = tsTerakhir + 1;
        tsTerakhir = ts;

        const r = landmarker.detectForVideo(procCanvas, ts);
        errorBeruntun = 0;
        if (r && r.landmarks && r.landmarks.length > 0) {
          const multi = [];
          const meta = [];
          const hdList = r.handednesses || r.handedness || [];
          for (let i = 0; i < r.landmarks.length; i++) {
            const hand = r.landmarks[i];
            const arr = [];
            for (const l of hand) {
              arr.push(l.x, l.y, l.z);
            }
            multi.push(arr);
            const hdEntry = hdList[i];
            const hd = (hdEntry && hdEntry[0] && hdEntry[0].categoryName)
              ? hdEntry[0].categoryName
              : null;
            meta.push({ h: hd, l: arr });
          }
          hasilJson = JSON.stringify(multi[0]);
          hasilMultiJson = JSON.stringify(multi);
          hasilMultiMetaJson = JSON.stringify(meta);
        } else {
          hasilJson = "";
          hasilMultiJson = "";
          hasilMultiMetaJson = "";
        }
        urutan++;

        const t1 = performance.now();
        durasi.push(t1 - t0);
        if (durasi.length > 15) durasi.shift();
        stempel.push(t1);
        while (stempel.length > 0 && t1 - stempel[0] > 1000) stempel.shift();
      }
    } catch (err) {
      errorBeruntun++;
      console.warn("[Talky] Kesalahan saat deteksi frame:", err);
      if (errorBeruntun >= 5 && delegatePakai === "GPU") {
        alihkanKeCpuJikaMacet();
      }
    } finally {
      sedangProsesFrame = false;
    }
  };
  jadwal(langkah);
}

function hentikanTrack(mediaStream) {
  if (!mediaStream) return;
  try {
    mediaStream.getTracks().forEach((t) => {
      try {
        t.enabled = false;
        t.stop();
      } catch (_) {}
    });
  } catch (_) {}
}

function matikan() {
  idLoop++;
  sedangProsesFrame = false;
  if (handleJadwal !== null) {
    try {
      if (tipeJadwal === "vfc" && video.cancelVideoFrameCallback) {
        video.cancelVideoFrameCallback(handleJadwal);
      } else {
        cancelAnimationFrame(handleJadwal);
      }
    } catch (_) {}
    handleJadwal = null;
  }
  if (stream) {
    hentikanTrack(stream);
    stream = null;
  }
  if (video.srcObject && video.srcObject !== stream) {
    hentikanTrack(video.srcObject);
  }
  try {
    video.pause();
  } catch (_) {}
  video.srcObject = null;
  hasilJson = "";
  hasilMultiJson = "";
  hasilMultiMetaJson = "";
}

async function bukaStreamKamera(facing) {
  // 1. Mobile (Android/iOS): wajib pakai exact facingMode dulu agar benar-benar pindah ke kamera belakang
  //    dan tidak memilih sensor depth/makro atau tetap di kamera depan.
  const daftarPercobaan = [
    {
      video: {
        facingMode: { exact: facing },
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 24, max: 30 },
      },
      audio: false,
    },
    {
      video: { facingMode: { exact: facing } },
      audio: false,
    },
  ];

  // 2. Jika di laptop/perangkat multi-webcam yang tidak mendukung facingMode exact, cari via label device.
  let targetDeviceId = null;
  try {
    if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter((d) => d.kind === "videoinput");
      if (videoDevices.length > 1) {
        const pola =
          facing === "environment"
            ? /back|rear|environment|belakang|world/i
            : /front|user|depan|selfie/i;
        const cocok = videoDevices.find((d) => pola.test(d.label || ""));
        if (cocok) targetDeviceId = cocok.deviceId;
      }
    }
  } catch (_) {}

  if (targetDeviceId) {
    daftarPercobaan.push({
      video: {
        deviceId: { exact: targetDeviceId },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });
  }

  // 3. Fallback umum untuk laptop 1 kamera (rasio 4:3 penuh tanpa crop zoom)
  daftarPercobaan.push(
    {
      video: {
        facingMode: { ideal: facing },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    },
    { video: { facingMode: { ideal: facing } }, audio: false },
    { video: true, audio: false }
  );

  let errTerakhir = null;
  for (const constraints of daftarPercobaan) {
    try {
      return await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      errTerakhir = err;
      // Jika izin kamera ditolak user, langsung hentikan tanpa retry
      if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
        throw err;
      }
    }
  }
  throw errTerakhir || new Error("Kamera tidak dapat dibuka.");
}

window.talkyHand = {
  video,

  async init(modelUrl) {
    if (landmarker) return true;
    modelAssetTerakhir = modelUrl;
    const pilihan = (new URLSearchParams(location.search).get("delegate") || "gpu").toUpperCase();
    visionFileset = await FilesetResolver.forVisionTasks(WASM);
    const buat = (delegate) =>
      HandLandmarker.createFromOptions(visionFileset, {
        baseOptions: { modelAssetPath: modelUrl, delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    try {
      landmarker = await buat(pilihan);
      delegatePakai = pilihan;
      sudahFallbackCpu = pilihan === "CPU";
      console.log("[Talky] MediaPipe aktif dengan akselerasi " + pilihan);
    } catch (e) {
      console.warn("[Talky] Gagal dengan delegate " + pilihan + ", beralih ke CPU:", e);
      landmarker = await buat("CPU");
      delegatePakai = "CPU";
      sudahFallbackCpu = true;
      console.log("[Talky] MediaPipe aktif dengan CPU (WASM)");
    }
    return true;
  },

  async start(facing) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Browser memblokir akses kamera. Pastikan halaman dibuka lewat HTTPS atau localhost.");
    }
    const token = ++tokenMulai;
    matikan();
    // Beri jeda 250ms agar driver kamera HP (Camera2 HAL) melepaskan resource kamera sebelumnya dengan bersih
    await new Promise((r) => setTimeout(r, 250));
    if (token !== tokenMulai) return false;

    const baru = await bukaStreamKamera(facing);

    if (token !== tokenMulai) {
      hentikanTrack(baru);
      return false;
    }

    stream = baru;
    video.srcObject = baru;
    video.style.transform = facing === "user" ? "scaleX(-1)" : "none";
    await video.play();

    hasilJson = "";
    hasilMultiJson = "";
    hasilMultiMetaJson = "";
    urutan = 0;
    urutanDibaca = 0;
    errorBeruntun = 0;
    durasi.length = 0;
    stempel.length = 0;
    waktuTerakhirProses = 0;
    sedangProsesFrame = false;
    mulaiLoop();
    return true;
  },

  stop() {
    tokenMulai++;
    matikan();
  },

  // Fungsi resmi yang dipanggil oleh Dart: mengembalikan JSON 63 float koordinat tangan
  detect() {
    return hasilJson;
  },

  detectMulti() {
    return hasilMultiJson;
  },

  detectMultiMeta() {
    return hasilMultiMetaJson;
  },

  // Kompatibilitas jika dipanggil dengan nama ambil()
  ambil() {
    if (urutan === urutanDibaca) return "";
    urutanDibaca = urutan;
    return hasilJson;
  },

  // Resolusi frame video kamera
  size() {
    if (!video.videoWidth || !video.videoHeight) return "";
    return video.videoWidth + "x" + video.videoHeight;
  },

  info() {
    if (durasi.length === 0) return "";
    const rata = durasi.reduce((a, b) => a + b, 0) / durasi.length;
    const t = stream && stream.getVideoTracks()[0];
    const nama = t ? (t.label || "").slice(0, 26) : "";
    const hadap = t && t.getSettings && t.getSettings().facingMode ? t.getSettings().facingMode : "";
    return stempel.length + " fps | " + Math.round(rata) + " ms | " + delegatePakai + "\n" +
      video.videoWidth + "x" + video.videoHeight +
      (hadap ? " | " + hadap : "") + (nama ? " | " + nama : "");
  },
};
