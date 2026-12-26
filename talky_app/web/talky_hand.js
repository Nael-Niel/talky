import { FilesetResolver, HandLandmarker, PoseLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

const video = document.createElement("video");
video.autoplay = true;
video.muted = true;
video.playsInline = true;
video.style.width = "100%";
video.style.height = "100%";
video.style.objectFit = "cover";
video.style.pointerEvents = "none";

const outBuf = new Float32Array(63);
// Layout multiBuf (135 float):
// [0]      = jumlah tangan (0, 1, atau 2)
// Untuk tangan h (0..1), offset = 1 + h * 64:
//   [offset + 0]     = handedness mentah (1 = "Right", -1 = "Left", 0 = "?")
//   [offset + 1..63] = 21 titik (x, y, z)
// [129]    = 1.0 jika frame video baru, 0.0 jika cache frame video yang sama
// [130..134] = meta bahu/hidung PoseLandmarker: [sh_cx, sh_cy, sh_w, nose_y, sh_tilt] (0 bila tidak terdeteksi)
const multiBuf = new Float32Array(135);

let visionCache = null;
let cachedModelUrl = null;
let cachedPoseModelUrl = null;
let landmarker = null;
let poseLandmarker = null;
let initPromise = null;
let poseInitPromise = null;
let lastPoseTs = 0;
let stream = null;
let isSwitching = false;
let isConfiguring = false;
let lastVideoTime = -1;
let lastDetectTs = 0;
let hasLastResult = false;
let hasLastMultiResult = false;
const lastPoseMeta = new Float32Array(5);
let hasLastPoseMeta = false;
let poseFrameCounter = 0;
let activeFacing = "user";
let desiredNumHands = 1;
let currentNumHands = 1;
const lumaCanvas = document.createElement("canvas");
lumaCanvas.width = 32;
lumaCanvas.height = 24;
const lumaCtx = lumaCanvas.getContext("2d", { willReadFrequently: true });
let lastLuma = null;
let lastLumaSampleMs = 0;

function sampleLumaIfNeeded() {
  if (!lumaCtx || !stream || video.readyState < 2 || video.videoWidth <= 0) {
    return;
  }
  const now = performance.now();
  if (now - lastLumaSampleMs < 400) return;
  lastLumaSampleMs = now;
  try {
    lumaCtx.drawImage(video, 0, 0, 32, 24);
    const data = lumaCtx.getImageData(0, 0, 32, 24).data;
    let sum = 0;
    const count = 32 * 24;
    for (let i = 0; i < data.length; i += 4) {
      sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    }
    lastLuma = sum / count;
  } catch (_) {}
}

function buildVideoConstraints({ facing, deviceId, exactFacing = false }) {
  const base = {
    width: { ideal: 480, max: 640 },
    height: { ideal: 360, max: 480 },
    frameRate: { ideal: 30, max: 30 },
  };
  if (deviceId) {
    return { ...base, deviceId: { exact: deviceId } };
  }
  return {
    ...base,
    facingMode: exactFacing ? { exact: facing } : facing,
  };
}

async function createLandmarkerInstance(modelUrl, numHands) {
  if (!visionCache) {
    visionCache = await FilesetResolver.forVisionTasks(WASM);
  }
  const buat = (delegate) =>
    HandLandmarker.createFromOptions(visionCache, {
      baseOptions: { modelAssetPath: modelUrl, delegate },
      runningMode: "VIDEO",
      numHands,
      minHandDetectionConfidence: 0.72,
      minHandPresenceConfidence: 0.72,
      minTrackingConfidence: 0.65,
    });
  try {
    return await buat("GPU");
  } catch (e) {
    return await buat("CPU");
  }
}

async function stopStreamCleanly() {
  const hadStream = Boolean(stream);
  if (stream) {
    stream.getTracks().forEach((t) => {
      try {
        t.stop();
      } catch (_) {}
    });
    stream = null;
  }
  try {
    video.pause();
  } catch (_) {}
  video.srcObject = null;
  lastVideoTime = -1;
  hasLastResult = false;
  hasLastMultiResult = false;
  lastLuma = null;
  lastLumaSampleMs = 0;
  if (hadStream) {
    // Beri jeda singkat agar driver kamera / Chrome Android melepas lock stream lama
    await new Promise((resolve) => setTimeout(resolve, 150));
  }
}

function ensureVideoPlaying() {
  if (!stream || isSwitching) return;
  video.muted = true;
  video.playsInline = true;
  video.autoplay = true;
  if (video.srcObject !== stream) {
    video.srcObject = stream;
  }
  if (video.paused || video.readyState < 2) {
    const p = video.play();
    if (p && typeof p.catch === "function") {
      p.catch(() => {});
    }
  }
}

async function listVideoInputs() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
    return [];
  }
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter((d) => d.kind === "videoinput");
}

async function openStream({ facing, deviceId = null, exactFacing = false }) {
  const constraints = buildVideoConstraints({ facing, deviceId, exactFacing });
  const newStream = await navigator.mediaDevices.getUserMedia({
    video: constraints,
    audio: false,
  });
  stream = newStream;
  activeFacing = facing;
  video.muted = true;
  video.playsInline = true;
  video.autoplay = true;
  video.srcObject = stream;
  video.style.transform = facing === "user" ? "scaleX(-1)" : "none";
  await video.play();
  lastVideoTime = -1;
  hasLastResult = false;
  hasLastMultiResult = false;
}

function encodeHandedness(cat) {
  if (cat === "Right") return 1.0;
  if (cat === "Left") return -1.0;
  return 0.0;
}

function canRunDetect() {
  if (Boolean(stream) && !isSwitching && video.paused) {
    ensureVideoPlaying();
  }
  return (
    Boolean(landmarker) &&
    Boolean(stream) &&
    !isSwitching &&
    !isConfiguring &&
    video.readyState >= 2 &&
    video.videoWidth > 0 &&
    video.videoHeight > 0
  );
}

function nextMonotonicTs() {
  const now = Math.round(performance.now());
  const ts = now > lastDetectTs ? now : lastDetectTs + 1;
  lastDetectTs = ts;
  return ts;
}

async function createPoseLandmarkerInstance(poseModelUrl) {
  if (!poseModelUrl) return null;
  if (!visionCache) {
    visionCache = await FilesetResolver.forVisionTasks(WASM);
  }
  const buat = (delegate) =>
    PoseLandmarker.createFromOptions(visionCache, {
      baseOptions: { modelAssetPath: poseModelUrl, delegate },
      runningMode: "VIDEO",
      numPoses: 1,
    });
  try {
    return await buat("GPU");
  } catch (_) {
    try {
      return await buat("CPU");
    } catch (_) {
      return null;
    }
  }
}

function nextMonotonicPoseTs() {
  const now = Math.round(performance.now());
  const ts = now > lastPoseTs ? now : lastPoseTs + 1;
  lastPoseTs = ts;
  return ts;
}

window.talkyHand = {
  video,

  ensurePlaying() {
    ensureVideoPlaying();
  },

  createViewElement() {
    const host = document.createElement("div");
    host.style.width = "100%";
    host.style.height = "100%";
    host.style.overflow = "hidden";
    host.style.backgroundColor = "#000";
    host.style.pointerEvents = "none";
    host.appendChild(video);
    requestAnimationFrame(() => ensureVideoPlaying());
    setTimeout(() => ensureVideoPlaying(), 80);
    return host;
  },

  async init(modelUrl, poseModelUrl = null) {
    cachedModelUrl = modelUrl;
    if (poseModelUrl) {
      cachedPoseModelUrl = poseModelUrl;
    }
    if (cachedPoseModelUrl && !poseLandmarker && !poseInitPromise) {
      poseInitPromise = createPoseLandmarkerInstance(cachedPoseModelUrl)
        .then((inst) => {
          poseLandmarker = inst;
          return inst;
        })
        .catch(() => {
          poseInitPromise = null;
          return null;
        });
    }
    if (landmarker) {
      if (currentNumHands !== desiredNumHands) {
        await this.setNumHands(desiredNumHands);
      }
      return true;
    }
    if (initPromise) {
      await initPromise;
      if (currentNumHands !== desiredNumHands) {
        await this.setNumHands(desiredNumHands);
      }
      return true;
    }
    initPromise = (async () => {
      try {
        const target = desiredNumHands;
        landmarker = await createLandmarkerInstance(modelUrl, target);
        currentNumHands = target;
        return true;
      } catch (e) {
        initPromise = null;
        throw e;
      }
    })();
    await initPromise;
    if (currentNumHands !== desiredNumHands) {
      await this.setNumHands(desiredNumHands);
    }
    return true;
  },

  async setNumHands(numHands) {
    const target = numHands >= 2 ? 2 : 1;
    desiredNumHands = target;
    if (!landmarker) {
      if (initPromise) {
        await initPromise;
      } else {
        return true;
      }
    }
    if (currentNumHands === target) return true;
    isConfiguring = true;
    try {
      if (typeof landmarker.setOptions === "function") {
        try {
          await landmarker.setOptions({ numHands: target });
          currentNumHands = target;
          lastVideoTime = -1;
          hasLastResult = false;
          hasLastMultiResult = false;
          return true;
        } catch (_) {}
      }
      if (cachedModelUrl) {
        const old = landmarker;
        landmarker = await createLandmarkerInstance(cachedModelUrl, target);
        currentNumHands = target;
        lastVideoTime = -1;
        hasLastResult = false;
        hasLastMultiResult = false;
        try {
          old?.close?.();
        } catch (_) {}
      }
      return true;
    } finally {
      isConfiguring = false;
    }
  },

  async start(facing) {
    if (isSwitching) {
      throw new Error("Kamera sedang diproses.");
    }
    isSwitching = true;
    try {
      await stopStreamCleanly();
      await openStream({ facing });
      return true;
    } finally {
      isSwitching = false;
    }
  },

  async switchCamera(facing) {
    if (isSwitching) {
      throw new Error("Sedang mengganti kamera.");
    }
    isSwitching = true;
    const prevTrack = stream ? stream.getVideoTracks()[0] : null;
    const prevDeviceId = prevTrack?.getSettings?.()?.deviceId || null;
    const prevFacing = activeFacing;

    try {
      const cameras = await listVideoInputs();
      if (cameras.length === 1) {
        throw new Error("Perangkat hanya memiliki 1 kamera.");
      }

      await stopStreamCleanly();

      let switched = false;
      try {
        await openStream({ facing, exactFacing: true });
        switched = true;
      } catch (_) {
        const other = cameras.find(
          (c) => c.deviceId && c.deviceId !== prevDeviceId
        );
        if (other) {
          await openStream({ facing, deviceId: other.deviceId });
          switched = true;
        }
      }

      if (!switched) {
        throw new Error("Kamera tujuan tidak tersedia.");
      }
      return true;
    } catch (err) {
      if (!stream) {
        try {
          await openStream({ facing: prevFacing, deviceId: prevDeviceId });
        } catch (_) {}
      }
      throw err;
    } finally {
      isSwitching = false;
    }
  },

  stop() {
    if (stream) {
      stream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch (_) {}
      });
      stream = null;
    }
    try {
      video.pause();
    } catch (_) {}
    video.srcObject = null;
    lastVideoTime = -1;
    hasLastResult = false;
    hasLastMultiResult = false;
    hasLastPoseMeta = false;
    poseFrameCounter = 0;
    lastPoseMeta.fill(0);
    lastLuma = null;
    lastLumaSampleMs = 0;
  },

  luma() {
    sampleLumaIfNeeded();
    return lastLuma;
  },

  detect() {
    if (!canRunDetect()) return null;
    sampleLumaIfNeeded();
    if (video.currentTime === lastVideoTime) {
      return hasLastResult ? outBuf : null;
    }
    lastVideoTime = video.currentTime;

    try {
      const r = landmarker.detectForVideo(video, nextMonotonicTs());
      if (r && r.landmarks && r.landmarks.length > 0 && r.landmarks[0].length >= 21) {
        const lm = r.landmarks[0];
        for (let i = 0; i < 21; i++) {
          const p = lm[i];
          const base = i * 3;
          outBuf[base] = p.x;
          outBuf[base + 1] = p.y;
          outBuf[base + 2] = p.z;
        }
        hasLastResult = true;
        return outBuf;
      }
    } catch (_) {
      // Abaikan error transien saat start/switch stream
    }
    hasLastResult = false;
    return null;
  },

  detectMulti() {
    if (!canRunDetect()) return null;
    sampleLumaIfNeeded();
    if (video.currentTime === lastVideoTime) {
      if (!hasLastMultiResult) return null;
      multiBuf[129] = 0.0;
      return multiBuf;
    }
    lastVideoTime = video.currentTime;

    try {
      const r = landmarker.detectForVideo(video, nextMonotonicTs());
      if (r && r.landmarks && r.landmarks.length > 0) {
        const handedList = r.handednesses || r.handedness || [];
        const count = Math.min(2, r.landmarks.length);
        let validCount = 0;
        for (let h = 0; h < count; h++) {
          const lm = r.landmarks[h];
          if (!lm || lm.length < 21) continue;
          const handScore = handedList[h]?.[0]?.score ?? 1.0;
          if (handScore < 0.70) continue;
          const span = Math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y);
          if (span < 0.045) continue;
          const offset = 1 + validCount * 64;
          const cat = handedList[h]?.[0]?.categoryName;
          multiBuf[offset] = encodeHandedness(cat);
          for (let i = 0; i < 21; i++) {
            const p = lm[i];
            const base = offset + 1 + i * 3;
            multiBuf[base] = p.x;
            multiBuf[base + 1] = p.y;
            multiBuf[base + 2] = p.z;
          }
          validCount++;
        }
        if (validCount > 0) {
          multiBuf[0] = validCount;
          multiBuf[129] = 1.0;
          multiBuf[130] = 0.0;
          multiBuf[131] = 0.0;
          multiBuf[132] = 0.0;
          multiBuf[133] = 0.0;
          multiBuf[134] = 0.0;
          if (poseLandmarker) {
            const shouldRunPose = !hasLastPoseMeta || (poseFrameCounter % 2 === 0);
            poseFrameCounter++;
            if (shouldRunPose) {
              try {
                const pr = poseLandmarker.detectForVideo(video, nextMonotonicPoseTs());
                const plm = pr?.landmarks?.[0];
                if (plm && plm.length > 12) {
                  const p0 = plm[0];
                  const p11 = plm[11];
                  const p12 = plm[12];
                  const dx = p11.x - p12.x;
                  const dy = p11.y - p12.y;
                  const shW = Math.hypot(dx, dy);
                  if (shW > 1e-6) {
                    lastPoseMeta[0] = 0.5 * (p11.x + p12.x);
                    lastPoseMeta[1] = 0.5 * (p11.y + p12.y);
                    lastPoseMeta[2] = shW;
                    lastPoseMeta[3] = p0.y;
                    lastPoseMeta[4] = p12.y - p11.y;
                    hasLastPoseMeta = true;
                  }
                }
              } catch (_) {
                // Pose opsional: abaikan error transien
              }
            }
            if (hasLastPoseMeta) {
              multiBuf[130] = lastPoseMeta[0];
              multiBuf[131] = lastPoseMeta[1];
              multiBuf[132] = lastPoseMeta[2];
              multiBuf[133] = lastPoseMeta[3];
              multiBuf[134] = lastPoseMeta[4];
            }
          }
          hasLastMultiResult = true;
          return multiBuf;
        }
      }
    } catch (_) {
      // Abaikan error transien saat start/switch stream
    }
    hasLastMultiResult = false;
    return null;
  },

  size() {
    return video.videoWidth + "x" + video.videoHeight;
  },
};
