/* FitForm Dual-View Body Scan & IFIS Page
 * Fast, Zero-Freeze MediaPipe Pose + Segmentation Engine:
 * - Single pose_landmarker_full.task (CPU XNNPACK: ~215ms init, ~150ms detect, zero 7s GPU shader stall)
 * - Reads PoseLandmarkerResult.landmarks (Tasks Vision JS API) + real segmentationMasks
 * - Max 3 yielded passes (18% padded, side-mirrored, unpadded contrast) — early-exits on Pass 1
 * - Automatic server-side row-band RGB silhouette fallback if mask is ever sparse (Blocks 105-107)
 */

import { escapeHtml, showToast } from "/static/js/common.js";
import {
  ensureCameraLabels,
  listCameras,
  openVideoStream,
  pickDefaultDualPair,
  watchCameraHotPlug,
} from "/static/js/camera-manager.js";
import { FilesetResolver, PoseLandmarker } from "/static/vendor/mediapipe/vision_bundle.mjs";

const MIRROR_SWAP_MAP = {
  0: 0,
  1: 4, 4: 1, 2: 5, 5: 2, 3: 6, 6: 3,
  7: 8, 8: 7, 9: 10, 10: 9,
  11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15,
  17: 18, 18: 17, 19: 20, 20: 19, 21: 22, 22: 21,
  23: 24, 24: 23, 25: 26, 26: 25, 27: 28, 28: 27,
  29: 30, 30: 29, 31: 32, 32: 31,
};

const PREVIEW_SKELETON_EDGES = [
  [11, 12], [11, 23], [12, 24], [23, 24],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [27, 29], [27, 31],
  [24, 26], [26, 28], [28, 30], [28, 32],
];

const yieldToUI = (ms = 45) =>
  new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, ms)));

let filesetPromise = null;
let scanDetector = null;
let detectQueue = Promise.resolve();
let tinyBlankMaskBlob = null;

function withDetectorLock(fn) {
  const next = detectQueue.then(fn, fn);
  detectQueue = next.catch(() => {});
  return next;
}

async function getFileset() {
  if (!filesetPromise) {
    filesetPromise = FilesetResolver.forVisionTasks("/static/vendor/mediapipe/wasm");
  }
  return filesetPromise;
}

/**
 * Single fast PoseLandmarker with real silhouette segmentation (CPU XNNPACK avoids
 * WebGL shader compile stalls and Windows GPU segmentation FBO bugs).
 */
async function getScanDetector() {
  if (scanDetector) return scanDetector;
  const fileset = await getFileset();
  const make = (model, delegate, withMask) =>
    PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: model, delegate },
      runningMode: "IMAGE",
      numPoses: 1,
      minPoseDetectionConfidence: 0.15,
      minPosePresenceConfidence: 0.15,
      minTrackingConfidence: 0.15,
      outputSegmentationMasks: withMask,
    });

  try {
    scanDetector = await make("/models/pose_landmarker_full.task", "CPU", true);
  } catch (err) {
    console.warn("Full CPU detector failed, falling back to lite CPU:", err);
    scanDetector = await make("/models/pose_landmarker_lite.task", "CPU", true);
  }
  return scanDetector;
}

async function getPlaceholderMaskFile(view) {
  if (!tinyBlankMaskBlob) {
    const c = document.createElement("canvas");
    c.width = 8;
    c.height = 8;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, 8, 8);
    tinyBlankMaskBlob = await new Promise((resolve) => c.toBlob(resolve, "image/png"));
  }
  return new File([tinyBlankMaskBlob], `${view}_mask.png`, { type: "image/png" });
}

function loadImageOriented(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve({ img, width: img.naturalWidth, height: img.naturalHeight });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not decode image file. Use JPG, PNG, or WebP."));
    };
    img.src = url;
  });
}

/**
 * Downscale huge smartphone photos (12MP-48MP) ONCE off-main-thread via createImageBitmap
 * so photo uploads are just as fast & lightweight as webcam snaps (~90KB, <=960px).
 */
async function normalizeUploadedFile(file, maxSide = 960) {
  if (!file) return file;
  if (file.size <= 260_000) return file;
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    try {
      if (Math.max(bmp.width, bmp.height) <= maxSide && file.size <= 450_000) {
        return file;
      }
      const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
      const w = Math.max(16, Math.round(bmp.width * scale));
      const h = Math.max(16, Math.round(bmp.height * scale));
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      c.getContext("2d").drawImage(bmp, 0, 0, w, h);
      await yieldToUI(20);
      const blob = await new Promise((resolve) => c.toBlob(resolve, "image/jpeg", 0.89));
      if (!blob) return file;
      const cleanName = (file.name || "scan.jpg").replace(/\.[^.]+$/, "") + ".jpg";
      return new File([blob], cleanName, { type: "image/jpeg" });
    } finally {
      bmp.close?.();
    }
  } catch {
    return file;
  }
}

function sampleFastBorderColor(img) {
  const c = document.createElement("canvas");
  c.width = 16;
  c.height = 16;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, 16, 16);
  const d = ctx.getImageData(0, 0, 16, 16).data;
  let r = 0, g = 0, b = 0, n = 0;
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      if (y === 0 || x === 0 || x === 15) {
        const p = (y * 16 + x) * 4;
        r += d[p]; g += d[p + 1]; b += d[p + 2]; n++;
      }
    }
  }
  return n ? [Math.round(r / n), Math.round(g / n), Math.round(b / n)] : [32, 32, 36];
}

function buildFastPassCanvas(img, origW, origH, bgRgb, { maxSide = 512, padRatio = 0.16, mirrorX = false, enhance = false }) {
  const scale = Math.min(1, maxSide / Math.max(origW, origH));
  const drawW = Math.max(16, Math.round(origW * scale));
  const drawH = Math.max(16, Math.round(origH * scale));
  const padX = Math.round(drawW * padRatio);
  const padY = Math.round(drawH * padRatio);
  const cw = drawW + 2 * padX;
  const ch = drawH + 2 * padY;

  const canvas = document.createElement("canvas");
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = `rgb(${bgRgb[0]}, ${bgRgb[1]}, ${bgRgb[2]})`;
  ctx.fillRect(0, 0, cw, ch);

  ctx.save();
  if (enhance) {
    ctx.filter = "contrast(1.16) brightness(1.06)";
  }
  if (mirrorX) {
    ctx.translate(padX + drawW, padY);
    ctx.scale(-1, 1);
    ctx.drawImage(img, 0, 0, drawW, drawH);
  } else {
    ctx.drawImage(img, padX, padY, drawW, drawH);
  }
  ctx.restore();

  return { canvas, cw, ch, drawW, drawH, padX, padY };
}

function unmapLandmarks(rawLms, { cw, ch, drawW, drawH, padX, padY, mirrorX }, origW, origH) {
  const out = [];
  for (let idx = 0; idx < rawLms.length; idx++) {
    const srcIdx = mirrorX ? (MIRROR_SWAP_MAP[idx] ?? idx) : idx;
    const lm = rawLms[srcIdx];
    let u = ((lm.x * cw) - padX) / drawW;
    const v = ((lm.y * ch) - padY) / drawH;
    if (mirrorX) u = 1.0 - u;
    const vis = Math.max(0, Math.min(1, lm.visibility ?? 0.85));
    out.push({
      index: idx,
      x: u,
      y: v,
      z: lm.z || 0,
      visibility: vis,
      px: Math.max(0, Math.min(origW, u * origW)),
      py: Math.max(0, Math.min(origH, v * origH)),
    });
  }
  return out;
}

function scorePoseCandidate(lms, view = "front") {
  if (!lms || lms.length < 29) return { score: 0, visMean: 0, vSpan: 0, upright: false };
  const avgVis = (ids) => ids.reduce((s, i) => s + (lms[i]?.visibility ?? 0), 0) / ids.length;
  const leftVis = avgVis([11, 23, 25, 27, 29]);
  const rightVis = avgVis([12, 24, 26, 28, 30]);
  const coreVis = view === "side" ? Math.max(leftVis, rightVis) : 0.5 * (leftVis + rightVis);
  const headVis = lms[0]?.visibility ?? 0;

  const ys = lms.filter((l) => l.visibility >= 0.12).map((l) => Math.max(0, Math.min(1, l.y)));
  const vSpan = ys.length >= 2 ? (Math.max(...ys) - Math.min(...ys)) : 0;
  const headY = lms[0]?.y ?? 0.2;
  const hipY = 0.5 * ((lms[23]?.y ?? 0.55) + (lms[24]?.y ?? 0.55));
  const upright = hipY > headY + 0.06;

  const visMean = 0.82 * coreVis + 0.18 * headVis;
  const score = 0.55 * visMean + 0.35 * Math.min(1, vSpan / 0.65) + (upright ? 0.20 : -0.25);
  return { score, visMean, vSpan, upright };
}

function extractMaskCanvasFromResult(res, { cw, ch, drawW, drawH, padX, padY, mirrorX }) {
  if (!res?.segmentationMasks?.length) return { canvas: null, fgRatio: 0 };
  const mask = res.segmentationMasks[0];
  try {
    const mw = mask.width;
    const mh = mask.height;
    const floats = mask.getAsFloat32Array();
    const rawC = document.createElement("canvas");
    rawC.width = mw;
    rawC.height = mh;
    const rCtx = rawC.getContext("2d");
    const imgData = rCtx.createImageData(mw, mh);
    for (let i = 0; i < floats.length; i++) {
      const v = floats[i] >= 0.55 ? 255 : 0;
      const p = i * 4;
      imgData.data[p] = v;
      imgData.data[p + 1] = v;
      imgData.data[p + 2] = v;
      imgData.data[p + 3] = 255;
    }
    rCtx.putImageData(imgData, 0, 0);

    const sx = (padX / cw) * mw;
    const sy = (padY / ch) * mh;
    const sw = (drawW / cw) * mw;
    const sh = (drawH / ch) * mh;

    const outC = document.createElement("canvas");
    outC.width = drawW;
    outC.height = drawH;
    const oCtx = outC.getContext("2d", { willReadFrequently: true });
    oCtx.fillStyle = "#000";
    oCtx.fillRect(0, 0, drawW, drawH);
    oCtx.save();
    if (mirrorX) {
      oCtx.translate(drawW, 0);
      oCtx.scale(-1, 1);
    }
    oCtx.drawImage(rawC, sx, sy, sw, sh, 0, 0, drawW, drawH);
    oCtx.restore();

    const outD = oCtx.getImageData(0, 0, drawW, drawH).data;
    let white = 0;
    for (let i = 0; i < outD.length; i += 4) {
      if (outD[i] >= 128) white++;
    }
    return { canvas: outC, fgRatio: white / Math.max(drawW * drawH, 1) };
  } catch (err) {
    console.warn("Mask decode failed, falling back to server silhouette:", err);
    return { canvas: null, fgRatio: 0 };
  } finally {
    mask.close?.();
  }
}

async function compressImageForUpload(file, img, origW, origH, maxSide = 1280) {
  if (file.size < 750_000 && Math.max(origW, origH) <= 1400) return file;
  const scale = Math.min(1, maxSide / Math.max(origW, origH));
  const w = Math.max(16, Math.round(origW * scale));
  const h = Math.max(16, Math.round(origH * scale));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  c.getContext("2d").drawImage(img, 0, 0, w, h);
  const blob = await new Promise((resolve) => c.toBlob(resolve, "image/jpeg", 0.88));
  if (!blob) return file;
  const name = (file.name || "scan.jpg").replace(/\.[^.]+$/, "") + ".jpg";
  return new File([blob], name, { type: "image/jpeg" });
}

/**
 * Fast, Zero-Freeze Pose & Silhouette Extractor (~180–350ms per view).
 * Reads `res.landmarks` (Tasks Vision JS API) + `res.segmentationMasks`.
 */
async function extractPoseClient(file, view = "front", onProgress = null) {
  return withDetectorLock(async () => {
    const viewLabel = view === "front" ? "Front View" : "Side View";
    await yieldToUI(60);

    const { img, width: origW, height: origH } = await loadImageOriented(file);
    const bgRgb = sampleFastBorderColor(img);
    await yieldToUI(40);
    const detector = await getScanDetector();
    await yieldToUI(40);

    const passes = [
      { name: "Padded Full", maxSide: 360, padRatio: 0.14, mirrorX: false, enhance: false },
      { name: "Side-Mirrored", maxSide: 360, padRatio: 0.18, mirrorX: true, enhance: false },
      { name: "Unpadded Contrast", maxSide: 420, padRatio: 0.0, mirrorX: false, enhance: true },
    ];

    let best = null;
    for (let i = 0; i < passes.length; i++) {
      const cfg = passes[i];
      onProgress?.(`${viewLabel}: Pass ${i + 1}/3 (${cfg.name})...`);
      await yieldToUI(50);

      const geom = buildFastPassCanvas(img, origW, origH, bgRgb, cfg);
      let res;
      try {
        res = detector.detect(geom.canvas);
      } catch (err) {
        console.warn(`${viewLabel} Pass ${i + 1} detect error:`, err);
        continue;
      }

      // CRITICAL: @mediapipe/tasks-vision JS returns `res.landmarks`, NOT `res.poseLandmarks`!
      const rawPose = res?.landmarks?.[0] || res?.poseLandmarks?.[0];
      if (!rawPose?.length) {
        res?.segmentationMasks?.[0]?.close?.();
        continue;
      }

      const lms = unmapLandmarks(rawPose, { ...geom, mirrorX: cfg.mirrorX }, origW, origH);
      const metrics = scorePoseCandidate(lms, view);
      const maskRes = extractMaskCanvasFromResult(res, { ...geom, mirrorX: cfg.mirrorX });
      const hasRealMask = Boolean(maskRes.canvas && maskRes.fgRatio >= 0.02 && maskRes.fgRatio <= 0.85);

      if (!best || metrics.score > best.metrics.score) {
        best = {
          lms,
          metrics,
          maskCanvas: hasRealMask ? maskRes.canvas : null,
          maskSource: hasRealMask ? "mediapipe" : "server_fallback",
          passName: cfg.name,
        };
      }

      // Early exit immediately on first valid upright lock!
      if (metrics.upright && metrics.vSpan >= 0.25 && metrics.visMean >= 0.30) {
        break;
      }
    }

    if (!best) {
      throw new Error(
        `${viewLabel}: No full-body pose detected. Ensure head-to-heels are upright inside the photo with clear background contrast.`
      );
    }

    await yieldToUI(30);
    let maskFile;
    if (best.maskCanvas) {
      const mBlob = await new Promise((resolve) => best.maskCanvas.toBlob(resolve, "image/png"));
      maskFile = mBlob
        ? new File([mBlob], `${view}_mask.png`, { type: "image/png" })
        : await getPlaceholderMaskFile(view);
    } else {
      maskFile = await getPlaceholderMaskFile(view);
    }

    const uploadFile = await compressImageForUpload(file, img, origW, origH, 960);

    return {
      landmarks: best.lms,
      maskFile,
      uploadFile,
      imgWidth: origW,
      imgHeight: origH,
      passName: best.passName,
      maskSource: best.maskSource,
      visMean: best.metrics.visMean,
      vSpan: best.metrics.vSpan,
      upright: best.metrics.upright,
    };
  });
}

const state = {
  frontFile: null,
  sideFile: null,
  frontExtract: null,
  sideExtract: null,
  frontPromise: null,
  sidePromise: null,
  frontSeq: 0,
  sideSeq: 0,
  frontStream: null,
  sideStream: null,
  lastResult: null,
  frontMode: "annotated",
  sideMode: "annotated",
};

function getTimerSeconds() {
  const val = Number(document.getElementById("inTimer")?.value || 5);
  return Number.isFinite(val) && val >= 2 ? val : 5;
}

function updateSnapButtonLabels() {
  const sec = getTimerSeconds();
  const fBtn = document.getElementById("btnSnapFront");
  const sBtn = document.getElementById("btnSnapSide");
  const dBtn = document.getElementById("btnScanDualSnap");
  if (fBtn) fBtn.textContent = `Snap (${sec}s)`;
  if (sBtn) sBtn.textContent = `Snap (${sec}s)`;
  if (dBtn) dBtn.textContent = `Snap Both Views (${sec}s)`;
}

function setViewStatus(view, kind, text) {
  const cap = view === "front" ? "Front" : "Side";
  const el = document.getElementById(`status${cap}`);
  if (!el) return;
  if (!text) {
    el.className = "scan-status-pill hidden";
    el.textContent = "";
    return;
  }
  el.className = `scan-status-pill ${kind}`;
  el.textContent = text;
}

function clearSkeletonOverlay(view) {
  const cap = view === "front" ? "Front" : "Side";
  const canvas = document.getElementById(`ov${cap}`);
  if (!canvas) return;
  canvas.classList.add("hidden");
  canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
}

function drawSkeletonOverlay(view, ext) {
  const cap = view === "front" ? "Front" : "Side";
  const drop = document.getElementById(`drop${cap}`);
  const canvas = document.getElementById(`ov${cap}`);
  if (!drop || !canvas || !ext?.landmarks?.length) return;

  const rect = drop.getBoundingClientRect();
  const bw = Math.max(1, Math.round(rect.width));
  const bh = Math.max(1, Math.round(rect.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(bw * dpr);
  canvas.height = Math.round(bh * dpr);
  canvas.classList.remove("hidden");

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, bw, bh);

  const imgW = ext.imgWidth || bw;
  const imgH = ext.imgHeight || bh;
  const scale = Math.min(bw / imgW, bh / imgH);
  const rw = imgW * scale;
  const rh = imgH * scale;
  const ox = (bw - rw) / 2;
  const oy = (bh - rh) / 2;

  const toXY = (lm) => [ox + lm.x * rw, oy + lm.y * rh];
  const color = view === "front" ? "#d4ff00" : "#00f0ff";

  ctx.strokeStyle = color;
  ctx.lineWidth = 2.2;
  ctx.lineCap = "round";
  ctx.globalAlpha = 0.88;

  for (const [a, b] of PREVIEW_SKELETON_EDGES) {
    const la = ext.landmarks[a];
    const lb = ext.landmarks[b];
    if (!la || !lb || la.visibility < 0.15 || lb.visibility < 0.15) continue;
    const [x1, y1] = toXY(la);
    const [x2, y2] = toXY(lb);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  for (const lm of ext.landmarks) {
    if (lm.visibility < 0.18) continue;
    const [x, y] = toXY(lm);
    ctx.beginPath();
    ctx.arc(x, y, 3.0, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function triggerPrecheck(view, file) {
  const seqKey = `${view}Seq`;
  const seq = ++state[seqKey];
  state[`${view}Extract`] = null;
  clearSkeletonOverlay(view);
  setViewStatus(view, "scanning", "Locking pose & silhouette...");

  const p = extractPoseClient(file, view, (stepMsg) => {
    if (state[seqKey] === seq) setViewStatus(view, "scanning", stepMsg);
  })
    .then((ext) => {
      if (state[seqKey] !== seq) return ext;
      state[`${view}Extract`] = ext;
      drawSkeletonOverlay(view, ext);
      const visPct = Math.round(ext.visMean * 100);
      const spanPct = Math.round(ext.vSpan * 100);
      const maskTag = ext.maskSource === "mediapipe" ? " · real mask" : " · RGB mask";
      if (ext.vSpan < 0.40 || ext.visMean < 0.42) {
        setViewStatus(view, "warn", `⚠ Pose Locked (${visPct}% vis · ${spanPct}% frame${maskTag})`);
      } else {
        setViewStatus(view, "ready", `✓ Pose Locked · 33 joints · ${visPct}% vis (${ext.passName}${maskTag})`);
      }
      return ext;
    })
    .catch((err) => {
      if (state[seqKey] === seq) setViewStatus(view, "error", `✕ ${err.message}`);
      throw err;
    });

  p.catch(() => {});
  state[`${view}Promise`] = p;
  return p;
}

function setupCaptureBay(view) {
  const cap = view === "front" ? "Front" : "Side";
  const drop = document.getElementById(`drop${cap}`);
  const fileIn = document.getElementById(`file${cap}`);
  const video = document.getElementById(`vid${cap}`);
  const preview = document.getElementById(`prev${cap}`);
  const ph = document.getElementById(`ph${cap}`);
  const guide = document.getElementById(`guide${cap}`);
  const btnCam = document.getElementById(`btnCam${cap}`);
  const btnSnap = document.getElementById(`btnSnap${cap}`);
  const cd = document.getElementById(`cd${cap}`);

  async function setFile(rawFile, fromPicker = false) {
    if (!rawFile) return;
    stopCam(view);
    clearSkeletonOverlay(view);
    setViewStatus(view, "scanning", "Preparing image...");

    // Let OS file dialog close and Chrome paint before decoding high-res smartphone photos
    await yieldToUI(fromPicker ? 140 : 30);
    const file = await normalizeUploadedFile(rawFile, 960);

    if (view === "front") state.frontFile = file;
    else state.sideFile = file;

    if (preview.dataset.objUrl) URL.revokeObjectURL(preview.dataset.objUrl);
    const objUrl = URL.createObjectURL(file);
    preview.dataset.objUrl = objUrl;
    preview.src = objUrl;
    preview.classList.remove("hidden");
    ph.classList.add("hidden");
    guide?.classList.add("hidden");

    await yieldToUI(40);
    triggerPrecheck(view, file);
  }

  drop.addEventListener("click", (e) => {
    if (e.target.closest("button") || state[`${view}Stream`]) return;
    fileIn.value = "";
    fileIn.click();
  });
  fileIn.addEventListener("change", () => {
    if (fileIn.files?.[0]) setFile(fileIn.files[0], true);
  });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragover"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    if (e.dataTransfer?.files?.[0]) setFile(e.dataTransfer.files[0], true);
  });

  btnCam.addEventListener("click", async () => {
    if (state[`${view}Stream`]) {
      stopCam(view);
      return;
    }
    try {
      const stream = await navigator.mediaDevices
        .getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
        .catch(() => navigator.mediaDevices.getUserMedia({ video: true, audio: false }));
      state[`${view}Stream`] = stream;
      video.srcObject = stream;
      video.classList.remove("hidden");
      preview.classList.add("hidden");
      clearSkeletonOverlay(view);
      ph.classList.add("hidden");
      guide?.classList.remove("hidden");
      btnSnap.classList.remove("hidden");
      updateSnapButtonLabels();
      btnCam.textContent = "Close";
      setViewStatus(view, "ready", "Camera live — stand inside the dashed head-to-heel guide and click Snap.");
      await video.play();
    } catch (err) {
      showToast(`Camera error: ${err.message}`);
    }
  });

  btnSnap.addEventListener("click", () => {
    if (!state[`${view}Stream`]) return;
    let n = getTimerSeconds();
    cd.textContent = String(n);
    cd.classList.remove("hidden");
    btnSnap.disabled = true;
    const t = setInterval(() => {
      n -= 1;
      if (n > 0) {
        cd.textContent = String(n);
      } else {
        clearInterval(t);
        cd.classList.add("hidden");
        btnSnap.disabled = false;
        const c = document.createElement("canvas");
        c.width = video.videoWidth || 640;
        c.height = video.videoHeight || 480;
        c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
        c.toBlob((blob) => {
          if (!blob) return;
          setFile(new File([blob], `${view}_capture.jpg`, { type: "image/jpeg" }));
          showToast(`${cap} view captured.`);
        }, "image/jpeg", 0.90);
      }
    }, 950);
  });
}

function stopCam(view) {
  const cap = view === "front" ? "Front" : "Side";
  const stream = state[`${view}Stream`];
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    state[`${view}Stream`] = null;
  }
  document.getElementById(`vid${cap}`)?.classList.add("hidden");
  document.getElementById(`guide${cap}`)?.classList.add("hidden");
  document.getElementById(`btnSnap${cap}`)?.classList.add("hidden");
  const btn = document.getElementById(`btnCam${cap}`);
  if (btn) btn.textContent = "Use Webcam";
  if (!state[`${view}File`]) {
    clearSkeletonOverlay(view);
    document.getElementById(`ph${cap}`)?.classList.remove("hidden");
    setViewStatus(view, "", "");
  } else {
    document.getElementById(`prev${cap}`)?.classList.remove("hidden");
    if (state[`${view}Extract`]) drawSkeletonOverlay(view, state[`${view}Extract`]);
  }
}

function showErr(msg) {
  const el = document.getElementById("scanErr");
  if (!msg) { el.classList.add("hidden"); el.textContent = ""; }
  else { el.textContent = msg; el.classList.remove("hidden"); }
}

function persistScanLocal(data) {
  try {
    const compact = { ...data, annotated_front_b64: null, annotated_side_b64: null, silhouette_front_b64: null, silhouette_side_b64: null };
    localStorage.setItem("fitform_last_scan", JSON.stringify(compact));
  } catch { /* ignore quota */ }
}

async function resolveExtraction(view, btn) {
  if (state[`${view}Extract`]) return state[`${view}Extract`];
  if (state[`${view}Promise`]) {
    btn.textContent = `Locking ${view === "front" ? "Front" : "Side"} Pose...`;
    return await state[`${view}Promise`];
  }
  const file = view === "front" ? state.frontFile : state.sideFile;
  return await triggerPrecheck(view, file);
}

async function runRealScan(e) {
  e.preventDefault();
  showErr("");
  if (!state.frontFile || !state.sideFile) {
    showErr("Provide BOTH Front & Side photos (or click Athletic Demo above to preview instantly).");
    return;
  }
  const btn = document.getElementById("btnRunScan");
  btn.disabled = true;
  btn.textContent = "Locking Landmarks...";
  try {
    const frontExt = await resolveExtraction("front", btn);
    const sideExt = await resolveExtraction("side", btn);
    btn.textContent = "Computing Ellipses & IFIS...";

    const fd = new FormData();
    fd.append("height_cm", document.getElementById("inHeight").value);
    fd.append("weight_kg", document.getElementById("inWeight").value);
    fd.append("sex", document.getElementById("inSex").value);
    fd.append("front_landmarks_json", JSON.stringify(frontExt.landmarks));
    fd.append("side_landmarks_json", JSON.stringify(sideExt.landmarks));
    fd.append("front_image", frontExt.uploadFile);
    fd.append("side_image", sideExt.uploadFile);
    fd.append("front_mask", frontExt.maskFile);
    fd.append("side_mask", sideExt.maskFile);

    const res = await fetch("/api/anthropometry/analyze-extracted", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Body scan failed.");
    persistScanLocal(data);
    renderResults(data);
    showToast("Dual-view body scan complete.");
  } catch (err) {
    showErr(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Body Scan →";
  }
}

async function runPreset(profile) {
  showErr("");
  const fd = new FormData();
  fd.append("height_cm", document.getElementById("inHeight").value);
  fd.append("weight_kg", document.getElementById("inWeight").value);
  fd.append("sex", document.getElementById("inSex").value);
  fd.append("profile", profile);
  const res = await fetch("/api/anthropometry/demo", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) { showErr(data.detail || "Demo failed."); return; }
  persistScanLocal(data);
  renderResults(data);
  showToast(`Loaded ${profile.replace("_", " ")} body scan.`);
}

function renderResults(data) {
  state.lastResult = data;
  const sec = document.getElementById("scanResults");
  sec.classList.remove("hidden");

  const ifis = data.ifis;
  const hero = document.getElementById("verdictHero");
  hero.className = "verdict-hero";
  if (ifis.recapture_recommended) hero.classList.add("danger");
  else if (ifis.low_confidence_flag || ifis.atanassov_score < 0) hero.classList.add("warning");

  document.getElementById("verdictTitle").textContent = ifis.classification;
  document.getElementById("verdictSummary").textContent = ifis.summary;
  document.getElementById("kpiFitness").textContent = `${ifis.fitness_index.toFixed(0)}/100`;
  document.getElementById("kpiConfidence").textContent = `${ifis.confidence_percent.toFixed(0)}%`;
  document.getElementById("kpiPi").textContent = ifis.aggregate_pi.toFixed(2);

  document.getElementById("circStrip").innerHTML = ["shoulder", "waist", "hip"].map((k) => {
    const m = data.measurements[k];
    return `
      <div class="circ-card ${k}">
        <div class="mono-tag">${k} circumference${m.arm_isolation_applied ? " · arm-isolated" : ""}</div>
        <div class="circ-big">${m.circumference_cm.toFixed(1)} <span style="font-size:1.3rem;color:var(--muted);">CM</span></div>
        <div class="mono-tag">${m.circumference_in.toFixed(1)} in &middot; W ${m.front_width_cm.toFixed(1)} cm &times; D ${m.side_depth_cm.toFixed(1)} cm</div>
      </div>`;
  }).join("");

  const idx = data.indices;
  document.getElementById("indicesStrip").innerHTML = [idx.bmi, idx.whr, idx.whtr, idx.absi, idx.v_taper].map((item) => `
    <div class="idx-card">
      <div class="code">${escapeHtml(item.code)}</div>
      <div class="num">${item.value}</div>
      <div class="cat">${escapeHtml(item.category)}</div>
      <div class="ref">${escapeHtml(item.reference_range)}</div>
    </div>`).join("");

  document.getElementById("scanDisclaimer").textContent = idx.disclaimer;

  updateImages();
  document.getElementById("metaFront").textContent = `α_F = ${data.alpha_front_cm_per_px.toFixed(4)} cm/px · Span ${data.front_quality.span_px.toFixed(0)} px · Vis ${Math.round(data.front_quality.landmark_visibility * 100)}%`;
  document.getElementById("metaSide").textContent = `α_S = ${data.alpha_side_cm_per_px.toFixed(4)} cm/px · Span ${data.side_quality.span_px.toFixed(0)} px · Vis ${Math.round(data.side_quality.landmark_visibility * 100)}%`;

  drawEllipses(data.measurements);

  document.getElementById("ifisTripletsBox").innerHTML = ifis.triplets.map((t) => `
    <div style="background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:12px;">
      <div style="display:flex;justify-content:space-between;font-size:0.86rem;">
        <strong>${escapeHtml(t.metric)} (${t.value})</strong>
        <span class="mono-tag">&mu;=${t.mu.toFixed(2)} &middot; &nu;=${t.nu.toFixed(2)} &middot; &pi;=${t.pi.toFixed(2)}</span>
      </div>
      <div class="ifis-bar">
        <div class="ifis-mu" style="width:${(t.mu * 100).toFixed(1)}%"></div>
        <div class="ifis-nu" style="width:${(t.nu * 100).toFixed(1)}%"></div>
        <div class="ifis-pi" style="width:${(t.pi * 100).toFixed(1)}%"></div>
      </div>
      <div class="mono-tag">${escapeHtml(t.interpretation)}</div>
    </div>`).join("");

  const uBox = document.getElementById("uncertaintyBox");
  uBox.innerHTML = ifis.uncertainty_factors.length
    ? ifis.uncertainty_factors.map((u) => `<div class="alert-err" style="margin:0;">${escapeHtml(u)}</div>`).join("")
    : `<div style="padding:12px;border-radius:10px;background:rgba(0,229,143,0.1);border:1px solid rgba(0,229,143,0.35);color:#7ef5c4;font-size:0.86rem;">High clarity &amp; full head-to-heel framing verified. Hesitation margin &pi; is minimal.</div>`;

  document.getElementById("aggMathBox").innerHTML = `
    <div>&mu;_agg: <strong>${ifis.aggregate_mu.toFixed(4)}</strong></div>
    <div>&nu;_agg: <strong>${ifis.aggregate_nu.toFixed(4)}</strong></div>
    <div>&pi;_agg: <strong>${ifis.aggregate_pi.toFixed(4)}</strong></div>
    <div>&mu;+&nu;+&pi;: <strong>${(ifis.aggregate_mu + ifis.aggregate_nu + ifis.aggregate_pi).toFixed(4)}</strong></div>
    <div>Score (&mu;&minus;&nu;): <strong>${ifis.atanassov_score.toFixed(4)}</strong></div>
    <div>Accuracy (&mu;+&nu;): <strong>${ifis.accuracy_degree.toFixed(4)}</strong></div>
  `;

  sec.scrollIntoView({ behavior: "smooth", block: "start" });
}

function updateImages() {
  if (!state.lastResult) return;
  document.getElementById("resFrontImg").src = state.frontMode === "annotated" ? state.lastResult.annotated_front_b64 : state.lastResult.silhouette_front_b64;
  document.getElementById("resSideImg").src = state.sideMode === "annotated" ? state.lastResult.annotated_side_b64 : state.lastResult.silhouette_side_b64;
}

function drawEllipses(meas) {
  const c = document.getElementById("ellipseCanvas");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, cx = W / 2, cy = H / 2 + 8;
  ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(18, cy); ctx.lineTo(W - 18, cy);
  ctx.moveTo(cx, 28); ctx.lineTo(cx, H - 18);
  ctx.stroke();
  ctx.setLineDash([]);

  const maxA = Math.max(meas.shoulder.semi_axis_a_cm, meas.waist.semi_axis_a_cm, meas.hip.semi_axis_a_cm, 10);
  const maxB = Math.max(meas.shoulder.semi_axis_b_cm, meas.waist.semi_axis_b_cm, meas.hip.semi_axis_b_cm, 10);
  const sc = Math.min((W * 0.42) / maxA, (H * 0.36) / maxB);

  [
    { k: "shoulder", col: "#00f0ff", fill: "rgba(0,240,255,0.09)" },
    { k: "hip", col: "#ff2e55", fill: "rgba(255,46,85,0.1)" },
    { k: "waist", col: "#d4ff00", fill: "rgba(212,255,0,0.12)" },
  ].forEach(({ k, col, fill }, i) => {
    const m = meas[k];
    ctx.beginPath();
    ctx.ellipse(cx, cy, m.semi_axis_a_cm * sc, m.semi_axis_b_cm * sc, 0, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.6;
    ctx.stroke();

    ctx.fillStyle = col;
    ctx.fillRect(16 + i * 115, 14, 12, 4);
    ctx.font = "600 11px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#e5e7eb";
    ctx.fillText(k.toUpperCase(), 34 + i * 115, 20);
  });
}

async function refreshScanDualButton(notify = false) {
  const cams = await listCameras();
  const btnSync = document.getElementById("btnScanDualSync");
  if (!btnSync) return;
  if (cams.length >= 2) {
    btnSync.classList.remove("hidden");
    if (notify) showToast("USB webcam detected — Dual-Cam Live Sync is ready for Front + Side Body Scan!");
  } else {
    btnSync.classList.add("hidden");
    document.getElementById("btnScanDualSnap")?.classList.add("hidden");
  }
}

async function startDualScanCameras() {
  try {
    const cams = await ensureCameraLabels();
    if (cams.length < 2) {
      showToast("Connect an external USB webcam alongside your laptop camera for Dual-Cam Sync.");
      return;
    }
    const { frontId, sideId } = pickDefaultDualPair(cams);
    stopCam("front");
    stopCam("side");

    const fStream = await openVideoStream(frontId, { dualMode: true, strictDeviceId: true });
    const sStream = await openVideoStream(sideId, { dualMode: true, strictDeviceId: true });
    state.frontStream = fStream;
    state.sideStream = sStream;

    for (const [view, stream] of [["Front", fStream], ["Side", sStream]]) {
      const vid = document.getElementById(`vid${view}`);
      vid.srcObject = stream;
      vid.classList.remove("hidden");
      document.getElementById(`prev${view}`).classList.add("hidden");
      clearSkeletonOverlay(view.toLowerCase());
      document.getElementById(`ph${view}`).classList.add("hidden");
      document.getElementById(`guide${view}`)?.classList.remove("hidden");
      document.getElementById(`btnSnap${view}`).classList.remove("hidden");
      document.getElementById(`btnCam${view}`).textContent = "Close";
      await vid.play();
    }
    updateSnapButtonLabels();
    document.getElementById("btnScanDualSnap")?.classList.remove("hidden");
    showToast(`Both Laptop Front & USB Side cameras live! Click 'Snap Both Views (${getTimerSeconds()}s)'.`);
  } catch (err) {
    showToast(`Dual-Cam sync failed: ${err.message}`);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  setupCaptureBay("front");
  setupCaptureBay("side");
  updateSnapButtonLabels();
  refreshScanDualButton(false);
  watchCameraHotPlug(() => refreshScanDualButton(true));

  document.getElementById("inTimer")?.addEventListener("change", updateSnapButtonLabels);

  window.addEventListener("resize", () => {
    if (state.frontExtract) drawSkeletonOverlay("front", state.frontExtract);
    if (state.sideExtract) drawSkeletonOverlay("side", state.sideExtract);
  });

  document.getElementById("btnScanDualSync")?.addEventListener("click", startDualScanCameras);
  document.getElementById("btnScanDualSnap")?.addEventListener("click", () => {
    document.getElementById("btnSnapFront")?.click();
    document.getElementById("btnSnapSide")?.click();
  });

  document.getElementById("scanForm")?.addEventListener("submit", runRealScan);
  document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => runPreset(b.dataset.preset)));

  document.querySelectorAll("#segFront .seg-item").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#segFront .seg-item").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.frontMode = b.dataset.mode;
      updateImages();
    });
  });
  document.querySelectorAll("#segSide .seg-item").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#segSide .seg-item").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.sideMode = b.dataset.mode;
      updateImages();
    });
  });
});
