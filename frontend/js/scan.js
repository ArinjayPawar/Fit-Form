/* FitForm Dual-View Body Scan & IFIS Page
 * Bulletproof Multi-Pass MediaPipe Pose + Silhouette Engine (CPU-Primary WASM,
 * EXIF-aware, ambient padding, contrast boost, side-profile mirror, lite fallback,
 * orientation recovery, and pose-guided silhouette repair) + Python Blocks 105-107.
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

let filesetPromise = null;
const detectorPool = new Map();
let detectQueue = Promise.resolve();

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

async function getPoseDetector({ variant = "full", delegate = "CPU", withMask = true, minConf = 0.10 } = {}) {
  const key = `${variant}_${delegate}_${withMask ? "mask" : "nomask"}`;
  if (detectorPool.has(key)) return detectorPool.get(key);

  const fileset = await getFileset();
  const modelAssetPath = variant === "lite"
    ? "/models/pose_landmarker_lite.task"
    : "/models/pose_landmarker_full.task";

  const make = (del) =>
    PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath, delegate: del },
      runningMode: "IMAGE",
      numPoses: 1,
      minPoseDetectionConfidence: minConf,
      minPosePresenceConfidence: minConf,
      minTrackingConfidence: minConf,
      outputSegmentationMasks: withMask,
    });

  let detector;
  try {
    detector = await make(delegate);
  } catch {
    const alt = delegate === "CPU" ? "GPU" : "CPU";
    detector = await make(alt);
  }
  detectorPool.set(key, detector);
  return detector;
}

/**
 * Load image via HTMLImageElement so the browser natively applies EXIF orientation.
 */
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

function makeRotatedCanvas(img, origW, origH, rotDeg = 0, maxDim = 1400) {
  const scale = Math.min(1, maxDim / Math.max(origW, origH));
  const w = Math.max(16, Math.round(origW * scale));
  const h = Math.max(16, Math.round(origH * scale));
  const c = document.createElement("canvas");
  const ctx = c.getContext("2d");

  if (rotDeg === 90) {
    c.width = h;
    c.height = w;
    ctx.translate(h, 0);
    ctx.rotate(Math.PI / 2);
    ctx.drawImage(img, 0, 0, w, h);
  } else if (rotDeg === 270) {
    c.width = h;
    c.height = w;
    ctx.translate(0, w);
    ctx.rotate(-Math.PI / 2);
    ctx.drawImage(img, 0, 0, w, h);
  } else {
    c.width = w;
    c.height = h;
    ctx.drawImage(img, 0, 0, w, h);
  }
  return c;
}

function sampleAmbientBorderColor(srcCanvas) {
  const sw = 48;
  const sh = 48;
  const tiny = document.createElement("canvas");
  tiny.width = sw;
  tiny.height = sh;
  const tCtx = tiny.getContext("2d", { willReadFrequently: true });
  tCtx.drawImage(srcCanvas, 0, 0, sw, sh);
  const data = tCtx.getImageData(0, 0, sw, sh).data;

  const rs = [];
  const gs = [];
  const bs = [];
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      if (y < 2 || x < 2 || x >= sw - 2) {
        const p = (y * sw + x) * 4;
        rs.push(data[p]);
        gs.push(data[p + 1]);
        bs.push(data[p + 2]);
      }
    }
  }
  const med = (arr) => {
    arr.sort((a, b) => a - b);
    return arr[Math.floor(arr.length / 2)] ?? 32;
  };
  return [med(rs), med(gs), med(bs)];
}

/**
 * Pure-JS percentile contrast stretch + dim-room gamma boost (works identically across all browsers).
 */
function enhanceCanvasLighting(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = imgData.data;
  const hist = new Uint32Array(256);
  let lumaSum = 0;
  const nPx = canvas.width * canvas.height;

  for (let i = 0; i < d.length; i += 4) {
    const lum = (77 * d[i] + 150 * d[i + 1] + 29 * d[i + 2]) >> 8;
    hist[lum]++;
    lumaSum += lum;
  }

  const lowTarget = Math.floor(nPx * 0.02);
  const highTarget = Math.floor(nPx * 0.98);
  let acc = 0;
  let pLow = 0;
  let pHigh = 255;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= lowTarget) { pLow = v; break; }
  }
  acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= highTarget) { pHigh = v; break; }
  }

  const range = Math.max(18, pHigh - pLow);
  const meanLuma = lumaSum / Math.max(nPx, 1);
  const gamma = meanLuma < 115 ? 0.84 : (meanLuma > 195 ? 1.12 : 0.96);

  const lut = new Uint8ClampedArray(256);
  for (let v = 0; v < 256; v++) {
    let norm = (v - pLow) / range;
    norm = Math.max(0, Math.min(1, norm));
    norm = Math.pow(norm, gamma);
    lut[v] = Math.round(norm * 246 + 5);
  }
  for (let i = 0; i < d.length; i += 4) {
    d[i] = lut[d[i]];
    d[i + 1] = lut[d[i + 1]];
    d[i + 2] = lut[d[i + 2]];
  }
  ctx.putImageData(imgData, 0, 0);
}

function buildPassCanvas(srcCanvas, { maxSide = 640, padRatio = 0.18, mirrorX = false, enhance = false }) {
  const srcW = srcCanvas.width;
  const srcH = srcCanvas.height;
  const scale = Math.min(1, maxSide / Math.max(srcW, srcH));
  const drawW = Math.max(16, Math.round(srcW * scale));
  const drawH = Math.max(16, Math.round(srcH * scale));
  const padX = Math.round(drawW * padRatio);
  const padY = Math.round(drawH * padRatio);
  const cw = drawW + 2 * padX;
  const ch = drawH + 2 * padY;

  const [ar, ag, ab] = sampleAmbientBorderColor(srcCanvas);
  const passCanvas = document.createElement("canvas");
  passCanvas.width = cw;
  passCanvas.height = ch;
  const ctx = passCanvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = `rgb(${ar}, ${ag}, ${ab})`;
  ctx.fillRect(0, 0, cw, ch);

  ctx.save();
  if (mirrorX) {
    ctx.translate(padX + drawW, padY);
    ctx.scale(-1, 1);
    ctx.drawImage(srcCanvas, 0, 0, drawW, drawH);
  } else {
    ctx.drawImage(srcCanvas, padX, padY, drawW, drawH);
  }
  ctx.restore();

  if (enhance) {
    enhanceCanvasLighting(passCanvas);
  }

  return { passCanvas, cw, ch, drawW, drawH, padX, padY };
}

function unmapLandmarks(rawLms, { cw, ch, drawW, drawH, padX, padY, mirrorX }, srcW, srcH) {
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
      px: Math.max(0, Math.min(srcW, u * srcW)),
      py: Math.max(0, Math.min(srcH, v * srcH)),
    });
  }
  return out;
}

function scorePoseCandidate(lms, view = "front") {
  if (!lms || lms.length < 29) return { score: 0, visMean: 0, vSpan: 0, upright: false };
  const byIdx = (i) => lms[i];
  const avgVis = (ids) => ids.reduce((s, i) => s + (byIdx(i)?.visibility ?? 0), 0) / ids.length;

  const leftVis = avgVis([11, 23, 25, 27, 29]);
  const rightVis = avgVis([12, 24, 26, 28, 30]);
  const coreVis = view === "side"
    ? Math.max(leftVis, rightVis)
    : 0.5 * (leftVis + rightVis);
  const headVis = byIdx(0)?.visibility ?? 0;

  const ys = lms
    .filter((l) => l.visibility >= 0.12)
    .map((l) => Math.max(0, Math.min(1, l.y)));
  const vSpan = ys.length >= 2 ? (Math.max(...ys) - Math.min(...ys)) : 0;

  const headY = byIdx(0)?.y ?? 0.2;
  const hipY = 0.5 * ((byIdx(23)?.y ?? 0.55) + (byIdx(24)?.y ?? 0.55));
  const upright = hipY > headY + 0.08;
  const uprightBonus = upright ? 0.22 : -0.35;

  const visMean = 0.82 * coreVis + 0.18 * headVis;
  const score = 0.55 * visMean + 0.35 * Math.min(1, vSpan / 0.65) + uprightBonus;
  return { score, visMean, vSpan, upright };
}

function extractMaskCanvasFromResult(res, { cw, ch, drawW, drawH, padX, padY, mirrorX }) {
  if (!res.segmentationMasks?.length) return { canvas: null, fgRatio: 0 };
  const mask = res.segmentationMasks[0];
  try {
    const mw = mask.width;
    const mh = mask.height;
    const floats = mask.getAsFloat32Array();
    const rawCanvas = document.createElement("canvas");
    rawCanvas.width = mw;
    rawCanvas.height = mh;
    const rCtx = rawCanvas.getContext("2d");
    const imgData = rCtx.createImageData(mw, mh);
    for (let i = 0; i < floats.length; i++) {
      const v = floats[i] >= 0.36 ? 255 : 0;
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

    const outCanvas = document.createElement("canvas");
    outCanvas.width = drawW;
    outCanvas.height = drawH;
    const oCtx = outCanvas.getContext("2d", { willReadFrequently: true });
    oCtx.fillStyle = "#000";
    oCtx.fillRect(0, 0, drawW, drawH);
    oCtx.save();
    if (mirrorX) {
      oCtx.translate(drawW, 0);
      oCtx.scale(-1, 1);
    }
    oCtx.drawImage(rawCanvas, sx, sy, sw, sh, 0, 0, drawW, drawH);
    oCtx.restore();

    const outData = oCtx.getImageData(0, 0, drawW, drawH).data;
    let white = 0;
    const total = drawW * drawH;
    for (let i = 0; i < outData.length; i += 4) {
      if (outData[i] >= 128) white++;
    }
    return { canvas: outCanvas, fgRatio: white / Math.max(total, 1) };
  } catch {
    return { canvas: null, fgRatio: 0 };
  } finally {
    mask.close?.();
  }
}

/**
 * Smart client-side Pose-Guided + Background-Color Silhouette Synthesizer
 * Used automatically whenever MediaPipe's segmentation head is unavailable or returns a blank mask.
 */
function synthesizePoseGuidedMaskCanvas(srcCanvas, lms, view = "front") {
  const maxSide = 480;
  const sc = Math.min(1, maxSide / Math.max(srcCanvas.width, srcCanvas.height));
  const w = Math.max(32, Math.round(srcCanvas.width * sc));
  const h = Math.max(32, Math.round(srcCanvas.height * sc));

  const rgbC = document.createElement("canvas");
  rgbC.width = w;
  rgbC.height = h;
  const rgbCtx = rgbC.getContext("2d", { willReadFrequently: true });
  rgbCtx.drawImage(srcCanvas, 0, 0, w, h);
  const rgbData = rgbCtx.getImageData(0, 0, w, h).data;

  const pt = (idx) => {
    const l = lms[idx];
    return l ? { x: l.x * w, y: l.y * h, v: l.visibility } : null;
  };
  const avgPt = (ids) => {
    const valid = ids.map(pt).filter((p) => p && p.v >= 0.12);
    const list = valid.length ? valid : ids.map(pt).filter(Boolean);
    if (!list.length) return { x: w * 0.5, y: h * 0.5 };
    return {
      x: list.reduce((s, p) => s + p.x, 0) / list.length,
      y: list.reduce((s, p) => s + p.y, 0) / list.length,
    };
  };

  const visYs = lms.filter((l) => l.visibility >= 0.12).map((l) => Math.max(0, Math.min(h, l.y * h)));
  const span = visYs.length >= 2 ? Math.max(0.25 * h, Math.max(...visYs) - Math.min(...visYs)) : 0.8 * h;
  const sh = avgPt([11, 12]);
  const hp = avgPt([23, 24]);
  const head = avgPt([0, 2, 5, 7, 8]);
  const torsoH = Math.max(hp.y - sh.y, 0.18 * span);

  const p11 = pt(11), p12 = pt(12), p23 = pt(23), p24 = pt(24);
  const shHalf = (view === "front" && p11 && p12)
    ? Math.max(Math.abs(p11.x - p12.x) * 0.68, 0.10 * span)
    : (view === "side" ? 0.11 * span : 0.13 * span);
  const hpHalf = (view === "front" && p23 && p24)
    ? Math.max(Math.abs(p23.x - p24.x) * 0.72, 0.08 * span)
    : (view === "side" ? 0.095 * span : 0.11 * span);

  const drawBody = (mult) => {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = "#fff";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    const headRx = Math.max(7, (view === "front" ? 0.055 : 0.065) * span * mult);
    const headRy = Math.max(9, 0.072 * span * mult);
    ctx.beginPath();
    ctx.ellipse(head.x, head.y, headRx, headRy, 0, 0, Math.PI * 2);
    ctx.fill();

    // Neck
    ctx.lineWidth = Math.max(6, 0.065 * span * mult);
    ctx.beginPath();
    ctx.moveTo(head.x, head.y + headRy * 0.5);
    ctx.lineTo(sh.x, sh.y);
    ctx.stroke();

    // Torso
    const swM = shHalf * mult;
    const hwM = hpHalf * mult;
    const wwM = Math.min(swM, hwM) * (mult > 1 ? 0.94 : 0.86);
    const yWa = sh.y + 0.62 * torsoH;
    const xWa = sh.x + 0.62 * (hp.x - sh.x);
    ctx.beginPath();
    ctx.moveTo(sh.x - swM, sh.y - 0.02 * span);
    ctx.lineTo(sh.x + swM, sh.y - 0.02 * span);
    ctx.lineTo(xWa + wwM, yWa);
    ctx.lineTo(hp.x + hwM, hp.y + 0.03 * span);
    ctx.lineTo(hp.x - hwM, hp.y + 0.03 * span);
    ctx.lineTo(xWa - wwM, yWa);
    ctx.closePath();
    ctx.fill();

    // Limbs
    const edges = [
      [11, 13, 0.042], [13, 15, 0.034],
      [12, 14, 0.042], [14, 16, 0.034],
      [23, 25, 0.066], [25, 27, 0.048], [27, 29, 0.04], [27, 31, 0.04],
      [24, 26, 0.066], [26, 28, 0.048], [28, 30, 0.04], [28, 32, 0.04],
    ];
    for (const [a, b, wf] of edges) {
      const pa = pt(a), pb = pt(b);
      if (pa && pb && pa.v >= 0.12 && pb.v >= 0.12) {
        ctx.lineWidth = Math.max(5, wf * span * mult * 1.45);
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
    }
    return ctx.getImageData(0, 0, w, h).data;
  };

  const corridor = drawBody(1.52);
  const core = drawBody(0.84);

  // Sample background border outside corridor
  const bx = Math.max(4, Math.round(w * 0.08));
  const by = Math.max(4, Math.round(h * 0.05));
  const bgR = [], bgG = [], bgB = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (x < bx || x >= w - bx || y < by) {
        const p = (y * w + x) * 4;
        if (corridor[p] < 128) {
          bgR.push(rgbData[p]);
          bgG.push(rgbData[p + 1]);
          bgB.push(rgbData[p + 2]);
        }
      }
    }
  }
  const med = (arr) => {
    if (!arr.length) return 128;
    arr.sort((a, b) => a - b);
    return arr[Math.floor(arr.length / 2)];
  };
  const mr = med(bgR), mg = med(bgG), mb = med(bgB);

  const dists = [];
  for (let i = 0; i < bgR.length; i++) {
    dists.push(Math.hypot(bgR[i] - mr, bgG[i] - mg, bgB[i] - mb));
  }
  const mad = dists.length ? med(dists) : 12;
  const thresh = Math.max(22, Math.min(62, 2.6 * mad + 18));

  const outC = document.createElement("canvas");
  outC.width = w;
  outC.height = h;
  const outCtx = outC.getContext("2d");
  const outImg = outCtx.createImageData(w, h);
  let white = 0;
  for (let i = 0; i < outImg.data.length; i += 4) {
    const inCore = core[i] >= 128;
    const inCorr = corridor[i] >= 128;
    const dist = Math.hypot(rgbData[i] - mr, rgbData[i + 1] - mg, rgbData[i + 2] - mb);
    const fg = inCore || (inCorr && dist >= thresh);
    const v = fg ? 255 : 0;
    if (fg) white++;
    outImg.data[i] = v;
    outImg.data[i + 1] = v;
    outImg.data[i + 2] = v;
    outImg.data[i + 3] = 255;
  }
  outCtx.putImageData(outImg, 0, 0);
  return { canvas: outC, fgRatio: white / Math.max(w * h, 1) };
}

/**
 * Bulletproof 8-Pass Multi-Strategy Pose & Silhouette Extractor (CPU-Primary WASM).
 * Handles tight framing, 90° side profiles, dim/flat lighting, stripped EXIF rotations,
 * and Windows WebGL segmentation driver quirks cleanly.
 */
async function extractPoseAndMaskClient(file, view = "front", onProgress = null) {
  return withDetectorLock(async () => {
    const viewLabel = view === "front" ? "Front View" : "Side View";
    const { img, width: origW, height: origH } = await loadImageOriented(file);
    const baseCanvas = makeRotatedCanvas(img, origW, origH, 0, 1400);

    const passConfigs = [
      { name: "Standard + 18% Pad", rotDeg: 0, variant: "full", delegate: "CPU", withMask: true, maxSide: 640, padRatio: 0.18, mirrorX: false, enhance: false },
      { name: "Wide Pad + Lighting Boost", rotDeg: 0, variant: "full", delegate: "CPU", withMask: true, maxSide: 640, padRatio: 0.30, mirrorX: false, enhance: true },
      { name: "Mirrored Profile + Pad", rotDeg: 0, variant: "full", delegate: "CPU", withMask: true, maxSide: 640, padRatio: 0.22, mirrorX: true, enhance: false },
      { name: "Lite Anchor + Contrast", rotDeg: 0, variant: "lite", delegate: "CPU", withMask: true, maxSide: 576, padRatio: 0.22, mirrorX: false, enhance: true },
      { name: "Full-Frame High-Res", rotDeg: 0, variant: "full", delegate: "CPU", withMask: true, maxSide: 768, padRatio: 0.0, mirrorX: false, enhance: true },
      { name: "Pose-Only Full + Synthesized Mask", rotDeg: 0, variant: "full", delegate: "CPU", withMask: false, maxSide: 640, padRatio: 0.22, mirrorX: false, enhance: true },
      { name: "Lite Mirrored + Contrast", rotDeg: 0, variant: "lite", delegate: "CPU", withMask: true, maxSide: 576, padRatio: 0.24, mirrorX: true, enhance: true },
      { name: "Auto-Rotate 90° CW", rotDeg: 90, variant: "lite", delegate: "CPU", withMask: true, maxSide: 640, padRatio: 0.20, mirrorX: false, enhance: true },
      { name: "Auto-Rotate 270° CCW", rotDeg: 270, variant: "lite", delegate: "CPU", withMask: true, maxSide: 640, padRatio: 0.20, mirrorX: false, enhance: true },
      { name: "GPU WebGL Pose-Only Fallback", rotDeg: 0, variant: "full", delegate: "GPU", withMask: false, maxSide: 640, padRatio: 0.22, mirrorX: false, enhance: true },
    ];

    let best = null;
    const rotCanvasCache = { 0: baseCanvas };

    for (let pIdx = 0; pIdx < passConfigs.length; pIdx++) {
      const cfg = passConfigs[pIdx];
      onProgress?.(`${viewLabel}: Pass ${pIdx + 1}/${passConfigs.length} (${cfg.name})...`);

      // Skip rotation passes if we already found a decent upright pose!
      if (cfg.rotDeg !== 0 && best && best.metrics.upright && best.metrics.score >= 0.48) {
        break;
      }

      if (!rotCanvasCache[cfg.rotDeg]) {
        rotCanvasCache[cfg.rotDeg] = makeRotatedCanvas(img, origW, origH, cfg.rotDeg, 1400);
      }
      const srcCanvas = rotCanvasCache[cfg.rotDeg];

      let detector;
      try {
        detector = await getPoseDetector({
          variant: cfg.variant,
          delegate: cfg.delegate,
          withMask: cfg.withMask,
          minConf: cfg.variant === "lite" ? 0.08 : 0.10,
        });
      } catch {
        continue;
      }

      const geom = buildPassCanvas(srcCanvas, cfg);
      let res;
      try {
        res = detector.detect(geom.passCanvas);
      } catch {
        continue;
      }

      if (!res?.poseLandmarks?.length) {
        res?.segmentationMasks?.[0]?.close?.();
        continue;
      }

      const lms = unmapLandmarks(res.poseLandmarks[0], { ...geom, mirrorX: cfg.mirrorX }, srcCanvas.width, srcCanvas.height);
      const metrics = scorePoseCandidate(lms, view);
      const maskRes = cfg.withMask
        ? extractMaskCanvasFromResult(res, { ...geom, mirrorX: cfg.mirrorX })
        : { canvas: null, fgRatio: 0 };

      const hasCleanMask = Boolean(maskRes.canvas && maskRes.fgRatio >= 0.02 && maskRes.fgRatio <= 0.84);
      const effectiveScore = metrics.score + (hasCleanMask ? 0.08 : 0.0);

      if (!best || effectiveScore > best.effectiveScore) {
        best = {
          lms,
          metrics,
          effectiveScore,
          maskCanvas: hasCleanMask ? maskRes.canvas : null,
          maskSource: hasCleanMask ? "mediapipe" : "pose_guided_fallback",
          passName: cfg.name,
          rotDeg: cfg.rotDeg,
          srcCanvas,
        };
      }

      // Fast early-exit on strong, upright full-body lock with clean mask!
      if (metrics.upright && metrics.score >= 0.70 && metrics.vSpan >= 0.38 && hasCleanMask) {
        break;
      }
    }

    if (!best) {
      throw new Error(
        `${viewLabel}: No full-body pose detected after 9 adaptive passes (padded, enhanced, mirrored, lite, rotated). ` +
        "Stand 2–3 meters back so head to heels fit fully in frame with clear contrast against the background."
      );
    }

    let finalMaskCanvas = best.maskCanvas;
    if (!finalMaskCanvas) {
      const synth = synthesizePoseGuidedMaskCanvas(best.srcCanvas, best.lms, view);
      finalMaskCanvas = synth.canvas;
      best.maskSource = "pose_guided_fallback";
    }

    const maskBlob = await new Promise((resolve) => finalMaskCanvas.toBlob(resolve, "image/png"));
    const maskFile = new File([maskBlob], `${view}_mask.png`, { type: "image/png" });

    // If auto-rotation corrected a sideways photo OR original file is large/high-res, export clean upright JPEG
    let uploadFile = file;
    if (best.rotDeg !== 0 || file.size > 900_000 || Math.max(origW, origH) > 1600) {
      const imgBlob = await new Promise((resolve) => best.srcCanvas.toBlob(resolve, "image/jpeg", 0.89));
      if (imgBlob) {
        const cleanName = (file.name || `${view}.jpg`).replace(/\.[^.]+$/, "") + ".jpg";
        uploadFile = new File([imgBlob], cleanName, { type: "image/jpeg" });
      }
    }

    return {
      landmarks: best.lms,
      maskFile,
      uploadFile,
      imgWidth: best.srcCanvas.width,
      imgHeight: best.srcCanvas.height,
      rotDeg: best.rotDeg,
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
  frontLiveTimer: null,
  sideLiveTimer: null,
  frontLiveBusy: false,
  sideLiveBusy: false,
  lastResult: null,
  frontMode: "annotated",
  sideMode: "annotated",
};

function stopLivePosePreview(view) {
  const timerKey = `${view}LiveTimer`;
  if (state[timerKey]) {
    clearInterval(state[timerKey]);
    state[timerKey] = null;
  }
  state[`${view}LiveBusy`] = false;
}

function startLivePosePreview(view, video) {
  stopLivePosePreview(view);
  const timerKey = `${view}LiveTimer`;
  const busyKey = `${view}LiveBusy`;

  state[timerKey] = setInterval(async () => {
    if (!state[`${view}Stream`] || state[busyKey]) return;
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
    state[busyKey] = true;
    try {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const frameC = document.createElement("canvas");
      frameC.width = vw;
      frameC.height = vh;
      frameC.getContext("2d").drawImage(video, 0, 0, vw, vh);

      const geom = buildPassCanvas(frameC, { maxSide: 384, padRatio: 0.16, mirrorX: false, enhance: false });
      const liveExt = await withDetectorLock(async () => {
        if (!state[`${view}Stream`]) return null;
        const det = await getPoseDetector({ variant: "lite", delegate: "CPU", withMask: false, minConf: 0.12 });
        const res = det.detect(geom.passCanvas);
        if (!res?.poseLandmarks?.length) return null;
        const lms = unmapLandmarks(res.poseLandmarks[0], { ...geom, mirrorX: false }, vw, vh);
        return { landmarks: lms, imgWidth: vw, imgHeight: vh, metrics: scorePoseCandidate(lms, view) };
      });

      if (!state[`${view}Stream`]) return;
      if (liveExt) {
        drawSkeletonOverlay(view, liveExt);
        if (liveExt.metrics.upright && liveExt.metrics.vSpan >= 0.42) {
          setViewStatus(view, "ready", `LIVE: ✓ Full Body Locked (${Math.round(liveExt.metrics.visMean * 100)}% vis) — Hit Snap!`);
        } else {
          setViewStatus(view, "warn", "LIVE: Partial body visible — step back slightly so head & heels fit inside lines.");
        }
      } else {
        clearSkeletonOverlay(view);
        setViewStatus(view, "scanning", "LIVE: Step back 2–3m so head to heels fit between the dashed lines...");
      }
    } catch {
      /* ignore transient webcam frame read errors */
    } finally {
      state[busyKey] = false;
    }
  }, 480);
}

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
  const ctx = canvas.getContext("2d");
  ctx?.clearRect(0, 0, canvas.width, canvas.height);
}

/**
 * Render pixel-exact skeleton preview aligned to object-fit: contain preview image.
 */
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
    ctx.arc(x, y, 3.2, 0, Math.PI * 2);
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
  setViewStatus(view, "scanning", "Scanning pose (multi-pass engine)...");

  const p = extractPoseAndMaskClient(file, view, (stepMsg) => {
    if (state[seqKey] === seq) {
      setViewStatus(view, "scanning", stepMsg);
    }
  })
    .then((ext) => {
      if (state[seqKey] !== seq) return ext;
      state[`${view}Extract`] = ext;

      // If auto-rotation corrected a sideways image, update preview to upright!
      if (ext.rotDeg !== 0 && ext.uploadFile) {
        const cap = view === "front" ? "Front" : "Side";
        const preview = document.getElementById(`prev${cap}`);
        if (preview) {
          if (preview.dataset.objUrl) URL.revokeObjectURL(preview.dataset.objUrl);
          const u = URL.createObjectURL(ext.uploadFile);
          preview.dataset.objUrl = u;
          preview.src = u;
        }
      }

      drawSkeletonOverlay(view, ext);

      const visPct = Math.round(ext.visMean * 100);
      const spanPct = Math.round(ext.vSpan * 100);
      const maskNote = ext.maskSource === "pose_guided_fallback" ? " · pose-guided mask" : "";
      const rotNote = ext.rotDeg ? ` · auto-rotated ${ext.rotDeg}°` : "";
      if (ext.vSpan < 0.42 || ext.visMean < 0.45) {
        setViewStatus(
          view,
          "warn",
          `⚠ Pose Locked (${visPct}% vis · ${spanPct}% frame · ${ext.passName}${rotNote}) — step slightly back for fuller framing`
        );
      } else {
        setViewStatus(
          view,
          "ready",
          `✓ Pose Locked · 33 joints · ${visPct}% vis (${ext.passName}${rotNote}${maskNote})`
        );
      }
      return ext;
    })
    .catch((err) => {
      if (state[seqKey] === seq) {
        setViewStatus(view, "error", `✕ ${err.message}`);
      }
      throw err;
    });

  // Prevent unhandled rejection warning when precheck fails before user clicks Analyze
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

  function setFile(file) {
    if (!file) return;
    stopCam(view);
    if (view === "front") state.frontFile = file;
    else state.sideFile = file;

    if (preview.dataset.objUrl) URL.revokeObjectURL(preview.dataset.objUrl);
    const objUrl = URL.createObjectURL(file);
    preview.dataset.objUrl = objUrl;
    preview.src = objUrl;
    preview.classList.remove("hidden");
    ph.classList.add("hidden");
    guide?.classList.add("hidden");

    triggerPrecheck(view, file);
  }

  drop.addEventListener("click", (e) => {
    if (e.target.closest("button") || state[`${view}Stream`]) return;
    fileIn.click();
  });
  fileIn.addEventListener("change", () => {
    if (fileIn.files?.[0]) setFile(fileIn.files[0]);
  });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragover"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    if (e.dataTransfer?.files?.[0]) setFile(e.dataTransfer.files[0]);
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
      setViewStatus(view, "scanning", "Camera live — step back so head and heels fit between the dashed lines.");
      await video.play();
      startLivePosePreview(view, video);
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
          showToast(`${cap} view captured — locking pose...`);
        }, "image/jpeg", 0.92);
      }
    }, 950);
  });
}

function stopCam(view) {
  const cap = view === "front" ? "Front" : "Side";
  stopLivePosePreview(view);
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
  btn.textContent = "Checking Landmarks & Silhouettes...";
  try {
    let res;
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
      res = await fetch("/api/anthropometry/analyze-extracted", { method: "POST", body: fd });
    } catch (clientErr) {
      // Last-resort fallback to local Python MediaPipe endpoint (when running locally)
      btn.textContent = "Retrying via Backend Vision...";
      const fd = new FormData();
      fd.append("height_cm", document.getElementById("inHeight").value);
      fd.append("weight_kg", document.getElementById("inWeight").value);
      fd.append("sex", document.getElementById("inSex").value);
      fd.append("front_image", state.frontFile);
      fd.append("side_image", state.sideFile);
      const fallbackRes = await fetch("/api/anthropometry/analyze", { method: "POST", body: fd });
      if (!fallbackRes.ok) {
        // Surface the clear per-view client diagnostic rather than a serverless MediaPipe error
        throw clientErr;
      }
      res = fallbackRes;
    }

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

  // Giant circumferences
  document.getElementById("circStrip").innerHTML = ["shoulder", "waist", "hip"].map((k) => {
    const m = data.measurements[k];
    return `
      <div class="circ-card ${k}">
        <div class="mono-tag">${k} circumference${m.arm_isolation_applied ? " · arm-isolated" : ""}</div>
        <div class="circ-big">${m.circumference_cm.toFixed(1)} <span style="font-size:1.3rem;color:var(--muted);">CM</span></div>
        <div class="mono-tag">${m.circumference_in.toFixed(1)} in &middot; W ${m.front_width_cm.toFixed(1)} cm &times; D ${m.side_depth_cm.toFixed(1)} cm</div>
      </div>`;
  }).join("");

  // 5 Indices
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

  // IFIS Triplets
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
      startLivePosePreview(view.toLowerCase(), vid);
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
