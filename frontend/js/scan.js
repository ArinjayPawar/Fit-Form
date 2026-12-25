/* FitForm Dual-View Body Scan & IFIS Page (Serverless-Native MediaPipe WebGL + Python Blocks 105-107) */

import { escapeHtml, showToast } from "/static/js/common.js";
import {
  ensureCameraLabels,
  listCameras,
  openVideoStream,
  pickDefaultDualPair,
  watchCameraHotPlug,
} from "/static/js/camera-manager.js";
import { FilesetResolver, PoseLandmarker } from "/static/vendor/mediapipe/vision_bundle.mjs";

let segLandmarker = null;
async function getImageSegLandmarker() {
  if (segLandmarker) return segLandmarker;
  const fileset = await FilesetResolver.forVisionTasks("/static/vendor/mediapipe/wasm");
  try {
    segLandmarker = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "/models/pose_landmarker_full.task", delegate: "GPU" },
      runningMode: "IMAGE",
      numPoses: 1,
      minPoseDetectionConfidence: 0.35,
      minPosePresenceConfidence: 0.35,
      outputSegmentationMasks: true,
    });
  } catch {
    segLandmarker = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "/models/pose_landmarker_full.task", delegate: "CPU" },
      runningMode: "IMAGE",
      numPoses: 1,
      minPoseDetectionConfidence: 0.35,
      minPosePresenceConfidence: 0.35,
      outputSegmentationMasks: true,
    });
  }
  return segLandmarker;
}

async function extractPoseAndMaskClient(file) {
  const detector = await getImageSegLandmarker();
  const bmp = await createImageBitmap(file);
  const w = bmp.width;
  const h = bmp.height;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d").drawImage(bmp, 0, 0, w, h);
  bmp.close?.();

  const res = detector.detect(canvas);
  if (!res.poseLandmarks?.length) {
    throw new Error("No full-body pose detected in image. Ensure clear lighting and head-to-heel visibility.");
  }

  const lms = res.poseLandmarks[0].map((lm, index) => ({
    index,
    x: lm.x,
    y: lm.y,
    z: lm.z || 0,
    visibility: lm.visibility ?? 0.9,
    px: lm.x * w,
    py: lm.y * h,
  }));

  // Render binary silhouette mask PNG (M_F or M_S)
  const mCanvas = document.createElement("canvas");
  if (res.segmentationMasks?.length) {
    const mask = res.segmentationMasks[0];
    const mw = mask.width;
    const mh = mask.height;
    mCanvas.width = mw;
    mCanvas.height = mh;
    const mCtx = mCanvas.getContext("2d");
    const imgData = mCtx.createImageData(mw, mh);
    const floats = mask.getAsFloat32Array();
    for (let i = 0; i < floats.length; i++) {
      const v = floats[i] >= 0.45 ? 255 : 0;
      const p = i * 4;
      imgData.data[p] = v;
      imgData.data[p + 1] = v;
      imgData.data[p + 2] = v;
      imgData.data[p + 3] = 255;
    }
    mCtx.putImageData(imgData, 0, 0);
    mask.close?.();
  } else {
    mCanvas.width = w;
    mCanvas.height = h;
  }

  const maskBlob = await new Promise((resolve) => mCanvas.toBlob(resolve, "image/png"));
  return { landmarks: lms, maskFile: new File([maskBlob], "mask.png", { type: "image/png" }) };
}

const state = {
  frontFile: null,
  sideFile: null,
  frontStream: null,
  sideStream: null,
  lastResult: null,
  frontMode: "annotated",
  sideMode: "annotated",
};

function setupCaptureBay(view) {
  const cap = view === "front" ? "Front" : "Side";
  const drop = document.getElementById(`drop${cap}`);
  const fileIn = document.getElementById(`file${cap}`);
  const video = document.getElementById(`vid${cap}`);
  const preview = document.getElementById(`prev${cap}`);
  const ph = document.getElementById(`ph${cap}`);
  const btnCam = document.getElementById(`btnCam${cap}`);
  const btnSnap = document.getElementById(`btnSnap${cap}`);
  const cd = document.getElementById(`cd${cap}`);

  function setFile(file) {
    if (!file) return;
    stopCam(view);
    if (view === "front") state.frontFile = file;
    else state.sideFile = file;
    preview.src = URL.createObjectURL(file);
    preview.classList.remove("hidden");
    ph.classList.add("hidden");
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
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 1280 } }, audio: false })
        .catch(() => navigator.mediaDevices.getUserMedia({ video: true, audio: false }));
      state[`${view}Stream`] = stream;
      video.srcObject = stream;
      video.classList.remove("hidden");
      preview.classList.add("hidden");
      ph.classList.add("hidden");
      btnSnap.classList.remove("hidden");
      btnCam.textContent = "Close";
      await video.play();
    } catch (err) {
      showToast(`Camera error: ${err.message}`);
    }
  });

  btnSnap.addEventListener("click", () => {
    if (!state[`${view}Stream`]) return;
    let n = 3;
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
        }, "image/jpeg", 0.92);
      }
    }, 900);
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
  document.getElementById(`btnSnap${cap}`)?.classList.add("hidden");
  const btn = document.getElementById(`btnCam${cap}`);
  if (btn) btn.textContent = "Use Webcam";
}

function showErr(msg) {
  const el = document.getElementById("scanErr");
  if (!msg) { el.classList.add("hidden"); el.textContent = ""; }
  else { el.textContent = msg; el.classList.remove("hidden"); }
}

async function compressImageForUpload(file, maxSide = 1400, quality = 0.88) {
  if (!file || file.size < 900_000) return file;
  try {
    const bmp = await createImageBitmap(file);
    const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
    const w = Math.max(1, Math.round(bmp.width * scale));
    const h = Math.max(1, Math.round(bmp.height * scale));
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").drawImage(bmp, 0, 0, w, h);
    bmp.close?.();
    const blob = await new Promise((resolve) => c.toBlob(resolve, "image/jpeg", quality));
    if (blob && blob.size < file.size) {
      return new File([blob], file.name.replace(/\.[^.]+$/, "") + ".jpg", { type: "image/jpeg" });
    }
  } catch {
    /* fallback to original file */
  }
  return file;
}

function persistScanLocal(data) {
  try {
    const compact = { ...data, annotated_front_b64: null, annotated_side_b64: null, silhouette_front_b64: null, silhouette_side_b64: null };
    localStorage.setItem("fitform_last_scan", JSON.stringify(compact));
  } catch { /* ignore quota */ }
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
  btn.textContent = "Processing Silhouettes...";
  try {
    const [frontReady, sideReady] = await Promise.all([
      compressImageForUpload(state.frontFile),
      compressImageForUpload(state.sideFile),
    ]);

    let res;
    try {
      btn.textContent = "Extracting Landmarks & Silhouettes (WebGL)...";
      const frontExt = await extractPoseAndMaskClient(frontReady);
      const sideExt = await extractPoseAndMaskClient(sideReady);
      btn.textContent = "Computing Ellipses & IFIS...";

      const fd = new FormData();
      fd.append("height_cm", document.getElementById("inHeight").value);
      fd.append("weight_kg", document.getElementById("inWeight").value);
      fd.append("sex", document.getElementById("inSex").value);
      fd.append("front_landmarks_json", JSON.stringify(frontExt.landmarks));
      fd.append("side_landmarks_json", JSON.stringify(sideExt.landmarks));
      fd.append("front_image", frontReady);
      fd.append("side_image", sideReady);
      fd.append("front_mask", frontExt.maskFile);
      fd.append("side_mask", sideExt.maskFile);
      res = await fetch("/api/anthropometry/analyze-extracted", { method: "POST", body: fd });
    } catch (clientErr) {
      // If browser WebGL extraction fails (e.g., unsupported GPU), try direct Python MediaPipe endpoint
      if (String(clientErr.message || "").includes("No full-body pose detected")) {
        throw clientErr;
      }
      const fd = new FormData();
      fd.append("height_cm", document.getElementById("inHeight").value);
      fd.append("weight_kg", document.getElementById("inWeight").value);
      fd.append("sex", document.getElementById("inSex").value);
      fd.append("front_image", frontReady);
      fd.append("side_image", sideReady);
      res = await fetch("/api/anthropometry/analyze", { method: "POST", body: fd });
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
      document.getElementById(`ph${view}`).classList.add("hidden");
      document.getElementById(`btnSnap${view}`).classList.remove("hidden");
      document.getElementById(`btnCam${view}`).textContent = "Close";
      await vid.play();
    }
    document.getElementById("btnScanDualSnap")?.classList.remove("hidden");
    showToast("Both Laptop Front & USB Side cameras live! Click 'Snap Both Views (3s)'.");
  } catch (err) {
    showToast(`Dual-Cam sync failed: ${err.message}`);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  setupCaptureBay("front");
  setupCaptureBay("side");
  refreshScanDualButton(false);
  watchCameraHotPlug(() => refreshScanDualButton(true));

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
