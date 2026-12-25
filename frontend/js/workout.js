/* ============================================================================
   FITFORM LIVE CAMERA TRAINER (60 FPS Local MediaPipe WebGL + Python Block 108)
   - Never hides live <video> with display:none
   - Pixel-accurate object-fit:cover + mirror coordinate mapping
   - Automatic GPU -> CPU -> Python server fallback
============================================================================ */

import { escapeHtml, showToast } from "/static/js/common.js";
import {
  ensureCameraLabels,
  listCameras,
  openVideoStream,
  pickDefaultDualPair,
  watchCameraHotPlug,
} from "/static/js/camera-manager.js";
import { FilesetResolver, PoseLandmarker } from "/static/vendor/mediapipe/vision_bundle.mjs";

const BONE_CONNECTIONS = [
  [11, 12], [11, 23], [12, 24], [23, 24],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [27, 29], [27, 31],
  [24, 26], [26, 28], [28, 30], [28, 32],
];

const KEY_JOINTS = new Set([0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30]);

const EXERCISE_META = {
  squat: { angleLabel: "Knee Angle", low: 105, high: 152, thresh: "≤105° / ≥152°", triplet: [23, 25, 27], alt: [24, 26, 28] },
  pushup: { angleLabel: "Elbow Angle", low: 98, high: 150, thresh: "≤98° / ≥150°", triplet: [11, 13, 15], alt: [12, 14, 16] },
  bicep_curl: { angleLabel: "Elbow Angle", low: 58, high: 145, thresh: "≤58° / ≥145°", triplet: [11, 13, 15], alt: [12, 14, 16] },
  lunge: { angleLabel: "Lead Knee", low: 106, high: 150, thresh: "L+R ≤106° / ≥150°", triplet: [23, 25, 27], alt: [24, 26, 28] },
  plank: { angleLabel: "Body Line", low: 158, high: 180, thresh: "Aligned ≥158° (Hold)", triplet: [11, 23, 27], alt: [12, 24, 28] },
};

const state = {
  exercise: "squat",
  sourceMode: "laptop_cam",
  running: false,
  mirrored: true,
  voiceOn: false,
  lastSpokenRep: 0,
  lastCueSpokenMs: 0,

  // Vision engines
  poseModelTier: "full",
  landmarkerSide: null,
  landmarkerFront: null,
  visionReady: false,
  useServerFallback: false,
  visionDelegate: "GPU",

  // Streams & WS / HTTP fallback
  clientId: `cli_${Math.random().toString(16).slice(2, 10)}`,
  detectedCameras: [],
  streamSide: null,
  streamFront: null,
  ws: null,
  wsInFlight: false,
  httpResetNext: false,
  lastWsSentMs: 0,
  lastVideoTimeSide: -1,
  lastVideoTimeFront: -1,
  rafId: null,
  simStartMs: 0,

  // Live telemetry
  fps: 0,
  lastFrameTs: 0,
  angleHistory: [],
  latestSideLms: null,
  latestSideWorldLms: null,
  latestFrontLms: null,
  latestAnalysis: null,
};

// ---------------------------------------------------------------------------
// 1. Local MediaPipe Pose Landmarker (GPU WebGL with clean CPU fallback)
// ---------------------------------------------------------------------------
async function ensureVisionLoaded(needDual = false) {
  if (state.useServerFallback) return false;
  const tier = document.getElementById("poseModelSelect")?.value || "full";
  if (state.poseModelTier !== tier) {
    state.landmarkerSide?.close?.();
    state.landmarkerFront?.close?.();
    state.landmarkerSide = null;
    state.landmarkerFront = null;
    state.poseModelTier = tier;
  }
  if (state.landmarkerSide && (!needDual || state.landmarkerFront)) return true;

  const modelUrl = tier === "lite" ? "/models/pose_landmarker_lite.task" : "/models/pose_landmarker_full.task";
  setEnginePill(`LOADING ${tier.toUpperCase()} POSE AI...`, false);
  try {
    const fileset = await FilesetResolver.forVisionTasks("/static/vendor/mediapipe/wasm");

    async function createInstance(delegate) {
      return await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: modelUrl, delegate },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    }

    if (!state.landmarkerSide) {
      try {
        state.landmarkerSide = await createInstance("GPU");
        state.visionDelegate = "GPU";
      } catch {
        state.landmarkerSide = await createInstance("CPU");
        state.visionDelegate = "CPU";
      }
    }
    if (needDual && !state.landmarkerFront) {
      state.landmarkerFront = await createInstance(state.visionDelegate);
    }
    state.visionReady = true;
    return true;
  } catch (err) {
    console.warn("Local MediaPipe WebGL unavailable; using Python backend fallback:", err);
    state.useServerFallback = true;
    return false;
  }
}

// ---------------------------------------------------------------------------
// 2. WebSocket to Python Backend (Block 108 Analysis & Block 109 Stereo)
// ---------------------------------------------------------------------------
function persistSessionLocal(session) {
  try {
    const prev = JSON.parse(localStorage.getItem("fitform_exercise_sessions") || "[]");
    const next = [session, ...prev.filter((s) => s.session_id !== session.session_id)].slice(0, 25);
    localStorage.setItem("fitform_exercise_sessions", JSON.stringify(next));
  } catch { /* ignore */ }
}

function connectWS() {
  return new Promise((resolve) => {
    if (state.ws && state.ws.readyState === 1) {
      state.ws.send(JSON.stringify({ type: "config", exercise: state.exercise }));
      resolve(true);
      return;
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/exercise`);
    state.ws = ws;

    ws.onopen = () => {
      state.wsBackoffMs = 1000;
      ws.send(JSON.stringify({ type: "config", exercise: state.exercise }));
      resolve(true);
    };
    ws.onerror = () => resolve(false);
    ws.onclose = () => {
      state.wsInFlight = false;
      if (state.running) {
        const delay = Math.min(state.wsBackoffMs || 1000, 10000);
        state.wsBackoffMs = delay * 2;
        setTimeout(() => { if (state.running) connectWS(); }, delay);
      }
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "analysis") {
        state.wsInFlight = false;
        applyBackendAnalysis(msg.data);
      } else if (msg.type === "session_saved") {
        persistSessionLocal(msg.session);
        showToast(`Saved ${msg.session.exercise.replace("_", " ")} session to Combined Report.`);
      } else if (msg.type === "error") {
        state.wsInFlight = false;
      }
    };
  });
}

// ---------------------------------------------------------------------------
// 3. Plug-and-Play Dual Camera (Laptop Built-in + External USB Webcam)
// ---------------------------------------------------------------------------
async function syncCameraHardware(notifyHotPlug = false) {
  const cams = await listCameras();
  const prevCount = state.detectedCameras.length;
  state.detectedCameras = cams;

  const c1 = document.getElementById("selectCam1");
  const c2 = document.getElementById("selectCam2");
  const prev1 = c1?.value || "";
  const prev2 = c2?.value || "";

  if (c1 && c2) {
    const html = cams.length
      ? cams
          .map((d, i) => {
            const tag = d.role === "usb" ? " [USB]" : d.role === "laptop" ? " [Laptop]" : "";
            return `<option value="${d.deviceId}">${escapeHtml(d.label || `Camera ${i + 1}`)}${tag}</option>`;
          })
          .join("")
      : `<option value="">Default Laptop Camera</option>`;
    c1.innerHTML = html;
    c2.innerHTML = html;

    const defaults = pickDefaultDualPair(cams);
    const validIds = new Set(cams.map((c) => c.deviceId));
    c1.value = validIds.has(prev1) && prev1 ? prev1 : defaults.sideId;
    c2.value = validIds.has(prev2) && prev2 && prev2 !== c1.value ? prev2 : defaults.frontId;
  }

  const pill = document.getElementById("usbCamStatusPill");
  const btnDual = document.getElementById("btnActivateDualCam");
  const btnSwap = document.getElementById("btnSwapCams");

  if (cams.length >= 2) {
    if (pill) {
      pill.className = "hud-pill live";
      pill.innerHTML = `<span class="dot"></span> ${cams.length} CAMS READY (LAPTOP + USB)`;
    }
    btnDual?.classList.remove("hidden");
    btnSwap?.classList.toggle("hidden", state.sourceMode !== "dual_cam");
    if (notifyHotPlug && cams.length > prevCount) {
      showToast("USB webcam detected! Click 'Start Dual Cam (Laptop + USB)' to track Front + Side views together.");
    }
  } else if (cams.length === 1) {
    if (pill) {
      pill.className = "hud-pill";
      pill.innerHTML = `<span class="dot"></span> 1 CAM (INSERT USB FOR DUAL)`;
    }
    btnDual?.classList.add("hidden");
    btnSwap?.classList.add("hidden");
    if (notifyHotPlug && prevCount >= 2) {
      showToast("External USB webcam disconnected — switched to single laptop camera.");
      if (state.sourceMode === "dual_cam") {
        stopSession();
        state.sourceMode = "laptop_cam";
        document.getElementById("sourceMode").value = "laptop_cam";
        updateSourceUI();
      }
    }
  } else if (pill) {
    pill.className = "hud-pill warn";
    pill.innerHTML = `<span class="dot"></span> NO CAMERA FOUND`;
  }
}

async function startSession() {
  if (state.running) return;
  const errBox = document.getElementById("camErrorBox");
  errBox.classList.add("hidden");

  const sideVideo = document.getElementById("sideVideo");
  const frontVideo = document.getElementById("frontVideo");
  const mode = state.sourceMode;

  await connectWS();

  if (mode === "laptop_cam" || mode === "dual_cam") {
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Your browser blocked camera access. Open via https:// or http://localhost:8000.");
      }

      // CRITICAL: Resolve real deviceIds + hardware labels BEFORE opening dual cameras so Cam 2 NEVER duplicates Cam 1!
      const cams = await ensureCameraLabels();
      await syncCameraHardware(false);

      if (mode === "dual_cam") {
        if (cams.length < 2) {
          throw new Error("Only 1 camera detected. Plug in your external USB webcam and wait 1 second — FitForm detects it automatically.");
        }
        let sideId = document.getElementById("selectCam1").value;
        let frontId = document.getElementById("selectCam2").value;
        if (!sideId || !frontId || sideId === frontId) {
          const pair = pickDefaultDualPair(cams);
          sideId = pair.sideId;
          frontId = pair.frontId;
          document.getElementById("selectCam1").value = sideId;
          document.getElementById("selectCam2").value = frontId;
        }
        // Open at 640x480@30fps in dual-cam mode to avoid Windows USB bus bandwidth limits & match Stereo 3D calibration
        state.streamSide = await openVideoStream(sideId, { dualMode: true, strictDeviceId: true });
        sideVideo.srcObject = state.streamSide;
        await waitForVideoReady(sideVideo);

        state.streamFront = await openVideoStream(frontId, { dualMode: true, strictDeviceId: true });
        frontVideo.srcObject = state.streamFront;
        await waitForVideoReady(frontVideo);
      } else {
        const cam1Id = document.getElementById("selectCam1").value;
        state.streamSide = await openVideoStream(cam1Id, { dualMode: false, strictDeviceId: false });
        sideVideo.srcObject = state.streamSide;
        await waitForVideoReady(sideVideo);
      }

      await ensureVisionLoaded(mode === "dual_cam");
    } catch (err) {
      errBox.textContent = `Camera error: ${err.message}`;
      errBox.classList.remove("hidden");
      stopSession();
      return;
    }
  } else if (mode === "video_file") {
    const f = document.getElementById("localVideoInput").files?.[0];
    if (!f) {
      showToast("Pick a local exercise video file in Source & Dual-Cam options first.");
      document.getElementById("optionsDrawer").classList.remove("hidden");
      return;
    }
    sideVideo.srcObject = null;
    sideVideo.src = URL.createObjectURL(f);
    sideVideo.loop = true;
    await waitForVideoReady(sideVideo);
    await ensureVisionLoaded(false);
  } else if (mode === "simulator") {
    state.simStartMs = performance.now();
  }

  document.getElementById("camStartCover").classList.add("hidden");
  state.running = true;
  state.wsInFlight = false;
  state.lastVideoTimeSide = -1;
  state.lastVideoTimeFront = -1;
  state.lastFrameTs = performance.now();

  const btn = document.getElementById("btnToggleCam");
  btn.textContent = "Stop Camera";
  btn.className = "btn btn-danger btn-sm";
  document.getElementById("btnSwapCams")?.classList.toggle("hidden", mode !== "dual_cam");

  const engineLabel =
    mode === "simulator"
      ? "DEMO SIMULATOR"
      : state.useServerFallback
      ? "LIVE · PYTHON VISION"
      : `LIVE · ${state.poseModelTier.toUpperCase()} ${state.visionDelegate} + ML`;
  setEnginePill(engineLabel, true);

  state.rafId = requestAnimationFrame(renderLoop);
}

function waitForVideoReady(videoEl) {
  return new Promise((resolve, reject) => {
    const done = () => {
      videoEl
        .play()
        .then(resolve)
        .catch(() => resolve());
    };
    if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      done();
      return;
    }
    const timer = setTimeout(() => reject(new Error("Camera timed out while starting video feed.")), 8000);
    videoEl.onloadedmetadata = () => {
      clearTimeout(timer);
      done();
    };
  });
}

function stopSession() {
  state.running = false;
  cancelAnimationFrame(state.rafId);

  if (state.streamSide) {
    state.streamSide.getTracks().forEach((t) => t.stop());
    state.streamSide = null;
  }
  if (state.streamFront) {
    state.streamFront.getTracks().forEach((t) => t.stop());
    state.streamFront = null;
  }

  const sv = document.getElementById("sideVideo");
  const fv = document.getElementById("frontVideo");
  if (sv) { sv.pause(); sv.srcObject = null; }
  if (fv) { fv.pause(); fv.srcObject = null; }

  clearCanvas(document.getElementById("sideCanvas"));
  clearCanvas(document.getElementById("frontCanvas"));
  document.getElementById("camStartCover").classList.remove("hidden");

  const btn = document.getElementById("btnToggleCam");
  btn.textContent = "Start Camera";
  btn.className = "btn btn-volt btn-sm";
  setEnginePill("CAMERA IDLE", false);
  document.getElementById("liveFpsPill").textContent = "0 FPS";
}

function setEnginePill(text, isLive) {
  const el = document.getElementById("liveEnginePill");
  if (!el) return;
  el.className = isLive ? "hud-pill live" : "hud-pill";
  el.innerHTML = `<span class="dot"></span> ${escapeHtml(text)}`;
}

// ---------------------------------------------------------------------------
// 4. Main 60 FPS Detection + Overlay + Backend Streaming Loop
// ---------------------------------------------------------------------------
const offscreen = document.createElement("canvas");

async function dispatchLandmarks(payload) {
  if (state.ws?.readyState === 1) {
    state.wsInFlight = true;
    state.ws.send(JSON.stringify({ type: "landmarks", ...payload }));
    return;
  }
  // Seamless HTTP fallback if WebSocket is blocked or reconnecting
  state.wsInFlight = true;
  try {
    const res = await fetch("/api/exercise/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        client_id: state.clientId,
        exercise: state.exercise,
        reset: state.httpResetNext,
        ...payload,
      }),
    });
    state.httpResetNext = false;
    if (res.ok) applyBackendAnalysis(await res.json());
  } catch {
    /* ignore transient network hiccup */
  } finally {
    state.wsInFlight = false;
  }
}
function renderLoop() {
  if (!state.running) return;

  const now = performance.now();
  const dtMs = Math.max(now - state.lastFrameTs, 1);
  state.lastFrameTs = now;
  const instFps = 1000 / dtMs;
  state.fps = state.fps ? 0.88 * state.fps + 0.12 * instFps : instFps;
  document.getElementById("liveFpsPill").textContent = `${Math.round(state.fps)} FPS`;

  const sideVideo = document.getElementById("sideVideo");
  const sideCanvas = document.getElementById("sideCanvas");
  const frontVideo = document.getElementById("frontVideo");
  const frontCanvas = document.getElementById("frontCanvas");

  if (state.sourceMode === "simulator") {
    const simLms = generateSimulatedLandmarks(state.exercise, (now - state.simStartMs) / 1000.0);
    state.latestSideLms = simLms;
    drawSimCanvas(sideCanvas, simLms);

    if (!state.wsInFlight && now - state.lastWsSentMs >= 65) {
      state.lastWsSentMs = now;
      dispatchLandmarks({
        side_landmarks: simLms,
        side_width: 640,
        side_height: 480,
        timestamp: now / 1000.0,
      });
    }
  } else if (!state.useServerFallback && state.landmarkerSide && sideVideo.readyState >= 2 && sideVideo.videoWidth > 0) {
    // 60 FPS LOCAL WEBGL DETECTION ON REAL LAPTOP CAMERA!
    if (sideVideo.currentTime !== state.lastVideoTimeSide) {
      state.lastVideoTimeSide = sideVideo.currentTime;
      const resSide = state.landmarkerSide.detectForVideo(sideVideo, now);
      state.latestSideLms = resSide.landmarks?.[0]
        ? normalizeMediapipeLms(resSide.landmarks[0], sideVideo.videoWidth, sideVideo.videoHeight)
        : null;
      state.latestSideWorldLms = resSide.worldLandmarks?.[0]
        ? resSide.worldLandmarks[0].map((lm, index) => ({
            index, name: `lm_${index}`, x: lm.x, y: lm.y, z: lm.z || 0, visibility: lm.visibility ?? 0.9, px: 0, py: 0,
          }))
        : null;
    }

    if (state.sourceMode === "dual_cam" && state.landmarkerFront && frontVideo.readyState >= 2 && frontVideo.videoWidth > 0) {
      if (frontVideo.currentTime !== state.lastVideoTimeFront) {
        state.lastVideoTimeFront = frontVideo.currentTime;
        const resFront = state.landmarkerFront.detectForVideo(frontVideo, now);
        state.latestFrontLms = resFront.landmarks?.[0]
          ? normalizeMediapipeLms(resFront.landmarks[0], frontVideo.videoWidth, frontVideo.videoHeight)
          : null;
      }
      drawVideoOverlay(frontCanvas, frontVideo, state.latestFrontLms, false, false);
    }

    // Draw crystal-clear glowing 60 FPS skeleton + joint angle arc directly on live video!
    drawVideoOverlay(sideCanvas, sideVideo, state.latestSideLms, state.mirrored, true);

    // Stream lightweight 2D + 3D World landmarks to Python Block 108 backend (WS or HTTP fallback)
    if (!state.wsInFlight && now - state.lastWsSentMs >= 45) {
      state.lastWsSentMs = now;
      dispatchLandmarks({
        side_landmarks: state.latestSideLms,
        side_world_landmarks: state.latestSideWorldLms,
        front_landmarks: state.sourceMode === "dual_cam" ? state.latestFrontLms : null,
        side_width: sideVideo.videoWidth,
        side_height: sideVideo.videoHeight,
        front_width: frontVideo.videoWidth || 640,
        front_height: frontVideo.videoHeight || 480,
        timestamp: now / 1000.0,
      });
    }
  } else if (state.useServerFallback && sideVideo.readyState >= 2 && sideVideo.videoWidth > 0) {
    // Seamless Python server-side JPEG inference fallback
    drawVideoOverlay(sideCanvas, sideVideo, state.latestSideLms, state.mirrored, true);
    if (!state.wsInFlight && now - state.lastWsSentMs >= 90 && state.ws?.readyState === 1) {
      state.wsInFlight = true;
      state.lastWsSentMs = now;
      offscreen.width = 640;
      offscreen.height = 480;
      offscreen.getContext("2d").drawImage(sideVideo, 0, 0, 640, 480);
      state.ws.send(JSON.stringify({
        type: "frame",
        side_frame: offscreen.toDataURL("image/jpeg", 0.72),
      }));
    }
  }

  state.rafId = requestAnimationFrame(renderLoop);
}

function normalizeMediapipeLms(rawList, vw, vh) {
  return rawList.map((lm, index) => ({
    index,
    name: `lm_${index}`,
    x: lm.x,
    y: lm.y,
    z: lm.z || 0,
    visibility: lm.visibility ?? 0.9,
    px: lm.x * vw,
    py: lm.y * vh,
  }));
}

// ---------------------------------------------------------------------------
// 5. Pixel-Accurate Skeleton + Glowing Angle Arc Renderer
// ---------------------------------------------------------------------------
function clearCanvas(canvas) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function syncCanvasSize(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return { w, h, dpr };
}

function drawVideoOverlay(canvas, video, lms, mirrored, isPrimary) {
  const { w, h, dpr } = syncCanvasSize(canvas);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  if (!lms || !lms.length) {
    if (isPrimary) {
      ctx.font = `600 ${Math.round(13 * dpr)}px 'JetBrains Mono', monospace`;
      ctx.fillStyle = "rgba(255,255,255,0.72)";
      ctx.textAlign = "center";
      ctx.fillText("STEP INTO FRAME SO TARGET JOINTS ARE VISIBLE", w / 2, h - 24 * dpr);
      ctx.textAlign = "left";
    }
    return;
  }

  // Exact object-fit: cover projection math so skeleton NEVER drifts from body!
  const vw = video.videoWidth || 640;
  const vh = video.videoHeight || 480;
  const scale = Math.max(w / vw, h / vh);
  const drawW = vw * scale;
  const drawH = vh * scale;
  const offX = (w - drawW) * 0.5;
  const offY = (h - drawH) * 0.5;

  const mapPt = (lm) => {
    const nx = mirrored ? 1.0 - lm.x : lm.x;
    return { x: offX + nx * drawW, y: offY + lm.y * drawH, vis: lm.visibility };
  };

  drawSkeletonAndAngles(ctx, lms, mapPt, dpr, isPrimary);
}

function drawSimCanvas(canvas, simLms) {
  const { w, h, dpr } = syncCanvasSize(canvas);
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#06070b";
  ctx.fillRect(0, 0, w, h);

  // Subtle architectural grid
  ctx.strokeStyle = "rgba(255,255,255,0.05)";
  ctx.lineWidth = 1;
  const step = 44 * dpr;
  for (let x = 0; x < w; x += step) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  for (let y = 0; y < h; y += step) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  // Floor line
  ctx.strokeStyle = "rgba(212,255,0,0.35)";
  ctx.lineWidth = 2 * dpr;
  ctx.beginPath(); ctx.moveTo(0, h * 0.9); ctx.lineTo(w, h * 0.9); ctx.stroke();

  const mapPt = (lm) => ({ x: lm.x * w, y: lm.y * h, vis: lm.visibility });
  drawSkeletonAndAngles(ctx, simLms, mapPt, dpr, true);
}

function drawSkeletonAndAngles(ctx, lms, mapPt, dpr, isPrimary) {
  const byIdx = {};
  lms.forEach((lm) => { byIdx[lm.index] = mapPt(lm); });

  const status = state.latestAnalysis?.form_status || "optimal";
  const color =
    status === "warning"
      ? "#ff2e55"
      : status === "caution"
      ? "#ffb800"
      : isPrimary
      ? "#d4ff00"
      : "#00f0ff";

  ctx.save();
  ctx.lineCap = "round";
  ctx.shadowColor = color;
  ctx.shadowBlur = 14 * dpr;
  ctx.strokeStyle = color;
  ctx.lineWidth = 4.2 * dpr;

  // Draw glowing skeleton bones
  BONE_CONNECTIONS.forEach(([a, b]) => {
    const pa = byIdx[a], pb = byIdx[b];
    if (pa && pb && pa.vis > 0.25 && pb.vis > 0.25) {
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
    }
  });

  // Draw glowing angle arc directly at active joint(s)
  if (isPrimary) {
    const meta = EXERCISE_META[state.exercise];
    const drawAngleAt = (ids, labelAngle) => {
      const [ia, ib, ic] = ids;
      const A = byIdx[ia], B = byIdx[ib], C = byIdx[ic];
      if (!A || !B || !C || Math.min(A.vis, B.vis, C.vis) < 0.25) return;

      const ang1 = Math.atan2(A.y - B.y, A.x - B.x);
      const ang2 = Math.atan2(C.y - B.y, C.x - B.x);
      let diff = ang2 - ang1;
      while (diff > Math.PI) diff -= 2 * Math.PI;
      while (diff < -Math.PI) diff += 2 * Math.PI;

      const r = 34 * dpr;
      ctx.save();
      ctx.shadowBlur = 0;
      ctx.beginPath();
      ctx.moveTo(B.x, B.y);
      ctx.arc(B.x, B.y, r, ang1, ang1 + diff, diff < 0);
      ctx.closePath();
      ctx.fillStyle = status === "warning" ? "rgba(255,46,85,0.28)" : "rgba(212,255,0,0.22)";
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2 * dpr;
      ctx.stroke();

      // Degree badge
      const deg = labelAngle ?? Math.round((Math.abs(diff) * 180) / Math.PI);
      const txt = `${Math.round(deg)}°`;
      ctx.font = `700 ${Math.round(16 * dpr)}px 'JetBrains Mono', monospace`;
      const tw = ctx.measureText(txt).width;
      const bx = B.x + 18 * dpr;
      const by = B.y - 24 * dpr;
      ctx.fillStyle = "rgba(5,5,7,0.88)";
      ctx.fillRect(bx - 6 * dpr, by - 16 * dpr, tw + 12 * dpr, 22 * dpr);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6 * dpr;
      ctx.strokeRect(bx - 6 * dpr, by - 16 * dpr, tw + 12 * dpr, 22 * dpr);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(txt, bx, by);
      ctx.restore();
    };

    if (state.exercise === "lunge") {
      drawAngleAt([23, 25, 27], state.latestAnalysis?.left_angle_deg);
      drawAngleAt([24, 26, 28], state.latestAnalysis?.right_angle_deg);
    } else {
      const lVis = meta.triplet.reduce((s, i) => s + (byIdx[i]?.vis || 0), 0);
      const rVis = meta.alt.reduce((s, i) => s + (byIdx[i]?.vis || 0), 0);
      drawAngleAt(lVis >= rVis ? meta.triplet : meta.alt, state.latestAnalysis?.primary_angle_deg);
    }
  }

  // Draw crisp joint nodes
  ctx.shadowBlur = 0;
  Object.entries(byIdx).forEach(([idxStr, p]) => {
    const idx = Number(idxStr);
    if (p.vis > 0.25 && KEY_JOINTS.has(idx)) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5.8 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.6 * dpr;
      ctx.stroke();
    }
  });

  ctx.restore();
}

// ---------------------------------------------------------------------------
// 6. Apply Authoritative Python Block 108 Analysis to Bold HUD
// ---------------------------------------------------------------------------
function applyBackendAnalysis(res) {
  state.latestAnalysis = res;
  if (state.useServerFallback && res.side_landmarks?.length) {
    state.latestSideLms = res.side_landmarks;
  }

  const counterBox = document.getElementById("counterBox");
  const giant = document.getElementById("giantValue");
  const phase = document.getElementById("phaseBanner");

  counterBox.classList.toggle("plank", Boolean(res.is_plank));
  counterBox.classList.toggle("warning", res.form_status === "warning");

  if (res.is_plank) {
    giant.textContent = `${res.hold_duration_sec.toFixed(1)}s`;
    document.getElementById("valBestHold").textContent = `${res.best_hold_sec.toFixed(1)}s`;
    document.getElementById("valBodyLine").textContent =
      res.alignment_angle_deg != null ? `${Math.round(res.alignment_angle_deg)}°` : "--°";
  } else {
    const reps = res.rep_count ?? 0;
    giant.textContent = String(reps).padStart(2, "0");
    if (reps > state.lastSpokenRep) {
      state.lastSpokenRep = reps;
      speakCoach(String(reps));
    }
    if (res.exercise === "lunge") {
      document.getElementById("valLeftKnee").textContent = res.left_angle_deg != null ? `${Math.round(res.left_angle_deg)}°` : "--°";
      document.getElementById("valRightKnee").textContent = res.right_angle_deg != null ? `${Math.round(res.right_angle_deg)}°` : "--°";
      document.getElementById("valLungeLR").textContent = `${res.left_rep_count ?? 0} / ${res.right_rep_count ?? 0}`;
    }
  }

  phase.textContent = res.phase;
  phase.className = "phase-banner";
  if (res.form_status === "warning") phase.classList.add("warning");
  else if (res.form_status === "caution") phase.classList.add("caution");

  document.getElementById("valPrimaryAngle").textContent =
    res.primary_angle_deg != null ? `${Math.round(res.primary_angle_deg)}°` : "--°";
  document.getElementById("valConfidence").textContent =
    res.form_score != null ? `${res.form_score}%` : `${Math.round((res.avg_visibility || 0) * 100)}%`;
  const mlTag = res.ml_confidence != null ? ` · ML ${Math.round(res.ml_confidence * 100)}%` : "";
  const srcTag = res.angle_source === "3d_world" ? " · 3D" : "";
  document.getElementById("formTag").textContent = `${res.form_status.toUpperCase()}${mlTag}${srcTag}`;

  // Coaching cues
  const list = document.getElementById("coachingList");
  const lines = [];
  (res.feedback || []).forEach((txt) => {
    const cls = res.form_status === "warning" ? "warn" : "";
    lines.push(`<li class="${cls}">${escapeHtml(txt)}</li>`);
    if (res.form_status === "warning") speakCoachThrottled(txt);
  });
  (res.front_coronal_feedback || []).forEach((txt) => {
    lines.push(`<li class="coronal">${escapeHtml(txt)}</li>`);
  });
  if (lines.length) list.innerHTML = lines.join("");

  // Sparkline history
  if (res.primary_angle_deg != null) {
    state.angleHistory.push(res.primary_angle_deg);
    if (state.angleHistory.length > 90) state.angleHistory.shift();
    drawSparkline();
  }
}

function speakCoach(text) {
  if (!state.voiceOn || !window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 1.15;
  window.speechSynthesis.speak(u);
}

function speakCoachThrottled(text) {
  if (!state.voiceOn) return;
  const now = performance.now();
  if (now - state.lastCueSpokenMs < 4200) return;
  state.lastCueSpokenMs = now;
  speakCoach(text.replace(/\(.*?\)/g, ""));
}

function drawSparkline() {
  const canvas = document.getElementById("sparkCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const meta = EXERCISE_META[state.exercise];
  const mapY = (d) => H - 8 - ((Math.max(20, Math.min(190, d)) - 20) / 170) * (H - 16);

  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(0,240,255,0.35)";
  ctx.beginPath(); ctx.moveTo(0, mapY(meta.low)); ctx.lineTo(W, mapY(meta.low)); ctx.stroke();
  ctx.strokeStyle = "rgba(212,255,0,0.35)";
  ctx.beginPath(); ctx.moveTo(0, mapY(meta.high)); ctx.lineTo(W, mapY(meta.high)); ctx.stroke();
  ctx.setLineDash([]);

  const arr = state.angleHistory;
  if (arr.length < 2) return;
  ctx.beginPath();
  arr.forEach((v, i) => {
    const x = (i / (arr.length - 1)) * (W - 8) + 4;
    const y = mapY(v);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = state.exercise === "plank" ? "#ffb800" : "#d4ff00";
  ctx.lineWidth = 2.6;
  ctx.stroke();
}

// ---------------------------------------------------------------------------
// 7. Interactive Demo Simulator Generator (all 5 exercises)
// ---------------------------------------------------------------------------
function generateSimulatedLandmarks(exercise, tSec) {
  const W = 640, H = 480;
  const cycle = 0.5 * (1 - Math.cos(tSec * 2.1));
  const simForm = document.getElementById("simFormSelect")?.value || "good";
  const pts = {};
  const set = (idx, x, y) => {
    pts[idx] = { index: idx, name: `lm_${idx}`, x: x / W, y: y / H, z: 0, visibility: 0.97, px: x, py: y };
  };

  if (exercise === "squat") {
    const drop = 105 * cycle, hipBack = -55 * cycle, kneeFwd = 46 * cycle;
    const ax = 330, ay = 425, kx = ax + kneeFwd, ky = 318 + drop * 0.12;
    const hx = ax + hipBack - 10, hy = 212 + drop, sx = hx + 26 * cycle, sy = hy - 115;
    set(0, sx + 12, sy - 42);
    set(11, sx, sy); set(12, sx, sy);
    set(13, sx + 48, sy + 40); set(14, sx + 48, sy + 40);
    set(15, sx + 94, sy + 30); set(16, sx + 94, sy + 30);
    set(23, hx, hy); set(24, hx, hy);
    set(25, kx, ky); set(26, kx, ky);
    set(27, ax, ay); set(28, ax, ay);
    set(29, ax - 14, ay + 10); set(30, ax - 14, ay + 10);
    set(31, ax + 34, ay + 10); set(32, ax + 34, ay + 10);
  } else if (exercise === "pushup") {
    const wx = 195, wy = 395, drop = 72 * cycle;
    const shY = 235 + drop, shX = 198 + 14 * cycle;
    const elX = 195 - 58 * cycle, elY = 315 + drop * 0.25;
    const ankX = 515, ankY = 390, hipX = (shX + ankX) * 0.5, hipY = (shY + ankY) * 0.5;
    set(0, shX - 36, shY - 12);
    set(11, shX, shY); set(12, shX, shY);
    set(13, elX, elY); set(14, elX, elY);
    set(15, wx, wy); set(16, wx, wy);
    set(23, hipX, hipY); set(24, hipX, hipY);
    set(25, hipX + 82, hipY + 34); set(26, hipX + 82, hipY + 34);
    set(27, ankX, ankY); set(28, ankX, ankY);
    set(29, ankX + 10, ankY + 8); set(30, ankX + 10, ankY + 8);
  } else if (exercise === "bicep_curl") {
    const sx = 310, sy = 148, ex = 316, ey = 252;
    const th = ((15 + 135 * cycle) * Math.PI) / 180;
    const wx = ex + Math.sin(th) * 96, wy = ey + Math.cos(th) * 96;
    set(0, sx + 14, sy - 46);
    set(11, sx, sy); set(12, sx, sy);
    set(13, ex, ey); set(14, ex, ey);
    set(15, wx, wy); set(16, wx, wy);
    set(23, sx, 286); set(24, sx, 286);
    set(25, sx + 4, 368); set(26, sx + 4, 368);
    set(27, sx, 442); set(28, sx, 442);
  } else if (exercise === "lunge") {
    const leftLead = Math.floor((tSec * 2.1) / (2 * Math.PI)) % 2 === 0;
    const drop = 86 * cycle, hx = 320, hy = 212 + drop, sx = 322, sy = hy - 118;
    const fA = { x: 420, y: 425 }, fK = { x: 382 + 46 * cycle, y: 318 + 12 * cycle };
    const bA = { x: 205, y: 416 }, bK = { x: 266 - 14 * cycle, y: 318 + 86 * cycle };
    set(0, sx + 10, sy - 44);
    set(11, sx, sy); set(12, sx, sy);
    set(13, sx - 12, sy + 64); set(14, sx + 12, sy + 64);
    set(15, sx - 10, sy + 112); set(16, sx + 10, sy + 112);
    set(23, hx, hy); set(24, hx, hy);
    if (leftLead) {
      set(25, fK.x, fK.y); set(27, fA.x, fA.y); set(26, bK.x, bK.y); set(28, bA.x, bA.y);
    } else {
      set(26, fK.x, fK.y); set(28, fA.x, fA.y); set(25, bK.x, bK.y); set(27, bA.x, bA.y);
    }
  } else {
    const sx = 175, sy = 285, ankX = 525, ankY = 335;
    let hipY = (sy + ankY) * 0.5 + 3 * Math.sin(tSec * 2.0);
    if (simForm === "plank_sag") hipY += 74;
    if (simForm === "plank_pike") hipY -= 78;
    const hipX = (sx + ankX) * 0.5;
    set(0, sx - 44, sy - 10);
    set(11, sx, sy); set(12, sx, sy);
    set(13, sx - 2, 378); set(14, sx - 2, 378);
    set(15, sx - 64, 382); set(16, sx - 64, 382);
    set(23, hipX, hipY); set(24, hipX, hipY);
    set(25, (hipX + ankX) * 0.5, (hipY + ankY) * 0.5);
    set(26, (hipX + ankX) * 0.5, (hipY + ankY) * 0.5);
    set(27, ankX, ankY); set(28, ankX, ankY);
  }
  return Object.values(pts);
}

// ---------------------------------------------------------------------------
// 8. UI Wiring
// ---------------------------------------------------------------------------
function updateExerciseUI() {
  const meta = EXERCISE_META[state.exercise];
  const isPlank = state.exercise === "plank";
  const isLunge = state.exercise === "lunge";

  document.getElementById("counterKicker").textContent = isPlank ? "HOLD DURATION (NO REPS)" : isLunge ? "LUNGE REPS" : "REPETITIONS";
  document.getElementById("giantValue").textContent = isPlank ? "0.0s" : "00";
  document.getElementById("phaseBanner").textContent = "READY";
  document.getElementById("phaseBanner").className = "phase-banner";
  document.getElementById("counterBox").className = isPlank ? "hero-counter-box plank" : "hero-counter-box";
  document.getElementById("lungeRow").classList.toggle("hidden", !isLunge);
  document.getElementById("plankRow").classList.toggle("hidden", !isPlank);
  document.getElementById("primaryAngleLabel").textContent = meta.angleLabel;
  document.getElementById("thresholdTag").textContent = meta.thresh;

  state.angleHistory = [];
  state.lastSpokenRep = 0;
  drawSparkline();
}

function updateSourceUI() {
  const m = state.sourceMode;
  const isDual = m === "dual_cam";
  document.getElementById("viewportGrid").className = isDual ? "camera-viewport-grid dual" : "camera-viewport-grid";
  document.getElementById("frontViewport").classList.toggle("hidden", !isDual);
  document.getElementById("camSelectWrap").classList.toggle("hidden", m !== "laptop_cam" && m !== "dual_cam");
  document.getElementById("cam2Wrap").classList.toggle("hidden", !isDual);
  document.getElementById("videoFileWrap").classList.toggle("hidden", m !== "video_file");
  document.getElementById("simModeWrap").classList.toggle("hidden", m !== "simulator");
}

document.addEventListener("DOMContentLoaded", () => {
  syncCameraHardware(false);
  watchCameraHotPlug(() => syncCameraHardware(true));
  updateExerciseUI();
  updateSourceUI();

  document.querySelectorAll("#exerciseSwitcher .ex-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#exerciseSwitcher .ex-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.exercise = btn.dataset.ex;
      updateExerciseUI();
      if (state.ws?.readyState === 1) {
        state.ws.send(JSON.stringify({ type: "config", exercise: state.exercise }));
      }
    });
  });

  document.getElementById("btnActivateCam")?.addEventListener("click", () => {
    state.sourceMode = "laptop_cam";
    document.getElementById("sourceMode").value = "laptop_cam";
    updateSourceUI();
    startSession();
  });

  document.getElementById("btnActivateDualCam")?.addEventListener("click", () => {
    state.sourceMode = "dual_cam";
    document.getElementById("sourceMode").value = "dual_cam";
    updateSourceUI();
    startSession();
  });

  document.getElementById("btnSwapCams")?.addEventListener("click", async () => {
    const c1 = document.getElementById("selectCam1");
    const c2 = document.getElementById("selectCam2");
    if (!c1 || !c2) return;
    const tmp = c1.value;
    c1.value = c2.value;
    c2.value = tmp;
    showToast("Swapped Front [100] and Side [101] cameras.");
    if (state.running && state.sourceMode === "dual_cam") {
      stopSession();
      await startSession();
    }
  });

  document.getElementById("btnLaunchSimQuick")?.addEventListener("click", () => {
    state.sourceMode = "simulator";
    document.getElementById("sourceMode").value = "simulator";
    updateSourceUI();
    startSession();
  });

  document.getElementById("btnToggleCam")?.addEventListener("click", () => {
    if (state.running) stopSession();
    else startSession();
  });

  document.getElementById("btnMirror")?.addEventListener("click", (e) => {
    state.mirrored = !state.mirrored;
    document.getElementById("sideVideo").classList.toggle("mirrored", state.mirrored);
    e.currentTarget.textContent = `Mirror: ${state.mirrored ? "ON" : "OFF"}`;
  });

  document.getElementById("btnVoice")?.addEventListener("click", (e) => {
    state.voiceOn = !state.voiceOn;
    e.currentTarget.textContent = `Voice Coach: ${state.voiceOn ? "ON" : "OFF"}`;
    if (state.voiceOn) speakCoach("Voice coach active");
  });

  document.getElementById("btnReset")?.addEventListener("click", () => {
    updateExerciseUI();
    state.httpResetNext = true;
    if (state.ws?.readyState === 1) state.ws.send(JSON.stringify({ type: "reset" }));
    showToast("Counter reset.");
  });

  document.getElementById("btnToggleOptions")?.addEventListener("click", () => {
    document.getElementById("optionsDrawer").classList.toggle("hidden");
  });

  document.getElementById("sourceMode")?.addEventListener("change", (e) => {
    if (state.running) stopSession();
    state.sourceMode = e.target.value;
    updateSourceUI();
  });

  document.getElementById("btnSaveWorkout")?.addEventListener("click", async () => {
    if (state.ws?.readyState === 1) {
      state.ws.send(JSON.stringify({ type: "save_session" }));
    } else if (state.latestAnalysis) {
      const r = state.latestAnalysis;
      const summary = {
        session_id: `EX-${Math.random().toString(16).slice(2, 10).toUpperCase()}`,
        timestamp: new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC",
        exercise: r.exercise,
        mode: r.mode,
        rep_count: r.is_plank ? null : r.rep_count,
        hold_duration_sec: r.hold_duration_sec,
        best_hold_sec: r.best_hold_sec,
        stereo_3d_used: Boolean(r.stereo_3d?.active),
        notes: r.feedback || [],
      };
      persistSessionLocal(summary);
      await fetch("/api/exercise/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(summary),
      }).catch(() => {});
      showToast(`Saved ${r.exercise.replace("_", " ")} session to Combined Report.`);
    } else {
      showToast("Start a workout session first before saving to report.");
    }
  });
});
