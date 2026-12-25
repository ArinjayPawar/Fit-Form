/* FitForm Combined Report (Block 110) + Real Three.js Stereo 3D Lab (Block 109) */

import * as THREE from "/static/vendor/three/three.module.js";
import { escapeHtml, showToast } from "/static/js/common.js";

const BONES_3D = [
  [11, 12], [11, 23], [12, 24], [23, 24],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [27, 29],
  [24, 26], [26, 28], [28, 30],
  [0, 11], [0, 12],
];

let latestReport = null;

// ---------------------------------------------------------------------------
// 1. Combined Report Renderer (Block 110)
// ---------------------------------------------------------------------------
async function loadReport() {
  const root = document.getElementById("reportRoot");
  try {
    const res = await fetch("/api/report/combined");
    const rpt = await res.json();

    // Merge browser localStorage cache seamlessly for stateless serverless deployments
    try {
      if (!rpt.anthropometry) {
        const cachedAnth = JSON.parse(localStorage.getItem("fitform_last_scan") || "null");
        if (cachedAnth) rpt.anthropometry = cachedAnth;
      }
      const cachedSessions = JSON.parse(localStorage.getItem("fitform_exercise_sessions") || "[]");
      const seen = new Set((rpt.exercise_sessions || []).map((s) => s.session_id));
      for (const s of cachedSessions) {
        if (!seen.has(s.session_id)) {
          rpt.exercise_sessions.push(s);
          seen.add(s.session_id);
        }
      }
    } catch { /* ignore storage parse error */ }

    latestReport = rpt;
    renderReport(rpt, root);
  } catch (err) {
    root.innerHTML = `<div class="surface-card">Failed to load report: ${escapeHtml(err.message)}</div>`;
  }
}

function renderReport(rpt, root) {
  const anth = rpt.anthropometry;
  const sessions = rpt.exercise_sessions || [];

  const anthBlock = !anth
    ? `<div class="surface-card">
         <div class="card-title-row"><h2>Dual-View Anthropometry &amp; IFIS</h2><a href="/scan" class="btn btn-volt btn-sm no-print">Run Body Scan &rarr;</a></div>
         <p style="color:var(--muted);margin:0;">No body scan recorded in this session yet.</p>
       </div>`
    : `<div class="surface-card">
         <div class="card-title-row">
           <h2>Dual-View Anthropometry &amp; IFIS</h2>
           <span class="mono-tag">${escapeHtml(anth.session_id)} &middot; ${escapeHtml(anth.timestamp)}</span>
         </div>
         <div class="circ-strip" style="margin-top:0;margin-bottom:18px;">
           ${["shoulder", "waist", "hip"].map((k) => {
             const m = anth.measurements[k];
             return `<div class="circ-card ${k}" style="padding:16px;">
               <div class="mono-tag">${k}</div>
               <div class="circ-big" style="font-size:2.6rem;">${m.circumference_cm.toFixed(1)} cm</div>
               <div class="mono-tag">a=${m.semi_axis_a_cm} cm &middot; b=${m.semi_axis_b_cm} cm</div>
             </div>`;
           }).join("")}
         </div>
         <div class="indices-strip" style="margin-top:0;">
           ${[anth.indices.bmi, anth.indices.whr, anth.indices.whtr, anth.indices.absi, anth.indices.v_taper].map((item) => `
             <div class="idx-card" style="padding:14px;">
               <div class="code">${escapeHtml(item.code)}</div>
               <div class="num" style="font-size:2.1rem;">${item.value}</div>
               <div class="cat">${escapeHtml(item.category)}</div>
             </div>`).join("")}
         </div>
         <div style="margin-top:16px;padding-top:14px;border-top:1px solid var(--line);display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap;">
           <div><strong>IFIS Classification:</strong> ${escapeHtml(anth.ifis.classification)}</div>
           <div class="mono-tag">&mu;=${anth.ifis.aggregate_mu.toFixed(2)} &middot; &nu;=${anth.ifis.aggregate_nu.toFixed(2)} &middot; &pi;=${anth.ifis.aggregate_pi.toFixed(2)} &middot; Confidence ${anth.ifis.confidence_percent.toFixed(0)}%</div>
         </div>
       </div>`;

  const exBlock = !sessions.length
    ? `<div class="surface-card">
         <div class="card-title-row"><h2>Logged Exercise Sessions</h2><a href="/workout" class="btn btn-volt btn-sm no-print">Open Live Camera &rarr;</a></div>
         <p style="color:var(--muted);margin:0;">No workouts saved yet. Train in Live Camera and hit Save to Report.</p>
       </div>`
    : `<div class="surface-card">
         <div class="card-title-row">
           <h2>Logged Exercise Sessions (${sessions.length})</h2>
           <button id="btnClearSessions" class="btn btn-ghost btn-sm no-print">Clear Logs</button>
         </div>
         <table class="clean-table">
           <thead>
             <tr><th>Session</th><th>Exercise</th><th>Reps</th><th>Plank Hold</th><th>ROM Angles</th><th>Stereo</th></tr>
           </thead>
           <tbody>
             ${sessions.map((s) => {
               const isPlank = s.exercise === "plank";
               return `<tr>
                 <td><code>${escapeHtml(s.session_id)}</code></td>
                 <td style="text-transform:capitalize;font-weight:700;">${escapeHtml(s.exercise.replace("_", " "))}</td>
                 <td>${isPlank ? '<span class="mono-tag">N/A (Hold Mode)</span>' : `<strong>${s.rep_count ?? 0}</strong>`}</td>
                 <td>${isPlank ? `<strong>${s.hold_duration_sec.toFixed(1)}s</strong> (best ${s.best_hold_sec.toFixed(1)}s)` : "—"}</td>
                 <td>${s.min_angle_deg != null ? `${s.min_angle_deg}° – ${s.max_angle_deg}°` : "—"}</td>
                 <td>${s.stereo_3d_used ? "3D Active" : "2D"}</td>
               </tr>`;
             }).join("")}
           </tbody>
         </table>
       </div>`;

  root.innerHTML = `${anthBlock}${exBlock}
    <div class="mono-tag" style="padding:0 4px;">Report ${escapeHtml(rpt.report_id)} &middot; ${escapeHtml(rpt.generated_at)} &middot; ${escapeHtml(rpt.disclaimer)}</div>`;

  document.getElementById("btnClearSessions")?.addEventListener("click", async () => {
    await fetch("/api/report/exercises", { method: "DELETE" });
    localStorage.removeItem("fitform_exercise_sessions");
    showToast("Cleared exercise logs.");
    loadReport();
  });
}

// ---------------------------------------------------------------------------
// 2. Real Three.js WebGL 3D Stereo Skeleton Scene (Block 109)
// ---------------------------------------------------------------------------
let threeState = null;

function initThreeStereoViewport() {
  const host = document.getElementById("threeStereoHost");
  if (!host) return;
  const w = host.clientWidth || 560;
  const h = host.clientHeight || 440;

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h);
  host.innerHTML = "";
  host.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 100);

  // Lights
  scene.add(new THREE.AmbientLight(0xffffff, 0.7));
  const dir = new THREE.DirectionalLight(0xd4ff00, 1.4);
  dir.position.set(4, 6, 5);
  scene.add(dir);
  const rim = new THREE.DirectionalLight(0x00f0ff, 1.0);
  rim.position.set(-5, 3, -4);
  scene.add(rim);

  // Architectural floor grid
  const grid = new THREE.GridHelper(6, 16, 0xd4ff00, 0x262b3b);
  grid.position.y = -0.95;
  scene.add(grid);

  // Camera rig indicator cubes (Front + Side)
  const camMat1 = new THREE.MeshBasicMaterial({ color: 0x00f0ff, wireframe: true });
  const cam1 = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.3, 4), camMat1);
  cam1.rotation.x = Math.PI / 2;
  cam1.position.set(0, 0.1, 2.0);
  scene.add(cam1);

  const camMat2 = new THREE.MeshBasicMaterial({ color: 0xd4ff00, wireframe: true });
  const cam2 = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.3, 4), camMat2);
  cam2.rotation.z = Math.PI / 2;
  cam2.position.set(2.0, 0.1, 0);
  scene.add(cam2);

  const skelGroup = new THREE.Group();
  scene.add(skelGroup);

  const orbit = { yaw: 0.65, pitch: 0.28, dist: 4.3, dragging: false, lx: 0, ly: 0 };

  function updateCam() {
    camera.position.set(
      Math.sin(orbit.yaw) * Math.cos(orbit.pitch) * orbit.dist,
      Math.sin(orbit.pitch) * orbit.dist + 0.15,
      Math.cos(orbit.yaw) * Math.cos(orbit.pitch) * orbit.dist
    );
    camera.lookAt(0, 0, 0);
  }
  updateCam();

  host.addEventListener("pointerdown", (e) => {
    orbit.dragging = true; orbit.lx = e.clientX; orbit.ly = e.clientY;
    host.setPointerCapture(e.pointerId);
  });
  host.addEventListener("pointermove", (e) => {
    if (!orbit.dragging) return;
    orbit.yaw -= (e.clientX - orbit.lx) * 0.01;
    orbit.pitch = Math.max(-1.0, Math.min(1.1, orbit.pitch + (e.clientY - orbit.ly) * 0.01));
    orbit.lx = e.clientX; orbit.ly = e.clientY;
    updateCam();
  });
  host.addEventListener("pointerup", () => { orbit.dragging = false; });

  window.addEventListener("resize", () => {
    const nw = host.clientWidth || 560, nh = host.clientHeight || 440;
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh);
  });

  function loop() {
    requestAnimationFrame(loop);
    if (!orbit.dragging) {
      orbit.yaw += 0.003;
      updateCam();
    }
    renderer.render(scene, camera);
  }
  loop();

  threeState = { scene, skelGroup };
}

function render3DSkeletonMeshes(data) {
  if (!threeState) return;
  const { skelGroup } = threeState;
  while (skelGroup.children.length) skelGroup.remove(skelGroup.children[0]);

  const readout = document.getElementById("stereoReadout");
  if (!data || !data.active || !data.landmarks_3d?.length) {
    readout.textContent = data?.reason || "Stereo inactive — 2D fallback mode.";
    return;
  }

  // Map cm coordinates centered around (0, 0, 200) -> Three.js meters (+Y up!)
  const map = {};
  data.landmarks_3d.forEach((pt) => {
    map[pt.index] = new THREE.Vector3(pt.x / 100.0, -pt.y / 100.0, (pt.z - 200.0) / 100.0);
  });

  const jointGeo = new THREE.SphereGeometry(0.048, 16, 16);
  const jointMat = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xd4ff00, emissiveIntensity: 0.6 });
  Object.values(map).forEach((pos) => {
    const m = new THREE.Mesh(jointGeo, jointMat);
    m.position.copy(pos);
    skelGroup.add(m);
  });

  const boneMat = new THREE.MeshStandardMaterial({ color: 0x00f0ff, emissive: 0x00f0ff, emissiveIntensity: 0.35, metalness: 0.4, roughness: 0.3 });
  const up = new THREE.Vector3(0, 1, 0);
  BONES_3D.forEach(([a, b]) => {
    if (!map[a] || !map[b]) return;
    const dir = new THREE.Vector3().subVectors(map[b], map[a]);
    const len = dir.length();
    if (len < 1e-4) return;
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, len, 10), boneMat);
    cyl.position.copy(map[a]).addScaledVector(dir, 0.5);
    cyl.quaternion.setFromUnitVectors(up, dir.clone().normalize());
    skelGroup.add(cyl);
  });

  const angs = Object.entries(data.angles_3d || {}).map(([k, v]) => `${k.replace("_3d", "")}: ${v}°`).join(" · ");
  readout.textContent = `3D ACTIVE · ${data.reconstructed_count} joints · Reproj Error ${data.mean_reprojection_error_px} px · ${angs}`;
}

// ---------------------------------------------------------------------------
// 3. Stereo Calibration Controls & Figure 1 Drawer
// ---------------------------------------------------------------------------
let animTimer = null;
let animPhase = 0;

function updateStereoStatus(st) {
  const banner = document.getElementById("stereoBanner");
  const errBox = document.getElementById("stereoErrBox");
  errBox.classList.add("hidden");
  if (st.active && st.valid) {
    banner.textContent = `STATUS: ACTIVE 3D · ${st.name} (Baseline ${st.baseline} ${st.units})`;
    banner.style.color = "var(--volt)";
  } else if (st.errors?.length) {
    banner.textContent = "STATUS: INVALID REJECTED · 2D FALLBACK ACTIVE";
    banner.style.color = "var(--crimson)";
    errBox.textContent = st.errors.join(" | ");
    errBox.classList.remove("hidden");
  } else {
    banner.textContent = "STATUS: 2D FALLBACK MODE";
    banner.style.color = "var(--muted)";
  }
}

async function triangulateDemo() {
  const ex = document.getElementById("demoExSelect").value;
  const res = await fetch(`/api/stereo/demo-triangulate?exercise=${encodeURIComponent(ex)}&phase_t=${animPhase.toFixed(3)}`, { method: "POST" });
  render3DSkeletonMeshes(await res.json());
}

async function initStereoPanel() {
  const [stRes, sampleRes, archRes] = await Promise.all([
    fetch("/api/stereo/status"),
    fetch("/api/stereo/sample-config"),
    fetch("/api/architecture"),
  ]);
  const st = await stRes.json();
  const sample = await sampleRes.json();
  const arch = await archRes.json();

  updateStereoStatus(st);
  document.getElementById("calibEditor").value = JSON.stringify(sample, null, 2);

  document.getElementById("archBlocksGrid").innerHTML = arch.blocks.map((b) => `
    <div style="padding:10px 12px;border-radius:10px;background:var(--bg);border:1px solid var(--line);display:flex;gap:10px;">
      <strong style="font-family:var(--font-mono);color:var(--volt);">${b.numeral}</strong>
      <span style="font-size:0.84rem;">${escapeHtml(b.component)}${b.optional ? ' <em style="color:var(--amber);">(Optional)</em>' : ""}</span>
    </div>`).join("");

  if (st.active) await triangulateDemo();
}

document.addEventListener("DOMContentLoaded", () => {
  loadReport();
  initThreeStereoViewport();
  initStereoPanel();

  document.getElementById("btnRefresh")?.addEventListener("click", loadReport);
  document.getElementById("btnPrint")?.addEventListener("click", () => window.print());
  document.getElementById("btnExportJson")?.addEventListener("click", () => {
    if (!latestReport) return;
    const clean = structuredClone(latestReport);
    if (clean.anthropometry) {
      clean.anthropometry.annotated_front_b64 = "[omitted]";
      clean.anthropometry.annotated_side_b64 = "[omitted]";
      clean.anthropometry.silhouette_front_b64 = "[omitted]";
      clean.anthropometry.silhouette_side_b64 = "[omitted]";
    }
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = `${clean.report_id}.json`; a.click();
    URL.revokeObjectURL(url);
    showToast("Exported FitForm report JSON.");
  });

  document.getElementById("btnLoadSampleRig")?.addEventListener("click", async () => {
    const [stRes, sampleRes] = await Promise.all([
      fetch("/api/stereo/load-sample", { method: "POST" }),
      fetch("/api/stereo/sample-config"),
    ]);
    updateStereoStatus(await stRes.json());
    document.getElementById("calibEditor").value = JSON.stringify(await sampleRes.json(), null, 2);
    await triangulateDemo();
    showToast("Loaded sample 90° stereo rig.");
  });

  document.getElementById("btnTestBadRig")?.addEventListener("click", async () => {
    const bad = {
      name: "Invalid Rig",
      units: "cm",
      camera_front: { width: 640, height: 480, camera_matrix: [[-500, 0, 320], [0, 500, 240], [0, 0, 1]], dist_coeffs: [0, 0, 0, 0, 0] },
      camera_side: { width: 640, height: 480, camera_matrix: [[500, 0, 320], [0, 500, 240], [0, 0, 1]], dist_coeffs: [0, 0, 0, 0, 0] },
      extrinsics: { R: [[2, 0, 0], [0, 1, 0], [0, 0, 1]], T: [0, 0, 0] },
    };
    document.getElementById("calibEditor").value = JSON.stringify(bad, null, 2);
    const res = await fetch("/api/stereo/configure", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(bad) });
    updateStereoStatus(await res.json());
    render3DSkeletonMeshes({ active: false, reason: "Invalid calibration rejected — safely continuing in 2D mode." });
  });

  document.getElementById("btnDisableStereo")?.addEventListener("click", async () => {
    const res = await fetch("/api/stereo/clear", { method: "POST" });
    updateStereoStatus(await res.json());
    render3DSkeletonMeshes({ active: false, reason: "Stereo disabled — 2D fallback active." });
  });

  document.getElementById("btnApplyCalib")?.addEventListener("click", async () => {
    try {
      const parsed = JSON.parse(document.getElementById("calibEditor").value);
      const res = await fetch("/api/stereo/configure", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(parsed) });
      const data = await res.json();
      updateStereoStatus(data);
      if (data.valid) await triangulateDemo();
    } catch (e) {
      updateStereoStatus({ valid: false, active: false, errors: [e.message] });
    }
  });

  document.getElementById("uploadCalib")?.addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    document.getElementById("calibEditor").value = await f.text();
    document.getElementById("btnApplyCalib").click();
  });

  document.getElementById("btnAnimate3D")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    if (animTimer) {
      clearInterval(animTimer); animTimer = null;
      btn.textContent = "Animate 3D";
      return;
    }
    const st = await (await fetch("/api/stereo/status")).json();
    if (!st.active) {
      updateStereoStatus(await (await fetch("/api/stereo/load-sample", { method: "POST" })).json());
    }
    btn.textContent = "Stop 3D";
    await triangulateDemo();
    animTimer = setInterval(async () => {
      animPhase = (animPhase + 0.06) % 1.0;
      await triangulateDemo();
    }, 130);
  });

  document.getElementById("demoExSelect")?.addEventListener("change", () => triangulateDemo());
});
