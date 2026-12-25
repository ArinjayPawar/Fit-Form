/* ============================================================================
   FITFORM DUAL-CAMERA HARDWARE MANAGER (Laptop Built-in + External USB Webcam)
   - Hot-plug detection via navigator.mediaDevices 'devicechange'
   - Auto-classifies Built-in Laptop Cam (Front) vs External USB Cam (Side)
   - Zero duplicate-camera bug (strict distinct exact deviceIds after permission)
   - USB bandwidth safe (640x480 @ 30fps in dual-cam to prevent Windows NotReadableError)
============================================================================ */

const BUILTIN_REGEX = /integrated|built[- ]?in|internal|facetime|truevision|easycamera|chicony|realtek|hp |dell |lenovo|asus|acer|surface|ir camera/i;
const EXTERNAL_USB_REGEX = /usb|logitech|c270|c310|c920|c922|brio|razer|elgato|anker|insta360|uvc|external|droidcam|iriun|camo/i;

export function classifyCameraRole(label = "") {
  if (EXTERNAL_USB_REGEX.test(label) && !BUILTIN_REGEX.test(label)) return "usb";
  if (BUILTIN_REGEX.test(label)) return "laptop";
  return "unknown";
}

export async function listCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const all = await navigator.mediaDevices.enumerateDevices();
  return all
    .filter((d) => d.kind === "videoinput")
    .map((d, idx) => ({
      deviceId: d.deviceId,
      label: d.label || `Camera ${idx + 1}`,
      hasRealLabel: Boolean(d.label),
      role: classifyCameraRole(d.label || ""),
    }));
}

/**
 * Ensure browser camera permission has been granted so enumerateDevices() returns
 * real deviceIds & hardware labels before picking Laptop vs USB cameras.
 */
export async function ensureCameraLabels() {
  let cams = await listCameras();
  if (cams.length > 0 && cams.every((c) => c.deviceId && c.hasRealLabel)) {
    return cams;
  }
  const probe = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  probe.getTracks().forEach((t) => t.stop());
  cams = await listCameras();
  return cams;
}

/**
 * Pick recommended (sideCam, frontCam) pair from detected videoinput devices.
 * Convention: Built-in Laptop Camera = Front View [100]; External USB Webcam = Side View [101].
 */
export function pickDefaultDualPair(cams) {
  if (!cams.length) return { sideId: "", frontId: "" };
  if (cams.length === 1) return { sideId: cams[0].deviceId, frontId: "" };

  const laptop = cams.find((c) => c.role === "laptop") || cams[0];
  const usb = cams.find((c) => c.deviceId !== laptop.deviceId && c.role === "usb")
    || cams.find((c) => c.deviceId !== laptop.deviceId);

  return {
    frontId: laptop.deviceId,
    sideId: usb ? usb.deviceId : cams[1].deviceId,
  };
}

/**
 * Open a specific camera cleanly.
 * When strictDeviceId=true (dual-cam mode), NEVER falls back to another camera!
 * In dual-cam mode, prefers 640x480@30fps to prevent Windows USB bus bandwidth crashes.
 */
export async function openVideoStream(deviceId, { dualMode = false, strictDeviceId = false } = {}) {
  const attempts = [];
  const targetW = dualMode ? 640 : 1280;
  const targetH = dualMode ? 480 : 720;

  if (deviceId) {
    attempts.push({
      video: {
        deviceId: { exact: deviceId },
        width: { ideal: targetW },
        height: { ideal: targetH },
        frameRate: { ideal: 30, max: 30 },
      },
      audio: false,
    });
    if (dualMode) {
      attempts.push({
        video: { deviceId: { exact: deviceId }, width: { ideal: 480 }, height: { ideal: 360 } },
        audio: false,
      });
    }
    attempts.push({ video: { deviceId: { exact: deviceId } }, audio: false });
  }

  if (!strictDeviceId) {
    attempts.push({ video: { facingMode: "user", width: { ideal: targetW }, height: { ideal: targetH } }, audio: false });
    attempts.push({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    attempts.push({ video: true, audio: false });
  }

  let lastErr = null;
  for (const c of attempts) {
    try {
      return await navigator.mediaDevices.getUserMedia(c);
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error("Unable to open requested camera.");
}

/**
 * Subscribe to live USB camera plug / unplug hot-plug events.
 */
export function watchCameraHotPlug(callback) {
  if (!navigator.mediaDevices?.addEventListener) return () => {};
  const handler = async () => {
    const cams = await listCameras();
    callback(cams);
  };
  navigator.mediaDevices.addEventListener("devicechange", handler);
  return () => navigator.mediaDevices.removeEventListener("devicechange", handler);
}
