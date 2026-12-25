# FitForm: Integrated Dual-View Anthropometry & Fitness Assessment System

FitForm combines **dual-view elliptical body measurement**, **Atanassov Intuitionistic Fuzzy Logic (IFIS) uncertainty assessment**, **60 FPS real-time laptop camera exercise monitoring (Squat, Push-up, Bicep Curl, bilateral Lunge, and time-based Plank hold)**, and **optional calibrated Three.js Stereo 3D landmark reconstruction** in a unified Python FastAPI + WebGL platform.

- **Live Deployment**: https://fit-form-eight.vercel.app
- **Pages**:
  - `/` — ThreeUI-inspired Three.js GLSL WebGL 3D Landing Page
  - `/workout` — 60 FPS Live Laptop Camera Trainer
  - `/scan` — Dual-View Body Scan & Atanassov IFIS Assessment
  - `/report` — Unified Fitness Report & Three.js Stereo 3D Lab

## Figure 1 System Architecture Mapping (Blocks 100–110)

| Numeral | Component | Implementation |
|---:|---|---|
| **100** | Front-view image or front camera input | `frontend/scan.html`, `frontend/workout.html` |
| **101** | Side-view image or side camera input | `frontend/scan.html`, `frontend/workout.html` |
| **102** | Web interface for image capture and user data | `frontend/` (`index.html`, `workout.html`, `scan.html`, `report.html`) |
| **103** | Python backend and image-processing unit | `main.py`, `backend/app.py` (FastAPI + WebSocket + HTTP fallback) |
| **104** | Pose-landmark detection and body-segmentation unit | Local MediaPipe WebGL (`frontend/vendor/mediapipe/`) + `backend/modules/vision.py` |
| **105** | Dual-view anthropometry measurement unit | `backend/modules/anthropometry.py` ($\alpha_F, \alpha_S$, arm-isolated scanlines, Ramanujan ellipse) |
| **106** | BMI and body-ratio calculation unit | `backend/modules/indices.py` (BMI, WHR, WHtR, ABSI, V-Taper) |
| **107** | Intuitionistic fuzzy assessment unit | `backend/modules/ifis.py` (Atanassov $\mu, \nu, \pi = 1 - \mu - \nu$) |
| **108** | Exercise angle, repetition and hold-time analysis unit | `backend/modules/exercise.py` (Squat, Push-up, Bicep Curl, bilateral Lunge, time-based Plank) |
| **109** | Optional calibrated stereo reconstruction unit *(dashed)* | `backend/modules/stereo.py` (NumPy Brown-Conrady undistort + DLT SVD triangulation + 2D fallback) |
| **110** | Combined result and report display unit | `backend/app.py` (`/api/report/combined`) & `frontend/js/report.js` |

## Local Development

```powershell
.\.venv\Scripts\python.exe run.py
```

Open **http://127.0.0.1:8000** in your browser.

## Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
