# FitForm: Integrated Dual-View Anthropometry & Fitness Assessment System

FitForm combines **dual-view elliptical body measurement**, **Atanassov Intuitionistic Fuzzy Logic (IFIS) uncertainty assessment**, **live multi-exercise pose monitoring (Squat, Push-up, Bicep Curl, Lunge, and time-based Plank hold)**, and **optional calibrated stereo 3D landmark reconstruction** in a single unified Python + Web platform.

## Figure 1 System Architecture Mapping (Blocks 100–110)

| Numeral | Component | Implementation |
|---:|---|---|
| **100** | Front-view image or front camera input | `frontend/index.html`, `frontend/js/anthropometry.js`, `frontend/js/exercise.js` |
| **101** | Side-view image or side camera input | `frontend/index.html`, `frontend/js/anthropometry.js`, `frontend/js/exercise.js` |
| **102** | Web interface for image capture and user data | `frontend/` (`index.html`, `css/styles.css`, `js/*.js`) |
| **103** | Python backend and image-processing unit | `backend/app.py` (FastAPI + WebSocket server) |
| **104** | Pose-landmark detection and body-segmentation unit | `backend/modules/vision.py` (MediaPipe Pose Landmarker + Segmentation) |
| **105** | Dual-view anthropometry measurement unit | `backend/modules/anthropometry.py` ($\alpha_F, \alpha_S$, arm-isolated scanlines, Ramanujan ellipse) |
| **106** | BMI and body-ratio calculation unit | `backend/modules/indices.py` (BMI, WHR, WHtR, ABSI, V-Taper) |
| **107** | Intuitionistic fuzzy assessment unit | `backend/modules/ifis.py` (Atanassov $\mu, \nu, \pi = 1 - \mu - \nu$) |
| **108** | Exercise angle, repetition and hold-time analysis unit | `backend/modules/exercise.py` (Squat, Push-up, Bicep Curl, bilateral Lunge, time-based Plank) |
| **109** | Optional calibrated stereo reconstruction unit *(dashed)* | `backend/modules/stereo.py` (OpenCV undistort + DLT triangulation + 2D fallback) |
| **110** | Combined result and report display unit | `backend/app.py` (`/api/report/combined`) & `frontend/js/app.js` |

## Quick Start

```powershell
# Activate virtual environment (already created)
.\.venv\Scripts\python.exe run.py
```

Then open **http://127.0.0.1:8000** in your browser.

## Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

> **Note:** Computer-vision anthropometric measurements and fuzzy assessments are estimates for fitness support and research demonstration; they are not intended to diagnose any medical condition or replace advice from a qualified health professional.
