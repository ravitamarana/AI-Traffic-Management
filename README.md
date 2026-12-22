# AI-Powered Intelligent Traffic Management System

A modular, hackathon-ready smart-city traffic management platform built by upgrading the existing **Intelligent Four-Camera Traffic System** (`YOLOv8n` + `OpenCV` + `ByteTrack` + `Streamlit`).

## Problem & Solution
Traditional fixed-timer traffic signals waste green time on empty roads, struggle under low-light/fog/rain visibility, lose track of vehicles occluded behind buses or trucks, and delay emergency ambulances. This system combines:

1. **Adverse Weather & Night Detection (`modules/weather_enhancement.py`)** — analyzes luminance, contrast, saturation, sharpness, and dark-channel haze per frame to classify `DAYLIGHT`, `NIGHT`, `FOG`, or `RAIN_LOW_CONTRAST` and apply targeted adaptive enhancement (gamma boost, LAB CLAHE, percentile contrast stretch, unsharp mask, light denoise) before YOLO detection. Includes a synthetic weather stress-tester for evaluation.
2. **Occlusion-Resilient Vehicle Tracking (`modules/vehicle_tracker.py` + `configs/bytetrack_traffic.yaml`)** — dedicated per-camera `YOLOv8n` + ByteTrack trackers with an extended `track_buffer: 60`, sliding time-window counting, majority-vote class stabilization per track ID, and partial-occlusion flagging (`[OCC]`) when smaller vehicles overlap buses/trucks or larger vehicles. Reuses the existing `vehicle_counter.py`.
3. **Ambulance Priority System (`modules/ambulance_detector.py` + `modules/signal_controller.py`)** — supports custom ambulance YOLO weights at `models/ambulance_best.pt` or a conservative multi-cue CV classifier (white body ratio, red emergency markings, roof red/blue strobe ratio + temporal flicker) with multi-frame confirmation. Preempts signals safely through `GREEN → YELLOW (3s) → ALL_RED (2s) → PRIORITY GREEN`, holds green until cleared, logs exact activation latency, and blocks re-triggering for the same vehicle ID.
4. **Paired Microscopic 4-Way Simulation (`modules/simulation_engine.py`)** — because SUMO is not installed in this environment, a real physics-based simulation runs moving vehicles (car-following headway, stop-line compliance, acceleration/deceleration, yellow/all-red clearance, ambulance spawning/crossing) across **Scenarios A–D** side-by-side (**Fixed-Timer vs AI Adaptive**) on the exact same seeded arrival schedule. Includes starter SUMO XML export (`sumo_optional/`).
5. **Smart-City Dark Control-Room Dashboard (`four_camera.py`)** — 5-tab Streamlit web app displaying clearly labeled **measured real-video output** vs **simulated physics results**, interactive controls, signal timing calculator, and full-video pipeline analytics.

## Project Architecture

```text
traffic_pro_fixed/
├── modules/
│   ├── weather_enhancement.py    # Feature 1: Auto weather/night detection & enhancement
│   ├── vehicle_tracker.py        # Feature 2: Per-camera ByteTrack + occlusion + window counting
│   ├── ambulance_detector.py     # Feature 3: Custom YOLO hook + multi-cue strobe/body tracker
│   ├── signal_controller.py      # Features 3 & 6: Safe 4-way state machine & anti-starvation
│   └── simulation_engine.py      # Feature 4: Physics 4-way simulator + SUMO XML exporter
├── configs/
│   └── bytetrack_traffic.yaml    # Tuned ByteTrack config (track_buffer=60)
├── tests/
│   └── test_system.py            # Automated end-to-end verification tests
├── sumo_optional/
│   └── README_SUMO.md            # Optional SUMO/TraCI integration guide
├── four_camera.py                # Smart-city Streamlit control-room dashboard
├── dashboard.py                  # Upgraded live 2x2 OpenCV desktop dashboard
├── main.py                       # Full-video batch pipeline (CSV + graphs)
├── vehicle_count.py              # Full-video ByteTrack unique vehicle counter
├── vehicle_counter.py            # Existing unique-ID tracker helper
├── traffic_density.py            # Traffic density classification step
├── traffic_visualization.py      # Matplotlib report graph generator
├── traffic_summary.py            # Final CSV summary generator
├── camera_test.py                # 4-window OpenCV detection test
├── adaptive_signal.py            # Standalone adaptive signal demo
├── traffic_controller.py         # Standalone ID deduplication demo
├── requirements.txt              # Python dependencies
└── videos/cam1.mp4 .. cam4.mp4   # Recorded sample traffic videos
```

## Adaptive Signal Timing Algorithm

For each approach $r \in \{\text{North, East, South, West}\}$ with detected count $n_r$:

$$G_r = \text{clip}\!\left(G_{\text{base}} + k \cdot n_r,\; G_{\min},\; G_{\max}\right)$$

- Default parameters: $G_{\text{base}} = 8\text{s}$, $k = 2.4\text{s/veh}$, $G_{\min} = 10\text{s}$, $G_{\max} = 55\text{s}$, Yellow $= 3\text{s}$, All-Red $= 2\text{s}$.
- Next phase maximizes $n_r + w \cdot \frac{\text{wait\_age}_r}{10}$, with guaranteed anti-starvation service once `wait_age >= 90s`.
- Strict safety invariant checked every tick: **at most one approach may be GREEN or YELLOW simultaneously**.

## Honest Engineering Limitations
- **Ambulance model:** standard COCO `yolov8n.pt` does not contain an `ambulance` class. Real-video ambulance detection uses a multi-cue CV + flicker classifier unless custom weights are placed at `models/ambulance_best.pt`. Audio siren input is not bundled.
- **Sample videos:** `cam1.mp4`–`cam4.mp4` do not contain an ambulance; use **Trigger Test Ambulance** inside the simulation tab to demonstrate live preemption and response timing.
- **SUMO:** `sumo`/`traci`/`sumolib` are not installed on this machine. The physics-based Python simulation serves as the live simulation engine, and `sumo_optional/` + `export_sumo_files()` provide starter XML files if SUMO is installed later.

## How to Run

Using the existing virtual environment:

```powershell
# 1. Launch Smart-City Web Dashboard (http://localhost:8501)
& "C:\Users\RAVI\OneDrive\Desktop\traffic_pro\venv\Scripts\python.exe" -m streamlit run "C:\Users\RAVI\OneDrive\Desktop\traffic_pro_fixed\four_camera.py"

# 2. Run Automated Test Suite (Features 1–4 & safety invariants)
& "C:\Users\RAVI\OneDrive\Desktop\traffic_pro\venv\Scripts\python.exe" "C:\Users\RAVI\OneDrive\Desktop\traffic_pro_fixed\tests\test_system.py"

# 3. Run Live 2x2 OpenCV Desktop Dashboard (press Q to exit)
& "C:\Users\RAVI\OneDrive\Desktop\traffic_pro\venv\Scripts\python.exe" "C:\Users\RAVI\OneDrive\Desktop\traffic_pro_fixed\dashboard.py"

# 4. Run Full-Video Batch Pipeline (regenerates CSVs & PNG graphs)
& "C:\Users\RAVI\OneDrive\Desktop\traffic_pro\venv\Scripts\python.exe" "C:\Users\RAVI\OneDrive\Desktop\traffic_pro_fixed\main.py"
```

## Live Hackathon Demo Workflow
1. Open the dashboard at `http://localhost:8501`.
2. In **Live Traffic & Weather CV**, show real recordings (`cam1` daylight, `cam2` night grayscale, `cam3` dim/heavy, `cam4` foggy low-contrast). Toggle **Raw vs Enhanced** and **Synthetic Weather Stress Test**.
3. Point out ByteTrack IDs, sliding-window counts, and `[OCC]` occlusion flags.
4. Move to **4-Way Simulation & Emergency**, select **Scenario D**, click **Start**, and watch safe clearance and emergency preemption for the ambulance.
5. Open **Fixed vs AI Comparison** and click **Run Full 180s Paired Benchmark** to display reproducible metrics.
6. Show **Pipeline Analytics** for full-video detection totals generated by `main.py`.
