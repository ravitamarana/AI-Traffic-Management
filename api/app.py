"""Production FastAPI backend for the AI-Powered Intelligent Traffic Management System.

Exposes real detection, analytics, adaptive signal timing, paired simulation,
artifact serving, and background 4-camera video pipeline endpoints.
YOLO weights are lazy-loaded only when `/api/detect/frame` is called to keep
cloud startup fast and memory usage low on free-tier containers.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from modules.signal_controller import (
    DIRECTIONS,
    SignalConfig,
    calculate_all_allocations,
)
from modules.simulation_engine import SCENARIOS, DualTrafficSimulator
from modules.vehicle_tracker import VEHICLE_CLASSES, get_density_label
from modules.weather_enhancement import enhance_frame

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "yolov8n.pt")))
VIDEOS_DIR = Path(os.getenv("VIDEOS_DIR", str(BASE_DIR / "videos")))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", str(BASE_DIR / "results")))
GRAPHS_DIR = RESULTS_DIR / "graphs"

ALLOWED_CSV_FILES = {
    "vehicle_counts.csv",
    "traffic_density.csv",
    "final_traffic_summary.csv",
}
ALLOWED_GRAPH_FILES = {
    "vehicle_count.png",
    "vehicle_types.png",
    "traffic_density.png",
    "vehicle_type_totals.png",
}

EXPECTED_VIDEOS = ["cam1.mp4", "cam2.mp4", "cam3.mp4", "cam4.mp4"]

# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI-Powered Intelligent Traffic Management API",
    description=(
        "REST API for four-camera YOLOv8n vehicle counting, weather/night enhancement, "
        "adaptive signal timing, ambulance priority simulation, and traffic analytics."
    ),
    version="2.0.0",
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
allowed_origins = ["*"] if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy YOLO loader & Background Pipeline Job State
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()
_yolo_model = None

_job_lock = threading.Lock()
_pipeline_job: Dict = {
    "status": "idle",  # idle | running | completed | failed
    "started_at": None,
    "finished_at": None,
    "duration_s": None,
    "exit_code": None,
    "log_tail": [],
}


def _get_yolo_model():
    global _yolo_model
    if _yolo_model is None:
        with _model_lock:
            if _yolo_model is None:
                if not MODEL_PATH.is_file():
                    raise FileNotFoundError(f"YOLO model not found at {MODEL_PATH}")
                from ultralytics import YOLO
                _yolo_model = YOLO(str(MODEL_PATH))
    return _yolo_model


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"{path.name} not found. Run POST /api/pipeline/run first.",
        )
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _run_pipeline_worker() -> None:
    started = time.time()
    started_iso = datetime.now(timezone.utc).isoformat()
    with _job_lock:
        _pipeline_job.update({
            "status": "running",
            "started_at": started_iso,
            "finished_at": None,
            "duration_s": None,
            "exit_code": None,
            "log_tail": ["Pipeline started: main.py"],
        })

    try:
        proc = subprocess.run(
            [sys.executable, str(BASE_DIR / "main.py")],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=900,
        )
        combined = (proc.stdout or "").splitlines() + (proc.stderr or "").splitlines()
        with _job_lock:
            _pipeline_job.update({
                "status": "completed" if proc.returncode == 0 else "failed",
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "duration_s": round(time.time() - started, 2),
                "exit_code": proc.returncode,
                "log_tail": combined[-40:],
            })
    except Exception as exc:
        with _job_lock:
            _pipeline_job.update({
                "status": "failed",
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "duration_s": round(time.time() - started, 2),
                "exit_code": -1,
                "log_tail": [f"Exception: {exc}"],
            })


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class SignalRequest(BaseModel):
    counts: Dict[str, int] = Field(
        default_factory=lambda: {"North": 15, "East": 5, "South": 2, "West": 8},
        description="Vehicle counts per direction (North, East, South, West).",
    )
    min_green: float = Field(10.0, ge=5.0, le=60.0)
    max_green: float = Field(55.0, ge=15.0, le=120.0)
    base_green: float = Field(8.0, ge=0.0, le=30.0)
    seconds_per_vehicle: float = Field(2.4, ge=0.5, le=10.0)


class SimulationRequest(BaseModel):
    scenario: str = Field(
        default="Scenario D: Ambulance During Heavy Traffic",
        description="Scenario name from GET /api/simulation/scenarios.",
    )
    duration_s: float = Field(120.0, ge=20.0, le=300.0)
    seed: int = Field(101, ge=1, le=99999)
    rates_vpm: Optional[Dict[str, float]] = None
    include_history: bool = True


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "AI-Powered Intelligent Traffic Management API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": [
            "GET /health",
            "GET /api/status",
            "GET /api/analytics",
            "GET /api/density",
            "GET /api/csv/{filename}",
            "GET /api/graphs",
            "GET /api/graphs/{filename}",
            "POST /api/signals/calculate",
            "GET /api/simulation/scenarios",
            "POST /api/simulation/run",
            "POST /api/pipeline/run",
            "GET /api/pipeline/status",
            "POST /api/detect/frame",
        ],
    }


@app.get("/health")
def health():
    videos_present = {v: (VIDEOS_DIR / v).is_file() for v in EXPECTED_VIDEOS}
    return {
        "status": "ok",
        "model_present": MODEL_PATH.is_file(),
        "videos_ready": all(videos_present.values()),
        "results_ready": (RESULTS_DIR / "final_traffic_summary.csv").is_file(),
    }


@app.get("/api/status")
def system_status():
    videos = {v: (VIDEOS_DIR / v).is_file() for v in EXPECTED_VIDEOS}
    csvs = {f: (RESULTS_DIR / f).is_file() for f in sorted(ALLOWED_CSV_FILES)}
    graphs = {g: (GRAPHS_DIR / g).is_file() for g in sorted(ALLOWED_GRAPH_FILES)}
    with _job_lock:
        job_copy = dict(_pipeline_job)
    return {
        "python_version": sys.version.split()[0],
        "model_path": str(MODEL_PATH.name),
        "model_exists": MODEL_PATH.is_file(),
        "model_loaded": _yolo_model is not None,
        "videos": videos,
        "csv_artifacts": csvs,
        "graph_artifacts": graphs,
        "pipeline_job": job_copy,
    }


@app.get("/api/analytics")
def get_analytics():
    counts_rows = _read_csv_rows(RESULTS_DIR / "vehicle_counts.csv")
    summary_rows = _read_csv_rows(RESULTS_DIR / "final_traffic_summary.csv")

    parsed_cameras = []
    grand_total = None
    for row in summary_rows:
        entry = {
            "camera": row["Camera"],
            "cars": int(row["Cars"]),
            "motorcycles": int(row["Motorcycles"]),
            "buses": int(row["Buses"]),
            "trucks": int(row["Trucks"]),
            "total": int(row["Total"]),
            "density": row["Density"],
        }
        if row["Camera"] == "ALL CAMERAS":
            grand_total = entry
        else:
            parsed_cameras.append(entry)

    return {
        "source": "measured_full_video_csv",
        "cameras": parsed_cameras,
        "totals": grand_total,
        "raw_vehicle_counts_rows": len(counts_rows),
    }


@app.get("/api/density")
def get_density():
    rows = _read_csv_rows(RESULTS_DIR / "traffic_density.csv")
    return {
        "source": "measured_full_video_csv",
        "cameras": [
            {
                "camera": r["Camera"],
                "cars": int(r["Cars"]),
                "motorcycles": int(r["Motorcycles"]),
                "buses": int(r["Buses"]),
                "trucks": int(r["Trucks"]),
                "total": int(r["Total"]),
                "density": r["Density"],
            }
            for r in rows
        ],
    }


@app.get("/api/csv/{filename}")
def download_csv(filename: str):
    if filename not in ALLOWED_CSV_FILES:
        raise HTTPException(status_code=404, detail=f"Unknown CSV artifact: {filename}")
    target = RESULTS_DIR / filename
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"{filename} has not been generated yet.")
    return FileResponse(target, media_type="text/csv", filename=filename)


@app.get("/api/graphs")
def list_graphs():
    available = [
        {"name": g, "url": f"/api/graphs/{g}", "size_bytes": (GRAPHS_DIR / g).stat().st_size}
        for g in sorted(ALLOWED_GRAPH_FILES)
        if (GRAPHS_DIR / g).is_file()
    ]
    return {"graphs": available}


@app.get("/api/graphs/{filename}")
def get_graph(filename: str):
    if filename not in ALLOWED_GRAPH_FILES:
        raise HTTPException(status_code=404, detail=f"Unknown graph artifact: {filename}")
    target = GRAPHS_DIR / filename
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"{filename} has not been generated yet.")
    return FileResponse(target, media_type="image/png", filename=filename)


@app.post("/api/signals/calculate")
def calculate_signals(req: SignalRequest):
    if req.min_green > req.max_green:
        raise HTTPException(status_code=400, detail="min_green must be <= max_green.")
    cfg = SignalConfig(
        min_green=req.min_green,
        max_green=req.max_green,
        base_green=req.base_green,
        seconds_per_vehicle=req.seconds_per_vehicle,
    )
    sanitized = {d: max(0, int(req.counts.get(d, 0))) for d in DIRECTIONS}
    allocations = calculate_all_allocations(sanitized, cfg)
    priority_road = max(sanitized, key=lambda d: sanitized[d])
    return {
        "counts": sanitized,
        "densities": {d: get_density_label(sanitized[d]) for d in DIRECTIONS},
        "adaptive_green_seconds": allocations,
        "fixed_green_seconds": cfg.fixed_green_time,
        "priority_approach": priority_road,
    }


@app.get("/api/simulation/scenarios")
def list_scenarios():
    return {"scenarios": SCENARIOS}


@app.post("/api/simulation/run")
def run_simulation(req: SimulationRequest):
    if req.scenario not in SCENARIOS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown scenario '{req.scenario}'. Valid options: {list(SCENARIOS.keys())}",
        )
    sim = DualTrafficSimulator(
        scenario_name=req.scenario,
        rates_vpm=req.rates_vpm,
        seed=req.seed,
        duration_s=req.duration_s,
    )
    steps = int(req.duration_s / 0.2)
    sim.step(dt=0.2, steps=steps)
    comp = sim.get_comparison()
    response = {
        "source": "simulated_physics_paired_benchmark",
        "scenario": req.scenario,
        "seed": req.seed,
        "duration_s": req.duration_s,
        "adaptive": comp["adaptive"].__dict__,
        "fixed": comp["fixed"].__dict__,
    }
    if req.include_history:
        response["history"] = sim.history
    return response


@app.post("/api/pipeline/run", status_code=202)
def trigger_pipeline():
    with _job_lock:
        if _pipeline_job["status"] == "running":
            return {"message": "Pipeline is already running.", "job": dict(_pipeline_job)}

    t = threading.Thread(target=_run_pipeline_worker, daemon=True)
    t.start()
    return {"message": "Four-camera video pipeline started in background.", "status_url": "/api/pipeline/status"}


@app.get("/api/pipeline/status")
def pipeline_status():
    with _job_lock:
        return dict(_pipeline_job)


@app.post("/api/detect/frame")
async def detect_frame(
    file: UploadFile = File(...),
    weather_mode: str = Query("AUTO", description="AUTO, NIGHT, FOG, RAIN_LOW_CONTRAST, DAYLIGHT, or NONE"),
    conf: float = Query(0.25, ge=0.1, le=0.9),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image. Upload a valid PNG/JPG.")

    enhanced, cond = enhance_frame(frame, mode=weather_mode)
    model = _get_yolo_model()
    results = model.predict(
        enhanced,
        classes=list(VEHICLE_CLASSES.keys()),
        conf=conf,
        verbose=False,
    )

    counts = {name: 0 for name in VEHICLE_CLASSES.values()}
    detections = []
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        for xyxy, cls_id, score in zip(
            boxes.xyxy.int().cpu().tolist(),
            boxes.cls.int().cpu().tolist(),
            boxes.conf.cpu().tolist(),
        ):
            v_name = VEHICLE_CLASSES.get(cls_id)
            if v_name:
                counts[v_name] += 1
                detections.append({
                    "class": v_name,
                    "confidence": round(float(score), 3),
                    "bbox": xyxy,
                })

    total = sum(counts.values())
    return {
        "source": "live_uploaded_frame_yolo",
        "filename": file.filename,
        "weather_condition": cond.condition,
        "enhancement_applied": cond.enhancement_applied,
        "metrics": {
            "brightness": round(cond.brightness, 1),
            "contrast": round(cond.contrast, 1),
            "sharpness": round(cond.sharpness, 1),
        },
        "counts": counts,
        "total_vehicles": total,
        "density": get_density_label(total),
        "recommended_green_seconds": calculate_all_allocations({"North": total})["North"],
        "detections": detections,
    }
