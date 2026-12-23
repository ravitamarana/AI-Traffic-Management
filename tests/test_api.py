"""Automated FastAPI endpoint verification suite."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from api.app import app

client = TestClient(app)


def run_all() -> None:
    r = client.get("/")
    assert r.status_code == 200 and "endpoints" in r.json()

    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

    r = client.get("/api/status")
    assert r.status_code == 200 and r.json()["model_exists"] is True

    r = client.get("/api/analytics")
    assert r.status_code == 200 and r.json()["totals"]["total"] >= 0

    r = client.get("/api/density")
    assert r.status_code == 200 and len(r.json()["cameras"]) == 4

    r = client.get("/api/csv/final_traffic_summary.csv")
    assert r.status_code == 200 and "Camera," in r.text

    r = client.get("/api/csv/not_allowed.csv")
    assert r.status_code == 404

    r = client.get("/api/graphs")
    assert r.status_code == 200 and len(r.json()["graphs"]) == 4

    r = client.get("/api/graphs/vehicle_count.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"

    r = client.post(
        "/api/signals/calculate",
        json={"counts": {"North": 15, "East": 5, "South": 2, "West": 8}},
    )
    assert r.status_code == 200
    assert r.json()["priority_approach"] == "North"

    r = client.post(
        "/api/signals/calculate",
        json={"counts": {"North": 5}, "min_green": 45, "max_green": 20},
    )
    assert r.status_code == 400

    r = client.get("/api/simulation/scenarios")
    assert r.status_code == 200 and len(r.json()["scenarios"]) == 4

    r = client.post(
        "/api/simulation/run",
        json={
            "scenario": "Scenario D: Ambulance During Heavy Traffic",
            "duration_s": 60,
            "seed": 101,
            "include_history": False,
        },
    )
    assert r.status_code == 200
    assert r.json()["adaptive"]["safety_violations"] == 0

    r = client.get("/api/pipeline/status")
    assert r.status_code == 200

    # Real frame upload YOLO detection test
    cap = cv2.VideoCapture(str(BASE_DIR / "videos" / "cam1.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 15)
    ret, frame = cap.read()
    cap.release()
    assert ret
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    r = client.post(
        "/api/detect/frame?weather_mode=AUTO&conf=0.25",
        files={"file": ("cam1_f15.jpg", buf.tobytes(), "image/jpeg")},
    )
    assert r.status_code == 200 and r.json()["total_vehicles"] >= 0

    r = client.post(
        "/api/detect/frame",
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
    )
    assert r.status_code == 400

    print("ALL FASTAPI API TESTS PASSED!")


if __name__ == "__main__":
    run_all()
