"""Automated verification suite for AI-Powered Intelligent Traffic Management System.

Tests Features 1–4, adaptive signal safety invariants, anti-starvation,
emergency preemption, paired simulation, and optional SUMO export.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from modules.ambulance_detector import AmbulanceDetector
from modules.signal_controller import (
    DIRECTIONS,
    SignalConfig,
    TrafficSignalController,
    calculate_adaptive_green,
    calculate_all_allocations,
    check_signal_safety,
)
from modules.simulation_engine import (
    SCENARIOS,
    DualTrafficSimulator,
    export_sumo_files,
    render_intersection_canvas,
)
from modules.vehicle_tracker import RoadVehicleTracker, TrackedVehicle
from modules.weather_enhancement import (
    analyze_frame_condition,
    enhance_frame,
    simulate_weather_condition,
)


def read_frame(cam_name: str, idx: int = 10) -> np.ndarray:
    cap = cv2.VideoCapture(str(BASE_DIR / "videos" / cam_name))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    cap.release()
    assert ret, f"Could not read frame {idx} from {cam_name}"
    return frame


def test_feature1_weather_enhancement():
    print("[TEST] Feature 1: Weather & Night Enhancement")
    for cam, expected_dark_or_fog in [("cam1.mp4", False), ("cam2.mp4", True), ("cam3.mp4", False), ("cam4.mp4", True)]:
        raw = read_frame(cam, 15)
        enh, cond = enhance_frame(raw, mode="AUTO")
        assert enh.shape == raw.shape
        raw_g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        enh_g = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)
        print(f"  {cam}: condition={cond.condition} | bright {raw_g.mean():.1f}->{enh_g.mean():.1f} | std {raw_g.std():.1f}->{enh_g.std():.1f}")
        if cam == "cam2.mp4":
            assert cond.condition == "NIGHT"
            assert enh_g.mean() > raw_g.mean() + 30.0
        if cam == "cam4.mp4":
            assert cond.condition == "FOG"
            assert enh_g.std() > raw_g.std() + 10.0

    # Synthetic stress test on daylight frame
    day = read_frame("cam1.mp4", 15)
    for w in ("NIGHT", "FOG", "RAIN"):
        deg = simulate_weather_condition(day, w)
        enh, cond = enhance_frame(deg, mode="AUTO")
        assert enh.shape == day.shape
        print(f"  Synthetic {w}: detected={cond.condition} | applied={cond.enhancement_applied}")


def test_feature2_occlusion_tracking():
    print("[TEST] Feature 2: Occlusion-Resilient Multi-Frame Tracking")
    for i, cam in enumerate(("cam1.mp4", "cam2.mp4", "cam3.mp4", "cam4.mp4"), start=1):
        tracker = RoadVehicleTracker(camera_id=i, window_size=10)
        snaps = []
        for f_idx in range(15, 22):
            frame = read_frame(cam, f_idx)
            enh, _ = enhance_frame(frame, mode="AUTO")
            snaps.append(tracker.process_frame(enh, draw=True))
        last = snaps[-1]
        assert last.cumulative_unique >= 0
        assert last.annotated_frame.shape[2] == 3
        print(
            f"  {cam}: 7 frames tracked | window_total={last.window_total} | "
            f"unique={last.cumulative_unique} | occluded={last.occluded_count}"
        )


def test_feature3_ambulance_and_safety():
    print("[TEST] Feature 3: Ambulance Detector & Safe Priority State Machine")
    # 1. Verify no false confirmation on normal daylight frame
    day = read_frame("cam1.mp4", 15)
    tracker = RoadVehicleTracker(camera_id=1)
    det = AmbulanceDetector(direction="North")
    snap = tracker.process_frame(day, draw=False)
    res_normal = det.analyze_frame(day, snap.active_vehicles)
    assert not res_normal.confirmed, f"False positive ambulance on normal cam1 frame: {res_normal}"

    # 2. Verify temporal confirmation on synthetic white/red/blue-strobe ambulance ROI
    det_syn = AmbulanceDetector(direction="South", min_confirm_frames=3)
    for k in range(4):
        canvas = np.zeros((240, 320, 3), dtype=np.uint8)
        # White ambulance body
        cv2.rectangle(canvas, (80, 60), (240, 190), (240, 240, 240), -1)
        # Red emergency cross & stripe
        cv2.rectangle(canvas, (80, 140), (240, 162), (20, 20, 235), -1)
        cv2.rectangle(canvas, (150, 92), (170, 134), (20, 20, 235), -1)
        cv2.rectangle(canvas, (135, 106), (185, 120), (20, 20, 235), -1)
        # Flashing roof strobe (alternating bright red/blue)
        col = (20, 20, 255) if k % 2 == 0 else (255, 60, 20)
        cv2.rectangle(canvas, (115, 62), (205, 84), col, -1)
        v = TrackedVehicle(track_id=99, class_id=7, class_name="Trucks", confidence=0.92, bbox=(80, 60, 240, 190))
        amb_res = det_syn.analyze_frame(canvas, [v])
    assert amb_res.confirmed and amb_res.score >= 0.62, f"Expected confirmed ambulance, got {amb_res}"
    print(f"  Synthetic strobe ambulance confirmed: score={amb_res.score:.3f}, cues={amb_res.cues}")

    # 3. Verify safe transition (GREEN -> YELLOW -> ALL_RED -> PRIORITY GREEN -> CLEARED)
    cfg = SignalConfig(yellow_time=3.0, all_red_time=2.0, min_green=10.0, max_green=50.0)
    ctrl = TrafficSignalController(mode="ADAPTIVE", config=cfg)
    ctrl.step(1.0, {"North": 10, "East": 5, "South": 8, "West": 4})
    assert ctrl.current_direction == "North" and ctrl.phase_state == "GREEN"
    ctrl.report_ambulance("South", "AMB-1")
    states_seen = []
    for _ in range(40):
        s = ctrl.step(0.2, {"North": 10, "East": 5, "South": 8, "West": 4})
        assert check_signal_safety(s.lights), f"Safety violation: {s.lights}"
        states_seen.append((s.phase_direction, s.phase_state))
        if s.phase_direction == "South" and s.phase_state == "GREEN":
            break
    assert ("North", "YELLOW") in states_seen
    assert any(st == "ALL_RED" for _, st in states_seen)
    assert ctrl.emergency.status == "PRIORITY_GREEN"
    assert ctrl.emergency.activation_latency_s == 5.0, f"Unexpected latency: {ctrl.emergency.activation_latency_s}"
    ctrl.clear_ambulance("AMB-1")
    assert not ctrl.emergency.active and len(ctrl.completed_emergencies) == 1
    # Ensure duplicate ID cannot re-trigger
    ctrl.report_ambulance("South", "AMB-1")
    assert not ctrl.emergency.active
    print("  Safe preemption verified: YELLOW(3s) -> ALL_RED(2s) -> PRIORITY_GREEN (latency=5.0s), no re-trigger!")


def test_feature4_simulation_scenarios():
    print("[TEST] Feature 4: Paired Simulation Scenarios A–D")
    for name in SCENARIOS:
        sim = DualTrafficSimulator(scenario_name=name, seed=101, duration_s=180.0)
        sim.step(dt=0.2, steps=900)  # full 180 seconds
        comp = sim.get_comparison()
        a, f = comp["adaptive"], comp["fixed"]
        assert a.safety_violations == 0 and f.safety_violations == 0
        assert a.vehicles_cleared > 0 and f.vehicles_cleared > 0
        img = render_intersection_canvas(sim.adaptive, sim.last_adaptive_snap, size=560)
        assert img.shape == (560, 560, 3)
        print(
            f"  {name}\n"
            f"    Fixed   : wait={f.avg_wait_time_s:.2f}s | delay={f.avg_delay_s:.2f}s | q={f.avg_queue_length:.2f} | cleared={f.vehicles_cleared} | amb_wait={f.emergency_response_time_s}\n"
            f"    Adaptive: wait={a.avg_wait_time_s:.2f}s | delay={a.avg_delay_s:.2f}s | q={a.avg_queue_length:.2f} | cleared={a.vehicles_cleared} | amb_wait={a.emergency_response_time_s}"
        )


def test_feature6_adaptive_and_starvation():
    print("[TEST] Feature 6: Adaptive Timing & Anti-Starvation")
    cfg = SignalConfig(min_green=10.0, max_green=55.0, base_green=8.0, seconds_per_vehicle=2.4)
    alloc = calculate_all_allocations({"North": 15, "East": 5, "South": 2, "West": 8}, cfg)
    assert alloc["North"] > alloc["West"] > alloc["East"] > alloc["South"]
    assert all(cfg.min_green <= v <= cfg.max_green for v in alloc.values())
    assert calculate_adaptive_green(100, cfg) == cfg.max_green
    assert calculate_adaptive_green(0, cfg) == cfg.min_green

    # Anti-starvation: keep East very busy while West sits at 0 waiting > 90s
    ctrl = TrafficSignalController(mode="ADAPTIVE", config=cfg)
    served = set()
    for _ in range(900):  # 180s
        s = ctrl.step(0.2, {"North": 25, "East": 25, "South": 25, "West": 0})
        assert check_signal_safety(s.lights)
        if s.phase_state == "GREEN":
            served.add(s.phase_direction)
    assert "West" in served, f"Starvation detected! Served={served}"
    print(f"  Allocations for 15/5/2/8: {alloc} | Anti-starvation served: {sorted(served)}")


def test_sumo_export():
    print("[TEST] Optional SUMO Export")
    with tempfile.TemporaryDirectory() as td:
        out = export_sumo_files(Path(td), {"North": 12, "East": 6, "South": 8, "West": 10})
        for fname in ("intersection.nod.xml", "intersection.edg.xml", "intersection.rou.xml"):
            assert (out / fname).exists() and (out / fname).stat().st_size > 50
    print("  SUMO starter XML files generated cleanly.")


if __name__ == "__main__":
    test_feature1_weather_enhancement()
    test_feature2_occlusion_tracking()
    test_feature3_ambulance_and_safety()
    test_feature4_simulation_scenarios()
    test_feature6_adaptive_and_starvation()
    test_sumo_export()
    print("\nALL SYSTEM VERIFICATION TESTS PASSED!")
