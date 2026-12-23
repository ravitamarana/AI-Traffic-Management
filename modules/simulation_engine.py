"""Feature 4: Microscopic 4-way intersection traffic simulation engine.

Since SUMO (`sumo`, `traci`, `sumolib`) is not installed in this environment,
this module implements a genuine physics-based microscopic simulation using
NumPy + OpenCV with:
  - Individual moving vehicles with position, speed, length, acceleration,
    deceleration, car-following headway, and stop-line compliance
  - Yellow & all-red clearance intervals via `TrafficSignalController`
  - Ambulance spawning, approach detection, safe preemption, crossing, and clearance
  - Paired Fixed-Timer vs Adaptive AI worlds fed by the EXACT SAME seeded
    arrival schedule for an honest, reproducible comparison
  - Real-time canvas rendering (top-down smart-city 4-way intersection)
  - Optional SUMO network/route generator hook (`export_sumo_files`) for users
    who later install SUMO on their machine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from modules.signal_controller import (
    DIRECTIONS,
    SignalConfig,
    SignalSnapshot,
    TrafficSignalController,
)

# Geometry along each approach axis (meters relative to intersection center)
SPAWN_POS = -135.0
STOP_LINE_POS = -13.0
BOX_EXIT_POS = 13.0
DESPAWN_POS = 68.0
DETECTION_RANGE_POS = -110.0  # Approach sensor / camera zone

VEHICLE_SPECS = {
    "Car":        {"length": 4.4, "width": 2.0, "max_speed": 11.5, "accel": 2.8, "decel": 4.5, "color": (210, 175, 75)},
    "Motorcycle": {"length": 2.3, "width": 1.1, "max_speed": 12.5, "accel": 3.4, "decel": 5.0, "color": (120, 220, 150)},
    "Bus":        {"length": 9.8, "width": 2.5, "max_speed": 8.6,  "accel": 1.6, "decel": 3.4, "color": (70, 185, 245)},
    "Truck":      {"length": 8.4, "width": 2.4, "max_speed": 8.8,  "accel": 1.8, "decel": 3.6, "color": (165, 130, 235)},
    "Ambulance":  {"length": 5.6, "width": 2.2, "max_speed": 14.5, "accel": 3.6, "decel": 5.2, "color": (245, 245, 245)},
}

# Scenarios A–D (Scenario E is handled via the real video weather stress-tester)
SCENARIOS = {
    "Scenario A: Normal Balanced Traffic": {
        "description": "Moderate, balanced traffic flow across all four approaches.",
        "rates_vpm": {"North": 10.0, "East": 9.0, "South": 10.0, "West": 9.0},
        "ambulance_time": None,
        "ambulance_dir": "North",
    },
    "Scenario B: Heavy Single Road (North)": {
        "description": "Heavy surge on Road A (North) with light traffic on other roads.",
        "rates_vpm": {"North": 26.0, "East": 5.0, "South": 6.0, "West": 4.0},
        "ambulance_time": None,
        "ambulance_dir": "North",
    },
    "Scenario C: Unequal Multi-Road Density": {
        "description": "Distinct demand across all four roads (15/5/2/8 style imbalance).",
        "rates_vpm": {"North": 22.0, "East": 11.0, "South": 4.0, "West": 15.0},
        "ambulance_time": None,
        "ambulance_dir": "East",
    },
    "Scenario D: Ambulance During Heavy Traffic": {
        "description": "Congested intersection with an emergency ambulance arriving on Road C (South).",
        "rates_vpm": {"North": 20.0, "East": 14.0, "South": 22.0, "West": 14.0},
        "ambulance_time": 18.0,
        "ambulance_dir": "South",
    },
}


@dataclass
class SimVehicle:
    veh_id: str
    direction: str
    vehicle_type: str
    position: float
    speed: float
    spawn_time: float
    is_emergency: bool = False
    wait_time: float = 0.0
    cleared_time: Optional[float] = None
    in_intersection: bool = False

    @property
    def spec(self) -> Dict:
        return VEHICLE_SPECS[self.vehicle_type]


@dataclass
class SimMetrics:
    sim_time: float
    vehicles_spawned: int
    vehicles_cleared: int
    active_vehicles: int
    avg_wait_time_s: float
    avg_delay_s: float
    avg_queue_length: float
    throughput_vpm: float
    signal_utilization_pct: float
    emergency_response_time_s: Optional[float]
    emergency_clearance_time_s: Optional[float]
    queue_by_dir: Dict[str, int]
    counts_in_zone: Dict[str, int]
    safety_violations: int


@dataclass
class ScheduledArrival:
    time_s: float
    direction: str
    vehicle_type: str
    veh_id: str
    is_emergency: bool = False


def generate_arrival_schedule(
    rates_vpm: Dict[str, float],
    duration_s: float = 180.0,
    seed: int = 101,
    ambulance_time: Optional[float] = None,
    ambulance_dir: str = "South",
) -> List[ScheduledArrival]:
    """Generate a reproducible arrival stream shared by FIXED and ADAPTIVE runs."""
    rng = np.random.default_rng(seed)
    arrivals: List[ScheduledArrival] = []
    veh_types = ["Car", "Motorcycle", "Bus", "Truck"]
    veh_probs = [0.68, 0.14, 0.08, 0.10]
    counter = 1

    for d in DIRECTIONS:
        rate_per_s = max(0.0, rates_vpm.get(d, 0.0)) / 60.0
        if rate_per_s <= 0:
            continue
        t = float(rng.exponential(1.0 / rate_per_s)) * 0.4
        while t < duration_s:
            vtype = str(rng.choice(veh_types, p=veh_probs))
            arrivals.append(
                ScheduledArrival(
                    time_s=round(t, 2),
                    direction=d,
                    vehicle_type=vtype,
                    veh_id=f"{d[0]}-{counter:04d}",
                    is_emergency=False,
                )
            )
            counter += 1
            t += float(rng.exponential(1.0 / rate_per_s))

    if ambulance_time is not None and ambulance_dir in DIRECTIONS:
        arrivals.append(
            ScheduledArrival(
                time_s=float(ambulance_time),
                direction=ambulance_dir,
                vehicle_type="Ambulance",
                veh_id=f"AMB-{ambulance_dir[0]}-01",
                is_emergency=True,
            )
        )

    arrivals.sort(key=lambda a: a.time_s)
    return arrivals


class IntersectionWorld:
    """One simulated 4-way intersection controlled by a TrafficSignalController."""

    def __init__(
        self,
        mode: str,
        config: Optional[SignalConfig] = None,
    ) -> None:
        self.mode = mode
        self.controller = TrafficSignalController(mode=mode, config=config)
        self.sim_time: float = 0.0
        self.lanes: Dict[str, List[SimVehicle]] = {d: [] for d in DIRECTIONS}
        self.cleared_vehicles: List[SimVehicle] = []
        self.vehicles_spawned: int = 0
        self.safety_violations: int = 0
        self._queue_samples: List[float] = []
        self._green_active_time: float = 0.0
        self._green_busy_time: float = 0.0
        self._ambulance_counter: int = 1
        self._last_snapshot: Optional[SignalSnapshot] = None
        self.emergency_response_times: List[float] = []
        self.emergency_clearance_times: List[float] = []
        self._seen_emergency_ids: set[str] = set()

    def queue_by_direction(self) -> Dict[str, int]:
        return {
            d: sum(
                1 for v in self.lanes[d]
                if v.position <= STOP_LINE_POS and v.speed < 1.5
            )
            for d in DIRECTIONS
        }

    def counts_in_detection_zone(self) -> Dict[str, int]:
        return {
            d: sum(
                1 for v in self.lanes[d]
                if DETECTION_RANGE_POS <= v.position <= STOP_LINE_POS
            )
            for d in DIRECTIONS
        }

    def spawn_vehicle(
        self,
        direction: str,
        vehicle_type: str,
        veh_id: Optional[str] = None,
        is_emergency: bool = False,
    ) -> bool:
        """Spawn vehicle at upstream entry; if entry is crowded, place just behind tail."""
        if direction not in DIRECTIONS:
            return False
        lane = self.lanes[direction]
        pos = SPAWN_POS
        if lane:
            tail = min(lane, key=lambda v: v.position)
            min_gap = tail.spec["length"] + 3.0
            if tail.position - min_gap < pos:
                pos = tail.position - min_gap
        # Prevent unrealistic infinite upstream backlog beyond -240m
        if pos < -240.0 and not is_emergency:
            return False

        if veh_id is None:
            if is_emergency:
                veh_id = f"AMB-TEST-{direction[0]}-{self._ambulance_counter:02d}"
                self._ambulance_counter += 1
            else:
                veh_id = f"{direction[0]}-M-{self.vehicles_spawned + 1:04d}"

        v = SimVehicle(
            veh_id=veh_id,
            direction=direction,
            vehicle_type=vehicle_type,
            position=pos,
            speed=VEHICLE_SPECS[vehicle_type]["max_speed"] * 0.75,
            spawn_time=self.sim_time,
            is_emergency=is_emergency,
        )
        lane.append(v)
        self.vehicles_spawned += 1
        return True

    def step(self, dt: float) -> SignalSnapshot:
        """Advance signal controller and all vehicle physics by `dt` seconds."""
        self.sim_time += dt
        counts = self.counts_in_detection_zone()

        # Report approaching confirmed ambulances in detection zone
        for d in DIRECTIONS:
            for v in self.lanes[d]:
                if v.is_emergency and DETECTION_RANGE_POS <= v.position <= BOX_EXIT_POS:
                    self._seen_emergency_ids.add(v.veh_id)
                    self.controller.report_ambulance(d, v.veh_id)

        snap = self.controller.step(dt, counts)
        self._last_snapshot = snap
        if not snap.safety_ok:
            self.safety_violations += 1

        lights = snap.lights
        if snap.phase_state == "GREEN":
            self._green_active_time += dt
            if any(
                STOP_LINE_POS - 25.0 <= v.position <= BOX_EXIT_POS
                for v in self.lanes[snap.phase_direction]
            ):
                self._green_busy_time += dt

        # Move vehicles in each lane from front-most to back-most
        for d in DIRECTIONS:
            lane = self.lanes[d]
            lane.sort(key=lambda v: v.position, reverse=True)
            light = lights[d]

            for idx, v in enumerate(lane):
                spec = v.spec
                max_v = spec["max_speed"]
                accel = spec["accel"]
                decel = spec["decel"]
                target_speed = max_v

                # 1. Car-following safety headway behind vehicle ahead
                if idx > 0:
                    leader = lane[idx - 1]
                    desired_gap = leader.spec["length"] + 3.2
                    gap = leader.position - v.position
                    if gap < desired_gap:
                        target_speed = 0.0
                    elif gap < desired_gap + 14.0:
                        factor = (gap - desired_gap) / 14.0
                        target_speed = min(target_speed, max(leader.speed, max_v * factor))

                # 2. Stop-line compliance on RED or YELLOW
                dist_to_stop = STOP_LINE_POS - v.position
                if v.position <= STOP_LINE_POS and light in ("RED", "YELLOW"):
                    # Vehicles already moving fast right before a yellow light may proceed safely
                    stopping_dist = (v.speed ** 2) / (2.0 * decel) + 1.5
                    should_stop = (light == "RED") or (dist_to_stop > max(3.5, stopping_dist * 0.7))
                    if should_stop:
                        if dist_to_stop <= 1.2:
                            target_speed = 0.0
                        elif dist_to_stop < 26.0:
                            safe_v = float(np.sqrt(max(0.0, 2.0 * decel * (dist_to_stop - 0.8))))
                            target_speed = min(target_speed, safe_v)

                # Update speed smoothly
                if v.speed < target_speed:
                    v.speed = min(target_speed, v.speed + accel * dt)
                else:
                    v.speed = max(target_speed, v.speed - decel * dt)

                # Advance position and prevent crossing front bumper into leader
                prev_pos = v.position
                v.position += v.speed * dt
                if idx > 0:
                    leader = lane[idx - 1]
                    max_pos = leader.position - (leader.spec["length"] + 2.4)
                    if v.position > max_pos:
                        v.position = max_pos
                        v.speed = min(v.speed, leader.speed)

                # Prevent overshooting stop line on RED
                if prev_pos <= STOP_LINE_POS and v.position > STOP_LINE_POS and light == "RED":
                    v.position = STOP_LINE_POS
                    v.speed = 0.0

                if v.speed < 1.0 and v.position <= STOP_LINE_POS:
                    v.wait_time += dt

                # Track entering and clearing intersection box
                if prev_pos < STOP_LINE_POS <= v.position:
                    v.in_intersection = True
                if prev_pos < BOX_EXIT_POS <= v.position:
                    v.in_intersection = False
                    if v.cleared_time is None:
                        v.cleared_time = self.sim_time
                        self.cleared_vehicles.append(v)
                        if v.is_emergency:
                            self.emergency_clearance_times.append(
                                round(v.cleared_time - v.spawn_time, 2)
                            )
                            self.emergency_response_times.append(
                                round(v.wait_time, 2)
                            )
                            self.controller.clear_ambulance(v.veh_id)

            # Despawn vehicles beyond exit
            self.lanes[d] = [v for v in lane if v.position < DESPAWN_POS]

        q_total = sum(self.queue_by_direction().values())
        self._queue_samples.append(float(q_total) / 4.0)
        return snap

    def get_metrics(self) -> SimMetrics:
        q_by_dir = self.queue_by_direction()
        counts = self.counts_in_detection_zone()
        all_known = list(self.cleared_vehicles)
        for d in DIRECTIONS:
            for v in self.lanes[d]:
                if v.cleared_time is None:
                    all_known.append(v)

        avg_wait = float(np.mean([v.wait_time for v in all_known])) if all_known else 0.0
        # Delay = extra time beyond free-flow travel from SPAWN_POS to BOX_EXIT_POS
        delays = []
        for v in self.cleared_vehicles:
            if v.cleared_time is not None:
                dist = BOX_EXIT_POS - SPAWN_POS
                free_flow = dist / max(1.0, v.spec["max_speed"])
                delays.append(max(0.0, (v.cleared_time - v.spawn_time) - free_flow))
        avg_delay = float(np.mean(delays)) if delays else avg_wait

        avg_queue = float(np.mean(self._queue_samples)) if self._queue_samples else 0.0
        throughput_vpm = (
            (len(self.cleared_vehicles) / self.sim_time) * 60.0 if self.sim_time > 1.0 else 0.0
        )
        util_pct = (
            (self._green_busy_time / self._green_active_time) * 100.0
            if self._green_active_time > 0.1
            else 0.0
        )

        active_count = sum(len(self.lanes[d]) for d in DIRECTIONS)
        em_wait = (
            float(np.mean(self.emergency_response_times))
            if self.emergency_response_times
            else None
        )
        em_clear = (
            float(np.mean(self.emergency_clearance_times))
            if self.emergency_clearance_times
            else None
        )

        return SimMetrics(
            sim_time=round(self.sim_time, 1),
            vehicles_spawned=self.vehicles_spawned,
            vehicles_cleared=len(self.cleared_vehicles),
            active_vehicles=active_count,
            avg_wait_time_s=round(avg_wait, 2),
            avg_delay_s=round(avg_delay, 2),
            avg_queue_length=round(avg_queue, 2),
            throughput_vpm=round(throughput_vpm, 1),
            signal_utilization_pct=round(util_pct, 1),
            emergency_response_time_s=round(em_wait, 2) if em_wait is not None else None,
            emergency_clearance_time_s=round(em_clear, 2) if em_clear is not None else None,
            queue_by_dir=q_by_dir,
            counts_in_zone=counts,
            safety_violations=self.safety_violations,
        )


class DualTrafficSimulator:
    """Runs Adaptive AI and Fixed-Timer worlds side-by-side on identical arrivals."""

    def __init__(
        self,
        scenario_name: str = "Scenario C: Unequal Multi-Road Density",
        rates_vpm: Optional[Dict[str, float]] = None,
        seed: int = 101,
        duration_s: float = 240.0,
        config: Optional[SignalConfig] = None,
    ) -> None:
        self.scenario_name = scenario_name
        preset = SCENARIOS.get(scenario_name, SCENARIOS["Scenario A: Normal Balanced Traffic"])
        self.rates_vpm = dict(rates_vpm) if rates_vpm is not None else dict(preset["rates_vpm"])
        self.seed = seed
        self.duration_s = duration_s
        self.config = config or SignalConfig()

        self.schedule = generate_arrival_schedule(
            rates_vpm=self.rates_vpm,
            duration_s=self.duration_s,
            seed=self.seed,
            ambulance_time=preset.get("ambulance_time"),
            ambulance_dir=preset.get("ambulance_dir", "South"),
        )
        self._schedule_idx = 0

        self.adaptive = IntersectionWorld(mode="ADAPTIVE", config=self.config)
        self.fixed = IntersectionWorld(mode="FIXED", config=self.config)
        self.last_adaptive_snap = self.adaptive.step(0.0)
        self.last_fixed_snap = self.fixed.step(0.0)
        self.history: List[Dict[str, float]] = []

    def inject_ambulance(self, direction: str) -> str:
        """Spawn a test ambulance in BOTH worlds simultaneously for fair measurement."""
        veh_id = f"AMB-TEST-{direction[0]}-{int(self.adaptive.sim_time):03d}-{len(self.adaptive._seen_emergency_ids)+1}"
        self.adaptive.spawn_vehicle(direction, "Ambulance", veh_id=veh_id, is_emergency=True)
        self.fixed.spawn_vehicle(direction, "Ambulance", veh_id=veh_id, is_emergency=True)
        return veh_id

    def step(self, dt: float = 0.2, steps: int = 1) -> None:
        """Advance both worlds identically by `steps * dt` seconds."""
        for _ in range(steps):
            target_t = self.adaptive.sim_time + dt
            while self._schedule_idx < len(self.schedule) and self.schedule[self._schedule_idx].time_s <= target_t:
                ev = self.schedule[self._schedule_idx]
                self.adaptive.spawn_vehicle(ev.direction, ev.vehicle_type, ev.veh_id, ev.is_emergency)
                self.fixed.spawn_vehicle(ev.direction, ev.vehicle_type, ev.veh_id, ev.is_emergency)
                self._schedule_idx += 1

            self.last_adaptive_snap = self.adaptive.step(dt)
            self.last_fixed_snap = self.fixed.step(dt)

            # Record time-series snapshot roughly every 1s of sim time
            if int(self.adaptive.sim_time * 10) % 10 == 0:
                am = self.adaptive.get_metrics()
                fm = self.fixed.get_metrics()
                self.history.append({
                    "time_s": am.sim_time,
                    "adaptive_avg_wait": am.avg_wait_time_s,
                    "fixed_avg_wait": fm.avg_wait_time_s,
                    "adaptive_queue": am.avg_queue_length,
                    "fixed_queue": fm.avg_queue_length,
                    "adaptive_cleared": float(am.vehicles_cleared),
                    "fixed_cleared": float(fm.vehicles_cleared),
                })

    def get_comparison(self) -> Dict[str, SimMetrics]:
        return {
            "adaptive": self.adaptive.get_metrics(),
            "fixed": self.fixed.get_metrics(),
        }


def render_intersection_canvas(
    world: IntersectionWorld,
    snap: SignalSnapshot,
    size: int = 620,
    title: str = "AI Adaptive Intersection",
) -> np.ndarray:
    """Render a crisp dark smart-city top-down view of the 4-way intersection."""
    canvas = np.full((size, size, 3), (18, 22, 32), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    road_half = 58
    lane_offset = 24
    scale = (size * 0.44) / 135.0  # meters -> pixels

    # Subtle grid background
    for g in range(0, size, 40):
        cv2.line(canvas, (g, 0), (g, size), (28, 34, 48), 1)
        cv2.line(canvas, (0, g), (size, g), (28, 34, 48), 1)

    # Roads (asphalt)
    road_col = (45, 50, 62)
    cv2.rectangle(canvas, (cx - road_half, 0), (cx + road_half, size), road_col, -1)
    cv2.rectangle(canvas, (0, cy - road_half), (size, cy + road_half), road_col, -1)

    # Intersection box outline
    cv2.rectangle(
        canvas,
        (cx - road_half, cy - road_half),
        (cx + road_half, cy + road_half),
        (72, 82, 102),
        2,
    )

    # Dashed center dividers
    for p in range(10, size, 24):
        if abs(p - cy) > road_half:
            cv2.line(canvas, (cx, p), (cx, min(size, p + 12)), (150, 158, 172), 2)
        if abs(p - cx) > road_half:
            cv2.line(canvas, (p, cy), (min(size, p + 12), cy), (150, 158, 172), 2)

    # Stop lines & signal heads
    light_bgr = {
        "GREEN": (80, 225, 110),
        "YELLOW": (40, 205, 255),
        "RED": (70, 75, 245),
    }

    stop_px = int(abs(STOP_LINE_POS) * scale)
    # Stop lines
    cv2.line(canvas, (cx - road_half + 4, cy - stop_px), (cx - 2, cy - stop_px), (235, 235, 235), 3)  # North inbound
    cv2.line(canvas, (cx + 2, cy + stop_px), (cx + road_half - 4, cy + stop_px), (235, 235, 235), 3)  # South inbound
    cv2.line(canvas, (cx + stop_px, cy - road_half + 4), (cx + stop_px, cy - 2), (235, 235, 235), 3)  # East inbound
    cv2.line(canvas, (cx - stop_px, cy + 2), (cx - stop_px, cy + road_half - 4), (235, 235, 235), 3)  # West inbound

    # Traffic signal beacons + approach labels
    counts = world.counts_in_detection_zone()
    signal_positions = {
        "North": (cx - road_half - 24, cy - road_half - 20, cx - road_half - 138, 42, "Road A (N)"),
        "East":  (cx + road_half + 24, cy - road_half - 20, cx + road_half + 12,  42, "Road B (E)"),
        "South": (cx + road_half + 24, cy + road_half + 20, cx + road_half + 12, size - 36, "Road C (S)"),
        "West":  (cx - road_half - 24, cy + road_half + 20, cx - road_half - 138, size - 36, "Road D (W)"),
    }
    for d, (sx, sy, lx, ly, label) in signal_positions.items():
        st_color = light_bgr[snap.lights[d]]
        cv2.circle(canvas, (sx, sy), 15, (15, 18, 26), -1)
        cv2.circle(canvas, (sx, sy), 11, st_color, -1)
        cv2.circle(canvas, (sx, sy), 14, st_color, 1)
        cv2.putText(canvas, f"{label}: {counts[d]}", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, snap.lights[d], (lx, ly + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, st_color, 1, cv2.LINE_AA)

    # Draw moving vehicles
    flash = (int(world.sim_time * 6) % 2) == 0
    for d in DIRECTIONS:
        for v in world.lanes[d]:
            spec = v.spec
            dist_m = v.position
            vlen_px = max(7, int(spec["length"] * scale * 1.45))
            vwid_px = max(5, int(spec["width"] * scale * 1.85))

            if d == "North":   # Traveling downward (+y)
                vx = cx - lane_offset
                vy = cy + int(dist_m * scale)
                x1, y1, x2, y2 = vx - vwid_px // 2, vy - vlen_px, vx + vwid_px // 2, vy
            elif d == "South": # Traveling upward (-y)
                vx = cx + lane_offset
                vy = cy - int(dist_m * scale)
                x1, y1, x2, y2 = vx - vwid_px // 2, vy, vx + vwid_px // 2, vy + vlen_px
            elif d == "East":  # Traveling leftward (-x)
                vx = cx - int(dist_m * scale)
                vy = cy - lane_offset
                x1, y1, x2, y2 = vx, vy - vwid_px // 2, vx + vlen_px, vy + vwid_px // 2
            else:              # West traveling rightward (+x)
                vx = cx + int(dist_m * scale)
                vy = cy + lane_offset
                x1, y1, x2, y2 = vx - vlen_px, vy - vwid_px // 2, vx, vy + vwid_px // 2

            if x2 < 0 or x1 >= size or y2 < 0 or y1 >= size:
                continue

            color = spec["color"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (10, 12, 18), 1)

            if v.is_emergency:
                # Red/blue flashing strobe bar on ambulance roof
                mx, my = (x1 + x2) // 2, (y1 + y2) // 2
                strobe_col = (40, 40, 255) if flash else (255, 110, 40)
                cv2.circle(canvas, (mx, my), 5, strobe_col, -1)
                cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), strobe_col, 2)

    # Header bar
    cv2.rectangle(canvas, (0, 0), (size, 28), (12, 16, 24), -1)
    mode_col = (0, 230, 180) if world.mode == "ADAPTIVE" else (180, 180, 200)
    cv2.putText(
        canvas,
        f"{title}  |  t={world.sim_time:.1f}s  |  {snap.phase_direction} {snap.phase_state} ({snap.remaining_time:.1f}s)",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        mode_col,
        1,
        cv2.LINE_AA,
    )

    if snap.emergency.active:
        cv2.rectangle(canvas, (0, size - 26), (size, size), (25, 25, 145), -1)
        cv2.putText(
            canvas,
            f"EMERGENCY PRIORITY: {snap.emergency.direction} ({snap.emergency.status})",
            (12, size - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def export_sumo_files(
    output_dir: Path,
    rates_vpm: Dict[str, float],
    duration_s: float = 180.0,
) -> Path:
    """Export starter SUMO .nod.xml, .edg.xml, and .rou.xml files for optional SUMO use."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "intersection.nod.xml").write_text(
        """<nodes>
    <node id="C" x="0.0" y="0.0" type="traffic_light"/>
    <node id="N" x="0.0" y="150.0" type="priority"/>
    <node id="S" x="0.0" y="-150.0" type="priority"/>
    <node id="E" x="150.0" y="0.0" type="priority"/>
    <node id="W" x="-150.0" y="0.0" type="priority"/>
</nodes>
""",
        encoding="utf-8",
    )

    (output_dir / "intersection.edg.xml").write_text(
        """<edges>
    <edge id="N2C" from="N" to="C" numLanes="1" speed="13.9"/>
    <edge id="C2S" from="C" to="S" numLanes="1" speed="13.9"/>
    <edge id="S2C" from="S" to="C" numLanes="1" speed="13.9"/>
    <edge id="C2N" from="C" to="N" numLanes="1" speed="13.9"/>
    <edge id="E2C" from="E" to="C" numLanes="1" speed="13.9"/>
    <edge id="C2W" from="C" to="W" numLanes="1" speed="13.9"/>
    <edge id="W2C" from="W" to="C" numLanes="1" speed="13.9"/>
    <edge id="C2E" from="C" to="E" numLanes="1" speed="13.9"/>
</edges>
""",
        encoding="utf-8",
    )

    route_lines = [
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" length="4.5" maxSpeed="12.0"/>',
        '    <vType id="ambulance" vClass="emergency" accel="3.5" decel="5.0" length="5.6" maxSpeed="15.0" color="1,1,1"/>',
        '    <route id="r_N" edges="N2C C2S"/>',
        '    <route id="r_S" edges="S2C C2N"/>',
        '    <route id="r_E" edges="E2C C2W"/>',
        '    <route id="r_W" edges="W2C C2E"/>',
    ]
    for d, r_id in [("North", "r_N"), ("South", "r_S"), ("East", "r_E"), ("West", "r_W")]:
        vph = max(1, int(rates_vpm.get(d, 6.0) * 60))
        route_lines.append(
            f'    <flow id="flow_{d}" type="car" route="{r_id}" begin="0" end="{int(duration_s)}" vehsPerHour="{vph}"/>'
        )
    route_lines.append(
        '    <vehicle id="ambulance_demo" type="ambulance" route="r_S" depart="18"/>'
    )
    route_lines.append("</routes>\n")
    (output_dir / "intersection.rou.xml").write_text("\n".join(route_lines), encoding="utf-8")
    return output_dir
