"""Features 3 & 6: Safe 4-way adaptive traffic signal & emergency controller.

Design & safety invariants:
  - Exactly four approaches: North (Road A), East (Road B), South (Road C), West (Road D)
  - NEVER allows conflicting approaches to hold GREEN simultaneously.
  - Supports phase transitions strictly via: GREEN -> YELLOW -> ALL_RED -> GREEN.
  - Demand-proportional green duration bounded by [min_green, max_green].
  - Anti-starvation: tracks wait time per road; roads waiting longer than
    `max_wait_before_priority` receive a priority boost and are selected next.
  - Ambulance preemption:
      * If another road is GREEN, transitions safely through YELLOW + ALL_RED.
      * Holds ambulance road GREEN while emergency vehicle approaches/crosses.
      * Remembers handled emergency IDs so the same ambulance does not re-trigger.
      * Logs exact activation latency (time from detection to target GREEN).
      * Returns seamlessly to adaptive cycle once ambulance clears.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

DIRECTIONS = ["North", "East", "South", "West"]
DIRECTION_LABELS = {
    "North": "Road A (North)",
    "East": "Road B (East)",
    "South": "Road C (South)",
    "West": "Road D (West)",
}


@dataclass
class SignalConfig:
    min_green: float = 10.0
    max_green: float = 55.0
    base_green: float = 8.0
    seconds_per_vehicle: float = 2.4
    yellow_time: float = 3.0
    all_red_time: float = 2.0
    fixed_green_time: float = 25.0
    max_wait_before_priority: float = 90.0
    starvation_weight: float = 0.25


@dataclass
class EmergencyState:
    active: bool = False
    direction: Optional[str] = None
    vehicle_id: Optional[str] = None
    detected_at: Optional[float] = None
    green_activated_at: Optional[float] = None
    activation_latency_s: Optional[float] = None
    status: str = "INACTIVE"  # INACTIVE, CLEARING_CONFLICT, PRIORITY_GREEN, CLEARED


@dataclass
class SignalSnapshot:
    phase_direction: str
    phase_state: str               # GREEN, YELLOW, ALL_RED
    time_in_phase: float
    remaining_time: float
    allocated_green: float
    lights: Dict[str, str]         # direction -> "GREEN" | "YELLOW" | "RED"
    emergency: EmergencyState
    wait_ages: Dict[str, float]
    safety_ok: bool


def calculate_adaptive_green(
    vehicle_count: int,
    config: Optional[SignalConfig] = None,
) -> float:
    """Compute bounded demand-proportional green time for a single approach."""
    cfg = config or SignalConfig()
    raw = cfg.base_green + max(0, vehicle_count) * cfg.seconds_per_vehicle
    return float(max(cfg.min_green, min(cfg.max_green, round(raw, 1))))


def calculate_all_allocations(
    counts: Dict[str, int],
    config: Optional[SignalConfig] = None,
) -> Dict[str, float]:
    """Compute planned green times for all 4 roads (proportional & bounded)."""
    cfg = config or SignalConfig()
    return {d: calculate_adaptive_green(counts.get(d, 0), cfg) for d in DIRECTIONS}


def check_signal_safety(lights: Dict[str, str]) -> bool:
    """Safety invariant: at most one approach may be non-RED (GREEN or YELLOW)."""
    active = [d for d, state in lights.items() if state in ("GREEN", "YELLOW")]
    return len(active) <= 1


class TrafficSignalController:
    """Deterministic step-based 4-way signal controller (fixed or adaptive)."""

    def __init__(
        self,
        mode: str = "ADAPTIVE",
        config: Optional[SignalConfig] = None,
    ) -> None:
        assert mode in ("ADAPTIVE", "FIXED"), f"Unsupported mode: {mode}"
        self.mode = mode
        self.config = config or SignalConfig()

        self.sim_time: float = 0.0
        self.current_idx: int = 0
        self.phase_state: str = "GREEN"  # GREEN | YELLOW | ALL_RED
        self.time_in_phase: float = 0.0
        self.allocated_green: float = (
            self.config.fixed_green_time if mode == "FIXED" else self.config.min_green
        )
        self.next_direction: Optional[str] = None
        self.wait_ages: Dict[str, float] = {d: 0.0 for d in DIRECTIONS}
        self.green_served_count: Dict[str, int] = {d: 0 for d in DIRECTIONS}
        self.emergency = EmergencyState()
        self._handled_emergency_ids: set[str] = set()
        self.completed_emergencies: List[EmergencyState] = []

    @property
    def current_direction(self) -> str:
        return DIRECTIONS[self.current_idx]

    def reset(self) -> None:
        self.__init__(mode=self.mode, config=self.config)

    def _choose_next_direction(self, counts: Dict[str, int]) -> str:
        if self.mode == "FIXED":
            return DIRECTIONS[(self.current_idx + 1) % len(DIRECTIONS)]

        # Anti-starvation: immediately serve any road waiting too long
        starving = [
            d for d in DIRECTIONS
            if d != self.current_direction and self.wait_ages[d] >= self.config.max_wait_before_priority
        ]
        if starving:
            return max(starving, key=lambda d: (self.wait_ages[d], counts.get(d, 0)))

        # Priority score = demand + wait-age fairness term
        candidates = [d for d in DIRECTIONS if d != self.current_direction]
        return max(
            candidates,
            key=lambda d: counts.get(d, 0) + self.config.starvation_weight * (self.wait_ages[d] / 10.0),
        )

    def _green_duration_for(self, direction: str, counts: Dict[str, int]) -> float:
        if self.mode == "FIXED":
            return self.config.fixed_green_time
        return calculate_adaptive_green(counts.get(direction, 0), self.config)

    def report_ambulance(self, direction: str, vehicle_id: str) -> None:
        """Notify controller of a confirmed ambulance approaching `direction`."""
        if self.mode == "FIXED":
            # Fixed-timer baseline does NOT preempt signals (fair comparison baseline)
            return
        if direction not in DIRECTIONS:
            return
        if vehicle_id in self._handled_emergency_ids:
            return
        if self.emergency.active and self.emergency.vehicle_id == vehicle_id:
            return

        self.emergency = EmergencyState(
            active=True,
            direction=direction,
            vehicle_id=vehicle_id,
            detected_at=self.sim_time,
            status="CLEARING_CONFLICT",
        )

        if self.current_direction == direction and self.phase_state == "GREEN":
            self.emergency.green_activated_at = self.sim_time
            self.emergency.activation_latency_s = 0.0
            self.emergency.status = "PRIORITY_GREEN"
            self.next_direction = None
        else:
            # Trigger safe transition instead of abrupt red/green flip
            self.next_direction = direction
            if self.phase_state == "GREEN":
                self.phase_state = "YELLOW"
                self.time_in_phase = 0.0

    def clear_ambulance(self, vehicle_id: str) -> None:
        """Signal that the ambulance has cleared the intersection."""
        if self.emergency.active and self.emergency.vehicle_id == vehicle_id:
            self._handled_emergency_ids.add(vehicle_id)
            finished = EmergencyState(
                active=False,
                direction=self.emergency.direction,
                vehicle_id=self.emergency.vehicle_id,
                detected_at=self.emergency.detected_at,
                green_activated_at=self.emergency.green_activated_at,
                activation_latency_s=self.emergency.activation_latency_s,
                status="CLEARED",
            )
            self.completed_emergencies.append(finished)
            self.emergency = EmergencyState(status="INACTIVE")
            # Resume adaptive timing normally
            self.time_in_phase = min(self.time_in_phase, self.allocated_green)

    def get_lights(self) -> Dict[str, str]:
        lights = {d: "RED" for d in DIRECTIONS}
        if self.phase_state == "GREEN":
            lights[self.current_direction] = "GREEN"
        elif self.phase_state == "YELLOW":
            lights[self.current_direction] = "YELLOW"
        # ALL_RED leaves every direction RED
        return lights

    def step(self, dt: float, counts: Dict[str, int]) -> SignalSnapshot:
        """Advance signal state machine by `dt` seconds."""
        self.sim_time += dt
        self.time_in_phase += dt

        for d in DIRECTIONS:
            if d == self.current_direction and self.phase_state == "GREEN":
                self.wait_ages[d] = 0.0
            else:
                self.wait_ages[d] += dt

        if self.emergency.active and self.emergency.direction is not None:
            em_dir = self.emergency.direction
            if self.phase_state == "GREEN" and self.current_direction == em_dir:
                # Hold green while ambulance approaches/crosses
                self.emergency.status = "PRIORITY_GREEN"
                if self.emergency.green_activated_at is None:
                    self.emergency.green_activated_at = self.sim_time
                    self.emergency.activation_latency_s = round(
                        self.sim_time - (self.emergency.detected_at or self.sim_time), 2
                    )
            elif self.phase_state == "YELLOW" and self.time_in_phase + 1e-9 >= self.config.yellow_time:
                self.phase_state = "ALL_RED"
                self.time_in_phase = 0.0
            elif self.phase_state == "ALL_RED" and self.time_in_phase + 1e-9 >= self.config.all_red_time:
                self.current_idx = DIRECTIONS.index(em_dir)
                self.phase_state = "GREEN"
                self.time_in_phase = 0.0
                self.allocated_green = self._green_duration_for(em_dir, counts)
                self.green_served_count[em_dir] += 1
                self.emergency.green_activated_at = self.sim_time
                self.emergency.activation_latency_s = round(
                    self.sim_time - (self.emergency.detected_at or self.sim_time), 2
                )
                self.emergency.status = "PRIORITY_GREEN"
        else:
            if self.phase_state == "GREEN":
                if self.time_in_phase + 1e-9 >= self.allocated_green:
                    self.next_direction = self._choose_next_direction(counts)
                    self.phase_state = "YELLOW"
                    self.time_in_phase = 0.0
            elif self.phase_state == "YELLOW":
                if self.time_in_phase + 1e-9 >= self.config.yellow_time:
                    self.phase_state = "ALL_RED"
                    self.time_in_phase = 0.0
            elif self.phase_state == "ALL_RED":
                if self.time_in_phase + 1e-9 >= self.config.all_red_time:
                    nxt = self.next_direction or self._choose_next_direction(counts)
                    self.current_idx = DIRECTIONS.index(nxt)
                    self.next_direction = None
                    self.phase_state = "GREEN"
                    self.time_in_phase = 0.0
                    self.allocated_green = self._green_duration_for(nxt, counts)
                    self.green_served_count[nxt] += 1

        lights = self.get_lights()
        safety_ok = check_signal_safety(lights)
        if not safety_ok:
            raise RuntimeError(f"SAFETY VIOLATION: Conflicting green lights: {lights}")

        if self.phase_state == "GREEN":
            rem = max(0.0, self.allocated_green - self.time_in_phase)
        elif self.phase_state == "YELLOW":
            rem = max(0.0, self.config.yellow_time - self.time_in_phase)
        else:
            rem = max(0.0, self.config.all_red_time - self.time_in_phase)

        return SignalSnapshot(
            phase_direction=self.current_direction,
            phase_state=self.phase_state,
            time_in_phase=round(self.time_in_phase, 1),
            remaining_time=round(rem, 1),
            allocated_green=round(self.allocated_green, 1),
            lights=lights,
            emergency=EmergencyState(
                active=self.emergency.active,
                direction=self.emergency.direction,
                vehicle_id=self.emergency.vehicle_id,
                detected_at=self.emergency.detected_at,
                green_activated_at=self.emergency.green_activated_at,
                activation_latency_s=self.emergency.activation_latency_s,
                status=self.emergency.status,
            ),
            wait_ages={d: round(v, 1) for d, v in self.wait_ages.items()},
            safety_ok=safety_ok,
        )
