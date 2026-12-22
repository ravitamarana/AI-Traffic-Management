"""Smart-City AI-Powered Intelligent Traffic Management System Dashboard.

Integrates:
  - Feature 1: Adverse weather & night/low-light detection + adaptive enhancement
  - Feature 2: Occlusion-resilient YOLOv8n + ByteTrack tracking & sliding-window counting
  - Feature 3: Ambulance visual detection + safe emergency priority preemption
  - Feature 4: Physics-based 4-way intersection simulation (Fixed vs AI Adaptive)
  - Feature 6: Anti-starvation adaptive signal timing & safety invariant monitor
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from modules.ambulance_detector import AmbulanceDetector, CUSTOM_MODEL_PATH
from modules.signal_controller import (
    DIRECTIONS,
    DIRECTION_LABELS,
    SignalConfig,
    TrafficSignalController,
    calculate_all_allocations,
)
from modules.simulation_engine import (
    SCENARIOS,
    DualTrafficSimulator,
    export_sumo_files,
    render_intersection_canvas,
)
from modules.vehicle_tracker import RoadVehicleTracker, get_density_label
from modules.weather_enhancement import enhance_frame, simulate_weather_condition

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

CAMERA_SOURCES = {
    "North": BASE_DIR / "videos" / "cam1.mp4",
    "East": BASE_DIR / "videos" / "cam2.mp4",
    "South": BASE_DIR / "videos" / "cam3.mp4",
    "West": BASE_DIR / "videos" / "cam4.mp4",
}

st.set_page_config(
    page_title="AI Traffic Control Room",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Smart-City Dark Control-Room Theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at top right, #111c33 0%, #090d16 55%, #070a12 100%);
        color: #e5edf7;
      }
      section[data-testid="stSidebar"] {
        background-color: #0d1322;
        border-right: 1px solid #1e293b;
      }
      .hero-banner {
        background: linear-gradient(120deg, #0f1b30 0%, #13233d 60%, #0f2933 100%);
        border: 1px solid #243b5e;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
      }
      .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: 0.3px;
      }
      .hero-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-top: 4px;
      }
      .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.4px;
        margin-left: 6px;
      }
      .badge-live { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(52,211,153,0.45); }
      .badge-sim  { background: rgba(56,189,248,0.18); color: #38bdf8; border: 1px solid rgba(56,189,248,0.45); }
      .badge-safe { background: rgba(34,197,94,0.15); color: #4ade80; border: 1px solid rgba(74,222,128,0.45); }
      .badge-warn { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(251,191,36,0.45); }
      .badge-em   { background: rgba(239,68,68,0.22); color: #f87171; border: 1px solid rgba(248,113,113,0.6); animation: pulse 1.2s infinite; }
      @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(239,68,68,0.5); }
        70% { box-shadow: 0 0 0 8px rgba(239,68,68,0); }
        100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
      }
      .metric-card {
        background: #101829;
        border: 1px solid #1f2d47;
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 10px;
      }
      .metric-label { font-size: 0.74rem; color: #8ea0ba; text-transform: uppercase; letter-spacing: 0.5px; }
      .metric-value { font-size: 1.38rem; font-weight: 700; color: #f1f5f9; margin-top: 2px; }
      .metric-delta { font-size: 0.76rem; color: #34d399; margin-top: 2px; }
      .metric-delta-neg { font-size: 0.76rem; color: #f87171; margin-top: 2px; }
      .sig-card {
        background: #0f1728;
        border: 1px solid #22304b;
        border-radius: 12px;
        padding: 12px;
        text-align: center;
      }
      .sig-dot {
        width: 24px; height: 24px; border-radius: 50%; margin: 6px auto;
        display: inline-block;
      }
      .dot-green { background: #22c55e; box-shadow: 0 0 14px rgba(34,197,94,0.85); }
      .dot-yellow { background: #f59e0b; box-shadow: 0 0 14px rgba(245,158,11,0.85); }
      .dot-red { background: #ef4444; box-shadow: 0 0 12px rgba(239,68,68,0.6); }
      .cam-card-meta {
        background: #0f1728;
        border: 1px solid #1f2d47;
        border-radius: 10px;
        padding: 8px 12px;
        margin-top: 6px;
        font-size: 0.82rem;
      }
      .section-tag {
        font-size: 0.72rem;
        color: #93c5fd;
        letter-spacing: 0.7px;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: 6px;
      }
      .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #0d1424;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid #1e293b;
      }
      .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: #94a3b8;
        padding: 8px 14px;
        font-weight: 600;
      }
      .stTabs [aria-selected="true"] {
        background: #1b2c4a !important;
        color: #f8fafc !important;
        border: 1px solid #33548a;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Resources & Helpers
# ---------------------------------------------------------------------------
def get_video_frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 1
    cap.release()
    return max(1, n)


def read_video_frame_at(path: Path, frame_idx: int) -> np.ndarray | None:
    if not path.exists():
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    safe_idx = frame_idx % total
    cap.set(cv2.CAP_PROP_POS_FRAMES, safe_idx)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


@st.cache_resource
def get_cv_pipeline(conf: float):
    """Create isolated per-camera ByteTrack trackers and ambulance detectors."""
    trackers = {
        d: RoadVehicleTracker(camera_id=i + 1, conf=conf, window_size=15)
        for i, d in enumerate(DIRECTIONS)
    }
    detectors = {d: AmbulanceDetector(direction=d) for d in DIRECTIONS}
    return trackers, detectors


def init_session_state() -> None:
    if "cv_frame_idx" not in st.session_state:
        st.session_state.cv_frame_idx = 18
    if "cv_window_frames" not in st.session_state:
        st.session_state.cv_window_frames = 3
    if "sim_scenario" not in st.session_state:
        st.session_state.sim_scenario = "Scenario D: Ambulance During Heavy Traffic"
    if "sim_seed" not in st.session_state:
        st.session_state.sim_seed = 101
    if "sim_running" not in st.session_state:
        st.session_state.sim_running = False
    if "sim_engine" not in st.session_state:
        st.session_state.sim_engine = DualTrafficSimulator(
            scenario_name=st.session_state.sim_scenario,
            seed=st.session_state.sim_seed,
        )
    if "benchmark_result" not in st.session_state:
        st.session_state.benchmark_result = None


def metric_card(label: str, value: str, delta: str = "", positive: bool = True) -> str:
    d_cls = "metric-delta" if positive else "metric-delta-neg"
    d_html = f'<div class="{d_cls}">{delta}</div>' if delta else ""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'{d_html}</div>'
    )


def light_dot_html(state: str) -> str:
    cls = {"GREEN": "dot-green", "YELLOW": "dot-yellow", "RED": "dot-red"}.get(state, "dot-red")
    return f'<span class="sig-dot {cls}"></span>'


def run_cv_window(
    frame_idx: int,
    window_steps: int,
    weather_mode: str,
    stress_weather: str,
    conf: float,
):
    """Run multi-frame occlusion-resilient tracking across all 4 recorded videos."""
    trackers, amb_detectors = get_cv_pipeline(round(conf, 2))
    cam_outputs = {}
    road_counts: Dict[str, int] = {}

    for d in DIRECTIONS:
        path = CAMERA_SOURCES[d]
        tracker = trackers[d]
        amb_det = amb_detectors[d]
        tracker.reset()
        amb_det.reset()

        last_raw = None
        last_enh = None
        last_cond = None
        last_snap = None
        last_amb = None

        for step_offset in range(window_steps):
            raw = read_video_frame_at(path, frame_idx + step_offset)
            if raw is None:
                continue
            if stress_weather != "NONE":
                raw = simulate_weather_condition(raw, stress_weather, seed=frame_idx + step_offset)
            enhanced, cond = enhance_frame(raw, mode=weather_mode)
            snap = tracker.process_frame(enhanced, draw=True)
            amb = amb_det.analyze_frame(enhanced, snap.active_vehicles)

            # Highlight ambulance bounding box clearly when detected
            if amb.detected and amb.bbox is not None:
                x1, y1, x2, y2 = amb.bbox
                cv2.rectangle(snap.annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                tag = "AMBULANCE CONFIRMED" if amb.confirmed else f"AMBULANCE? {amb.score:.2f}"
                cv2.putText(
                    snap.annotated_frame,
                    tag,
                    (x1, max(18, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            last_raw, last_enh, last_cond, last_snap, last_amb = raw, enhanced, cond, snap, amb

        cam_outputs[d] = {
            "raw": last_raw,
            "enhanced": last_enh,
            "condition": last_cond,
            "snapshot": last_snap,
            "ambulance": last_amb,
        }
        road_counts[d] = last_snap.window_total if last_snap is not None else 0

    return cam_outputs, road_counts


# ---------------------------------------------------------------------------
# App Initialization & Sidebar
# ---------------------------------------------------------------------------
init_session_state()

with st.sidebar:
    st.markdown("### Control Room Settings")
    st.caption("Configure real-video CV pipeline and adaptive signal bounds.")

    weather_mode = st.selectbox(
        "Weather / Night Enhancement",
        ["AUTO", "NIGHT", "FOG", "RAIN_LOW_CONTRAST", "DAYLIGHT", "NONE"],
        index=0,
        help="AUTO inspects luminance, contrast, sharpness, and haze on every frame.",
    )
    stress_weather = st.selectbox(
        "Synthetic Weather Stress Test",
        ["NONE", "NIGHT", "FOG", "RAIN"],
        index=0,
        help="Applies deterministic test degradation to verify Feature 1 enhancement.",
    )
    det_conf = st.slider("YOLO Confidence Threshold", 0.15, 0.60, 0.22, 0.01)
    cv_window = st.slider("Tracking Window (frames)", 1, 8, 3, 1,
                          help="Number of consecutive frames tracked with ByteTrack to stabilize counts and occlusions.")

    st.divider()
    st.markdown("### Adaptive Signal Bounds")
    min_green = st.slider("Min Green (s)", 8, 25, 10, 1)
    max_green = st.slider("Max Green (s)", 30, 80, 55, 5)
    sec_per_veh = st.slider("Seconds per Vehicle", 1.0, 4.5, 2.4, 0.2)
    yellow_time = st.slider("Yellow Clearance (s)", 2, 5, 3, 1)
    all_red_time = st.slider("All-Red Clearance (s)", 1, 4, 2, 1)

    sig_cfg = SignalConfig(
        min_green=float(min_green),
        max_green=float(max_green),
        seconds_per_vehicle=float(sec_per_veh),
        yellow_time=float(yellow_time),
        all_red_time=float(all_red_time),
    )

    st.divider()
    model_status = "Custom YOLO loaded" if CUSTOM_MODEL_PATH.exists() else "YOLOv8n + CV Multi-Cue"
    st.caption(f"**Ambulance Engine:** {model_status}")
    st.caption("**Simulation Engine:** Physics-Based Fallback (SUMO not installed)")


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
sim_engine: DualTrafficSimulator = st.session_state.sim_engine
sim_em_active = sim_engine.last_adaptive_snap.emergency.active
em_badge = (
    '<span class="badge badge-em">EMERGENCY PRIORITY ACTIVE</span>'
    if sim_em_active
    else '<span class="badge badge-safe">SAFETY: 0 CONFLICTS</span>'
)

st.markdown(
    f"""
    <div class="hero-banner">
      <div>
        <div class="hero-title">🚦 AI-Powered Intelligent Traffic Management System</div>
        <div class="hero-sub">Smart-City Control Room &bull; Weather-Adaptive YOLOv8n + ByteTrack &bull; Ambulance Preemption &bull; Paired Microscopic Simulation</div>
      </div>
      <div>
        <span class="badge badge-live">LIVE VIDEO CV</span>
        <span class="badge badge-sim">SIMULATION READY</span>
        {em_badge}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_live, tab_sim, tab_compare, tab_analytics, tab_arch = st.tabs([
    "Live Traffic & Weather CV",
    "4-Way Simulation & Emergency",
    "Fixed vs AI Comparison",
    "Pipeline Analytics",
    "Algorithm & Demo Guide",
])

# ===========================================================================
# TAB 1: LIVE TRAFFIC, WEATHER ENHANCEMENT, OCCLUSION TRACKING & AMBULANCE CV
# ===========================================================================
with tab_live:
    st.markdown('<div class="section-tag">Measured Output &bull; Real Recorded Road Videos (cam1–cam4)</div>', unsafe_allow_html=True)

    c_nav1, c_nav2, c_nav3, c_nav4 = st.columns([3, 1, 1, 1])
    with c_nav1:
        frame_idx = st.slider(
            "Video Frame Position (synchronized across cameras)",
            0, 110, int(st.session_state.cv_frame_idx), 1,
            key="cv_frame_slider",
        )
        st.session_state.cv_frame_idx = frame_idx
    with c_nav2:
        st.write("")
        if st.button("Advance +10 Frames", width="stretch"):
            st.session_state.cv_frame_idx = (frame_idx + 10) % 111
            st.rerun()
    with c_nav3:
        st.write("")
        if st.button("Reset Frame 0", width="stretch"):
            st.session_state.cv_frame_idx = 0
            st.rerun()
    with c_nav4:
        st.write("")
        show_compare = st.checkbox("Raw vs Enhanced", value=False)

    if stress_weather != "NONE":
        st.info(
            f"**Synthetic Stress Test Active (`{stress_weather}`):** frames are artificially degraded to verify Feature 1 image enhancement. Set *Synthetic Weather Stress Test* to `NONE` to inspect unaltered recordings."
        )

    cam_outputs, road_counts = run_cv_window(
        frame_idx=st.session_state.cv_frame_idx,
        window_steps=cv_window,
        weather_mode=weather_mode,
        stress_weather=stress_weather,
        conf=det_conf,
    )
    planned_greens = calculate_all_allocations(road_counts, sig_cfg)

    # Top KPI summary strip
    total_win = sum(road_counts.values())
    total_occ = sum(
        cam_outputs[d]["snapshot"].occluded_count
        for d in DIRECTIONS
        if cam_outputs[d]["snapshot"] is not None
    )
    confirmed_ambs = [
        d for d in DIRECTIONS
        if cam_outputs[d]["ambulance"] is not None and cam_outputs[d]["ambulance"].confirmed
    ]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(metric_card("Windowed Vehicles (4 Roads)", str(total_win), "Tracked via ByteTrack"), unsafe_allow_html=True)
    k2.markdown(metric_card("Occluded Vehicles Flagged", str(total_occ), "Behind trucks/buses or large vehicles"), unsafe_allow_html=True)
    k3.markdown(
        metric_card(
            "Priority Approach",
            DIRECTION_LABELS[max(road_counts, key=lambda k: road_counts[k])],
            f"Allocated {max(planned_greens.values()):.1f}s green",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        metric_card(
            "CV Ambulance Status",
            f"CONFIRMED ({confirmed_ambs[0]})" if confirmed_ambs else "NO AMBULANCE",
            "Multi-cue + temporal check",
            positive=not bool(confirmed_ambs),
        ),
        unsafe_allow_html=True,
    )

    # 2x2 Camera Grid
    grid_cols = st.columns(2)
    for idx, d in enumerate(DIRECTIONS):
        info = cam_outputs[d]
        snap = info["snapshot"]
        cond = info["condition"]
        amb = info["ambulance"]
        with grid_cols[idx % 2]:
            st.markdown(f"**{DIRECTION_LABELS[d]}** &mdash; `{CAMERA_SOURCES[d].name}`")
            if snap is not None:
                st.image(
                    cv2.cvtColor(snap.annotated_frame, cv2.COLOR_BGR2RGB),
                    width="stretch",
                )
                wc = snap.window_counts
                density = get_density_label(snap.window_total)
                d_color = {"HIGH": "#f87171", "MEDIUM": "#fbbf24", "LOW": "#34d399"}[density]
                st.markdown(
                    f"""
                    <div class="cam-card-meta">
                      <b>Condition:</b> {cond.condition} &nbsp;|&nbsp;
                      <b>Enhancement:</b> {cond.enhancement_applied}<br>
                      <b>Brightness:</b> {cond.brightness:.1f} &bull;
                      <b>Contrast:</b> {cond.contrast:.1f} &bull;
                      <b>Sharpness:</b> {cond.sharpness:.1f}<br>
                      <b>Cars:</b> {wc['Cars']} &nbsp; <b>Bikes:</b> {wc['Motorcycles']} &nbsp;
                      <b>Buses:</b> {wc['Buses']} &nbsp; <b>Trucks:</b> {wc['Trucks']} &nbsp;|&nbsp;
                      <b>Occluded:</b> {snap.occluded_count}<br>
                      <b>Window Total:</b> {snap.window_total} &nbsp;|&nbsp;
                      <b>Density:</b> <span style="color:{d_color};font-weight:700;">{density}</span> &nbsp;|&nbsp;
                      <b>Adaptive Green:</b> {planned_greens[d]:.1f}s &nbsp;|&nbsp;
                      <b>Amb Score:</b> {amb.score:.2f}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if show_compare and info["raw"] is not None and info["enhanced"] is not None:
                    bcol1, bcol2 = st.columns(2)
                    bcol1.image(cv2.cvtColor(info["raw"], cv2.COLOR_BGR2RGB), caption="Raw Frame", width="stretch")
                    bcol2.image(cv2.cvtColor(info["enhanced"], cv2.COLOR_BGR2RGB), caption="Enhanced Frame", width="stretch")
            else:
                st.error(f"Could not read frame from {CAMERA_SOURCES[d].name}")

    # Adaptive Signal Allocation Snapshot driven by measured CV counts
    st.markdown("#### Live Adaptive Signal Allocation (from Measured Video Counts)")
    lead_dir = confirmed_ambs[0] if confirmed_ambs else max(road_counts, key=lambda k: road_counts[k])
    scols = st.columns(4)
    for i, d in enumerate(DIRECTIONS):
        state = "GREEN" if d == lead_dir else "RED"
        with scols[i]:
            st.markdown(
                f"""
                <div class="sig-card">
                  <div class="metric-label">{DIRECTION_LABELS[d]}</div>
                  {light_dot_html(state)}
                  <div style="font-weight:700;font-size:1.05rem;">{state}</div>
                  <div style="font-size:0.82rem;color:#94a3b8;">Vehicles: {road_counts[d]} &bull; Green: {planned_greens[d]:.1f}s</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 2: 4-WAY PHYSICS SIMULATION & AMBULANCE PRIORITY
# ===========================================================================
with tab_sim:
    st.markdown('<div class="section-tag">Simulated Output &bull; Physics-Based 4-Way Intersection (No SUMO Installed)</div>', unsafe_allow_html=True)

    s_ctrl1, s_ctrl2, s_ctrl3 = st.columns([2.4, 1.1, 1.1])
    with s_ctrl1:
        selected_scenario = st.selectbox(
            "Traffic Scenario",
            list(SCENARIOS.keys()),
            index=list(SCENARIOS.keys()).index(st.session_state.sim_scenario),
        )
        st.caption(SCENARIOS[selected_scenario]["description"])
    with s_ctrl2:
        sim_seed = st.number_input("Arrival Seed", min_value=1, max_value=9999, value=int(st.session_state.sim_seed), step=1)
    with s_ctrl3:
        sim_speed_steps = st.selectbox("Step Size", [10, 25, 50], index=1, format_func=lambda x: f"{x * 0.2:.0f}s / step")

    # Adjustable per-road density sliders
    preset_rates = SCENARIOS[selected_scenario]["rates_vpm"]
    with st.expander("Customize Traffic Density (vehicles/min per road)", expanded=False):
        rcols = st.columns(4)
        custom_rates = {}
        for i, d in enumerate(DIRECTIONS):
            with rcols[i]:
                custom_rates[d] = st.slider(
                    DIRECTION_LABELS[d], 0.0, 35.0, float(preset_rates[d]), 1.0,
                    key=f"rate_{selected_scenario}_{d}",
                )

    # Control buttons
    b1, b2, b3, b4, b5 = st.columns([1, 1, 1, 1.4, 1.6])
    with b1:
        if st.button("▶ Start", width="stretch", type="primary"):
            st.session_state.sim_running = True
    with b2:
        if st.button("⏸ Pause", width="stretch"):
            st.session_state.sim_running = False
    with b3:
        if st.button("⏭ Step", width="stretch"):
            st.session_state.sim_running = False
            st.session_state.sim_engine.step(dt=0.2, steps=int(sim_speed_steps))
    with b4:
        if st.button("↺ Reset", width="stretch"):
            st.session_state.sim_running = False
            st.session_state.sim_scenario = selected_scenario
            st.session_state.sim_seed = int(sim_seed)
            st.session_state.sim_engine = DualTrafficSimulator(
                scenario_name=selected_scenario,
                rates_vpm=custom_rates,
                seed=int(sim_seed),
                config=sig_cfg,
            )
            st.session_state.benchmark_result = None
            st.rerun()
    with b5:
        amb_dir = st.selectbox("Ambulance Road", DIRECTIONS, index=2, label_visibility="collapsed")
        if st.button("🚑 Trigger Test Ambulance", width="stretch"):
            vid = st.session_state.sim_engine.inject_ambulance(amb_dir)
            st.toast(f"Simulated ambulance {vid} spawned on {DIRECTION_LABELS[amb_dir]} (both worlds).")

    # Recreate engine if scenario changed directly
    if selected_scenario != st.session_state.sim_scenario:
        st.session_state.sim_running = False
        st.session_state.sim_scenario = selected_scenario
        st.session_state.sim_seed = int(sim_seed)
        st.session_state.sim_engine = DualTrafficSimulator(
            scenario_name=selected_scenario,
            rates_vpm=SCENARIOS[selected_scenario]["rates_vpm"],
            seed=int(sim_seed),
            config=sig_cfg,
        )

    sim_engine = st.session_state.sim_engine

    # Advance simulation cleanly when running (bounded per rerun so UI stays responsive)
    if st.session_state.sim_running:
        sim_engine.step(dt=0.2, steps=int(sim_speed_steps))
        if sim_engine.adaptive.sim_time >= 240.0:
            st.session_state.sim_running = False

    comp = sim_engine.get_comparison()
    am, fm = comp["adaptive"], comp["fixed"]
    a_snap = sim_engine.last_adaptive_snap
    f_snap = sim_engine.last_fixed_snap

    # Emergency Status Panel
    em = a_snap.emergency
    last_completed = (
        sim_engine.adaptive.controller.completed_emergencies[-1]
        if sim_engine.adaptive.controller.completed_emergencies
        else None
    )
    ek1, ek2, ek3, ek4, ek5 = st.columns(5)
    ek1.markdown(
        metric_card(
            "Emergency Status",
            em.status if em.active else (last_completed.status if last_completed else "INACTIVE"),
            "Adaptive World Only" if em.active else "Normal Adaptive Cycle",
            positive=not em.active,
        ),
        unsafe_allow_html=True,
    )
    ek2.markdown(
        metric_card(
            "Ambulance Direction",
            em.direction or (last_completed.direction if last_completed else "—"),
            em.vehicle_id or "",
        ),
        unsafe_allow_html=True,
    )
    lat_val = (
        em.activation_latency_s
        if em.activation_latency_s is not None
        else (last_completed.activation_latency_s if last_completed else None)
    )
    ek3.markdown(
        metric_card(
            "Priority Activation",
            f"{lat_val:.2f}s" if lat_val is not None else "—",
            "Detection → Target GREEN",
        ),
        unsafe_allow_html=True,
    )
    ek4.markdown(
        metric_card(
            "Simulation Time",
            f"{am.sim_time:.1f}s",
            f"Spawned {am.vehicles_spawned} | Cleared {am.vehicles_cleared}",
        ),
        unsafe_allow_html=True,
    )
    ek5.markdown(
        metric_card(
            "Safety Violations",
            str(am.safety_violations + fm.safety_violations),
            "Conflicting greens blocked",
            positive=(am.safety_violations + fm.safety_violations) == 0,
        ),
        unsafe_allow_html=True,
    )

    # Dual Intersection Views
    vcol1, vcol2 = st.columns(2)
    with vcol1:
        st.image(
            render_intersection_canvas(sim_engine.adaptive, a_snap, size=560, title="AI ADAPTIVE + PRIORITY"),
            width="stretch",
        )
    with vcol2:
        st.image(
            render_intersection_canvas(sim_engine.fixed, f_snap, size=560, title="FIXED-TIMER BASELINE"),
            width="stretch",
        )

    # Live 4-way Signal Status Strip (Adaptive)
    st.markdown("#### Live 4-Way Signal Controller State (AI Adaptive)")
    scols = st.columns(4)
    for i, d in enumerate(DIRECTIONS):
        lstate = a_snap.lights[d]
        with scols[i]:
            st.markdown(
                f"""
                <div class="sig-card">
                  <div class="metric-label">{DIRECTION_LABELS[d]}</div>
                  {light_dot_html(lstate)}
                  <div style="font-weight:700;">{lstate}</div>
                  <div style="font-size:0.78rem;color:#94a3b8;">
                    Queue: {am.queue_by_dir[d]} &bull; Zone: {am.counts_in_zone[d]}<br>
                    Wait Age: {a_snap.wait_ages[d]:.1f}s
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.sim_running:
        time.sleep(0.35)
        st.rerun()


# ===========================================================================
# TAB 3: FIXED VS AI PERFORMANCE COMPARISON
# ===========================================================================
with tab_compare:
    st.markdown('<div class="section-tag">Measured from Identical Seeded Physics Simulation (Clearly Labeled Simulated)</div>', unsafe_allow_html=True)

    bc1, bc2 = st.columns([2, 1])
    with bc1:
        bench_scenario = st.selectbox(
            "Benchmark Scenario",
            list(SCENARIOS.keys()),
            index=list(SCENARIOS.keys()).index(st.session_state.sim_scenario),
            key="bench_scenario_select",
        )
    with bc2:
        st.write("")
        if st.button("⚡ Run Full 180s Paired Benchmark", type="primary", width="stretch"):
            bench_sim = DualTrafficSimulator(
                scenario_name=bench_scenario,
                seed=int(st.session_state.sim_seed),
                duration_s=180.0,
                config=sig_cfg,
            )
            with st.spinner("Running 180s paired physics simulation (Fixed vs AI Adaptive)..."):
                bench_sim.step(dt=0.2, steps=900)
            st.session_state.benchmark_result = {
                "scenario": bench_scenario,
                "metrics": bench_sim.get_comparison(),
                "history": pd.DataFrame(bench_sim.history),
            }

    if st.session_state.benchmark_result is not None:
        br = st.session_state.benchmark_result
        bm_a, bm_f = br["metrics"]["adaptive"], br["metrics"]["fixed"]
        hdf: pd.DataFrame = br["history"]
        st.caption(f"Results from **180s paired simulation** of *{br['scenario']}* (same random arrival stream, seed `{st.session_state.sim_seed}`).")
    else:
        bm_a, bm_f = am, fm
        hdf = pd.DataFrame(sim_engine.history)
        st.caption("Showing live metrics from the current simulation session. Click **Run Full 180s Paired Benchmark** above for a complete comparison.")

    def pct_diff(adaptive_val: float, fixed_val: float, lower_is_better: bool = True) -> tuple[str, bool]:
        if fixed_val <= 0.001:
            return "—", True
        delta = ((adaptive_val - fixed_val) / fixed_val) * 100.0
        good = delta <= 0 if lower_is_better else delta >= 0
        sign = "+" if delta > 0 else ""
        return f"{sign}{delta:.1f}% vs Fixed", good

    mcols = st.columns(5)
    d_wait, ok_wait = pct_diff(bm_a.avg_wait_time_s, bm_f.avg_wait_time_s, True)
    d_delay, ok_delay = pct_diff(bm_a.avg_delay_s, bm_f.avg_delay_s, True)
    d_q, ok_q = pct_diff(bm_a.avg_queue_length, bm_f.avg_queue_length, True)
    d_tp, ok_tp = pct_diff(bm_a.vehicles_cleared, bm_f.vehicles_cleared, False)
    mcols[0].markdown(metric_card("Avg Wait (AI / Fixed)", f"{bm_a.avg_wait_time_s:.1f}s / {bm_f.avg_wait_time_s:.1f}s", d_wait, ok_wait), unsafe_allow_html=True)
    mcols[1].markdown(metric_card("Avg Delay (AI / Fixed)", f"{bm_a.avg_delay_s:.1f}s / {bm_f.avg_delay_s:.1f}s", d_delay, ok_delay), unsafe_allow_html=True)
    mcols[2].markdown(metric_card("Avg Queue (AI / Fixed)", f"{bm_a.avg_queue_length:.2f} / {bm_f.avg_queue_length:.2f}", d_q, ok_q), unsafe_allow_html=True)
    mcols[3].markdown(metric_card("Vehicles Cleared", f"{bm_a.vehicles_cleared} / {bm_f.vehicles_cleared}", d_tp, ok_tp), unsafe_allow_html=True)
    em_text = (
        f"{bm_a.emergency_response_time_s:.1f}s / {bm_f.emergency_response_time_s:.1f}s"
        if bm_a.emergency_response_time_s is not None and bm_f.emergency_response_time_s is not None
        else "No ambulance yet"
    )
    mcols[4].markdown(metric_card("Amb Wait (AI / Fixed)", em_text, "Simulated ambulance"), unsafe_allow_html=True)

    # Summary Table
    comp_df = pd.DataFrame([
        {"Metric": "Avg Waiting Time (s)", "Fixed-Timer": bm_f.avg_wait_time_s, "AI Adaptive": bm_a.avg_wait_time_s},
        {"Metric": "Avg Vehicle Delay (s)", "Fixed-Timer": bm_f.avg_delay_s, "AI Adaptive": bm_a.avg_delay_s},
        {"Metric": "Avg Queue Length (veh/road)", "Fixed-Timer": bm_f.avg_queue_length, "AI Adaptive": bm_a.avg_queue_length},
        {"Metric": "Vehicles Cleared", "Fixed-Timer": float(bm_f.vehicles_cleared), "AI Adaptive": float(bm_a.vehicles_cleared)},
        {"Metric": "Throughput (veh/min)", "Fixed-Timer": bm_f.throughput_vpm, "AI Adaptive": bm_a.throughput_vpm},
        {"Metric": "Signal Utilization (%)", "Fixed-Timer": bm_f.signal_utilization_pct, "AI Adaptive": bm_a.signal_utilization_pct},
        {"Metric": "Safety Violations", "Fixed-Timer": float(bm_f.safety_violations), "AI Adaptive": float(bm_a.safety_violations)},
    ])
    st.dataframe(comp_df, width="stretch", hide_index=True)

    if not hdf.empty:
        ch1, ch2 = st.columns(2)
        with ch1:
            wait_melt = hdf.melt(
                id_vars="time_s",
                value_vars=["adaptive_avg_wait", "fixed_avg_wait"],
                var_name="Controller",
                value_name="Avg Wait (s)",
            )
            wait_melt["Controller"] = wait_melt["Controller"].map({
                "adaptive_avg_wait": "AI Adaptive",
                "fixed_avg_wait": "Fixed-Timer",
            })
            chart_w = (
                alt.Chart(wait_melt)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("time_s:Q", title="Simulation Time (s)"),
                    y=alt.Y("Avg Wait (s):Q", title="Average Wait Time (s)"),
                    color=alt.Color("Controller:N", scale=alt.Scale(range=["#34d399", "#94a3b8"])),
                    tooltip=["time_s", "Controller", "Avg Wait (s)"],
                )
                .properties(height=280, title="Average Waiting Time Over Time")
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(chart_w, width="stretch")

        with ch2:
            q_melt = hdf.melt(
                id_vars="time_s",
                value_vars=["adaptive_queue", "fixed_queue"],
                var_name="Controller",
                value_name="Avg Queue (veh/road)",
            )
            q_melt["Controller"] = q_melt["Controller"].map({
                "adaptive_queue": "AI Adaptive",
                "fixed_queue": "Fixed-Timer",
            })
            chart_q = (
                alt.Chart(q_melt)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("time_s:Q", title="Simulation Time (s)"),
                    y=alt.Y("Avg Queue (veh/road):Q", title="Avg Queue (veh/road)"),
                    color=alt.Color("Controller:N", scale=alt.Scale(range=["#38bdf8", "#f59e0b"])),
                    tooltip=["time_s", "Controller", "Avg Queue (veh/road)"],
                )
                .properties(height=280, title="Average Queue Length Over Time")
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(chart_q, width="stretch")


# ===========================================================================
# TAB 4: PIPELINE ANALYTICS (REAL CSV RESULTS FROM main.py)
# ===========================================================================
with tab_analytics:
    st.markdown('<div class="section-tag">Measured Full-Video Analysis &bull; results/final_traffic_summary.csv</div>', unsafe_allow_html=True)
    summary_path = RESULTS_DIR / "final_traffic_summary.csv"
    counts_path = RESULTS_DIR / "vehicle_counts.csv"

    if counts_path.exists() and summary_path.exists():
        df_counts = pd.read_csv(counts_path)
        df_summary = pd.read_csv(summary_path)
        total_row = df_summary[df_summary["Camera"] == "ALL CAMERAS"]
        if not total_row.empty:
            tr = total_row.iloc[0]
            ac1, ac2, ac3, ac4, ac5 = st.columns(5)
            ac1.markdown(metric_card("Total Unique Vehicles", str(int(tr["Total"]))), unsafe_allow_html=True)
            ac2.markdown(metric_card("Cars", str(int(tr["Cars"]))), unsafe_allow_html=True)
            ac3.markdown(metric_card("Motorcycles", str(int(tr["Motorcycles"]))), unsafe_allow_html=True)
            ac4.markdown(metric_card("Buses", str(int(tr["Buses"]))), unsafe_allow_html=True)
            ac5.markdown(metric_card("Trucks", str(int(tr["Trucks"]))), unsafe_allow_html=True)

        pcol1, pcol2 = st.columns(2)
        with pcol1:
            df_c = df_counts.copy()
            df_c["Total"] = df_c[["Cars", "Motorcycles", "Buses", "Trucks"]].sum(axis=1)
            chart_cam = (
                alt.Chart(df_c)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Camera:N", title="Camera"),
                    y=alt.Y("Total:Q", title="Unique Vehicles"),
                    color=alt.Color("Camera:N", legend=None, scale=alt.Scale(scheme="viridis")),
                    tooltip=["Camera", "Cars", "Motorcycles", "Buses", "Trucks", "Total"],
                )
                .properties(height=280, title="Unique Vehicle Count per Camera (Full Videos)")
            )
            st.altair_chart(chart_cam, width="stretch")

        with pcol2:
            df_melt = df_counts.melt(
                id_vars="Camera",
                value_vars=["Cars", "Motorcycles", "Buses", "Trucks"],
                var_name="Vehicle Type",
                value_name="Count",
            )
            chart_type = (
                alt.Chart(df_melt)
                .mark_bar()
                .encode(
                    x=alt.X("Camera:N"),
                    y=alt.Y("Count:Q"),
                    color=alt.Color("Vehicle Type:N", scale=alt.Scale(range=["#38bdf8", "#34d399", "#fbbf24", "#c084fc"])),
                    tooltip=["Camera", "Vehicle Type", "Count"],
                )
                .properties(height=280, title="Vehicle Class Breakdown per Camera")
            )
            st.altair_chart(chart_type, width="stretch")

        st.dataframe(df_summary, width="stretch", hide_index=True)
    else:
        st.warning("Run `main.py` to generate full-video CSV analytics first.")


# ===========================================================================
# TAB 5: ARCHITECTURE, ALGORITHM CALCULATOR & HACKATHON DEMO GUIDE
# ===========================================================================
with tab_arch:
    st.markdown("### Adaptive Signal Timing Algorithm")
    st.markdown(
        r"""
        For each approach $r \in \{\text{North, East, South, West}\}$ with detected vehicle count $n_r$:

        $$G_r = \text{clip}\!\left(G_{\text{base}} + k \cdot n_r,\; G_{\min},\; G_{\max}\right)$$

        - **Next-phase selection:** picks the road maximizing $n_r + w \cdot \frac{\text{wait\_age}_r}{10}$ (anti-starvation boost if `wait_age >= 90s`).
        - **Safe transitions (strict state machine):** `GREEN → YELLOW (3s) → ALL_RED (2s) → GREEN`. At most **one** approach may be non-RED at any instant.
        - **Emergency preemption:** when an ambulance is confirmed on road $r$, conflicting `GREEN` transitions safely through `YELLOW + ALL_RED`, holds road $r$ `GREEN` until cleared, records the exact activation latency, and remembers the ambulance ID so it never re-triggers.
        """
    )

    st.markdown("#### Interactive Signal Timing Calculator")
    cc1, cc2, cc3, cc4 = st.columns(4)
    calc_counts = {
        "North": cc1.number_input("Road A (North)", 0, 60, 15),
        "East": cc2.number_input("Road B (East)", 0, 60, 5),
        "South": cc3.number_input("Road C (South)", 0, 60, 2),
        "West": cc4.number_input("Road D (West)", 0, 60, 8),
    }
    calc_alloc = calculate_all_allocations(calc_counts, sig_cfg)
    calc_df = pd.DataFrame([
        {
            "Road": DIRECTION_LABELS[d],
            "Detected Vehicles": calc_counts[d],
            "Density": get_density_label(calc_counts[d]),
            "Fixed Timer (s)": sig_cfg.fixed_green_time,
            "AI Adaptive Green (s)": calc_alloc[d],
        }
        for d in DIRECTIONS
    ])
    st.dataframe(calc_df, width="stretch", hide_index=True)

    st.markdown("#### Export Optional SUMO Configuration")
    if st.button("Generate SUMO Starter Files (sumo_optional/)"):
        out = export_sumo_files(BASE_DIR / "sumo_optional", SCENARIOS[st.session_state.sim_scenario]["rates_vpm"])
        st.success(f"Exported `intersection.nod.xml`, `intersection.edg.xml`, and `intersection.rou.xml` to `{out}`.")

    st.markdown(
        """
        #### Hackathon Live Demo Script
        1. **Open `Live Traffic & Weather CV`:** point out the real videos (`cam1` daylight, `cam2` night grayscale, `cam3` dim/heavy, `cam4` foggy low-contrast). Toggle *Raw vs Enhanced* and *Synthetic Weather Stress Test* (`NIGHT`/`FOG`/`RAIN`).
        2. **Show Occlusion Handling:** point out ByteTrack IDs, sliding-window counts, and `[OCC]` badges on vehicles overlapping trucks/buses.
        3. **Show Adaptive Timing:** show how Road A/C receive longer green allocations than low-traffic Road D.
        4. **Switch to `4-Way Simulation & Emergency`:** press **Start** on Scenario D, watch vehicles stop safely at stop lines, clear yellow/all-red safely, and watch the simulated ambulance preempt its road with exact latency logged.
        5. **Switch to `Fixed vs AI Comparison`:** click **Run Full 180s Paired Benchmark** to show real, reproducible waiting-time, queue-length, delay, and throughput comparisons.
        6. **Switch to `Pipeline Analytics`:** show full 1,748-frame processed CSV totals from `main.py`.

        #### Honest Engineering Limitations
        - Standard COCO `yolov8n.pt` has no `ambulance` class; CV detection uses a multi-cue white/red/strobe/flicker tracker unless custom weights are placed at `models/ambulance_best.pt`.
        - Recorded sample videos (`cam1`–`cam4`) do not contain an ambulance; use the simulation's **Trigger Test Ambulance** button for live emergency-priority demonstrations.
        - `SUMO` is not installed on this machine; the dashboard uses a real physics-based microscopic Python simulation (`modules/simulation_engine.py`) and exports starter SUMO XML files if you install SUMO later.
        """
    )
