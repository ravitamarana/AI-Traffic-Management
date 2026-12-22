"""Feature 1: Adverse weather and night/low-light image enhancement.

Analyzes real frame statistics (mean luminance, contrast std, saturation,
Laplacian sharpness, and dark-channel haze estimate) to classify the current
lighting/weather condition and apply appropriate OpenCV enhancement before
YOLO inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class FrameCondition:
    condition: str          # "DAYLIGHT", "NIGHT", "FOG", "RAIN_LOW_CONTRAST"
    brightness: float
    contrast: float
    saturation: float
    sharpness: float
    haze_score: float
    enhancement_applied: str


def analyze_frame_condition(frame: np.ndarray) -> FrameCondition:
    """Measure lighting, contrast, color saturation, blur/haze metrics."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    brightness = float(gray.mean())
    contrast = float(gray.std())
    saturation = float(hsv[:, :, 1].mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Simple dark-channel estimate (higher values indicate haze/fog washout)
    min_channel = np.min(frame, axis=2)
    haze_score = float(np.percentile(min_channel, 90) / 255.0)

    if brightness < 72.0:
        condition = "NIGHT"
        enhancement = "Gamma Boost + CLAHE + Light Denoise"
    elif contrast < 36.0 and sharpness < 25.0:
        condition = "FOG"
        enhancement = "Dehaze Contrast Stretch + CLAHE + Unsharp Mask"
    elif brightness < 98.0 and sharpness >= 120.0:
        condition = "RAIN_LOW_CONTRAST"
        enhancement = "CLAHE + Mild Gamma + Edge Sharpening"
    elif haze_score > 0.78 and contrast < 45.0:
        condition = "FOG"
        enhancement = "Dehaze Contrast Stretch + CLAHE + Unsharp Mask"
    else:
        condition = "DAYLIGHT"
        enhancement = "Subtle Adaptive CLAHE"

    return FrameCondition(
        condition=condition,
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        sharpness=sharpness,
        haze_score=haze_score,
        enhancement_applied=enhancement,
    )


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Fast lookup-table gamma correction (>1 brightens shadows/night frames)."""
    inv_gamma = 1.0 / max(gamma, 0.1)
    lut = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, lut)


def apply_clahe_lab(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE on the L (lightness) channel to boost local contrast."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_contrast_stretch(image: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Percentile linear contrast stretch to recover foggy/washed-out frames."""
    out = np.empty_like(image)
    for ch in range(3):
        channel = image[:, :, ch].astype(np.float32)
        lo = float(np.percentile(channel, low_pct))
        hi = float(np.percentile(channel, high_pct))
        if hi - lo < 5.0:
            out[:, :, ch] = image[:, :, ch]
        else:
            stretched = (channel - lo) * (255.0 / (hi - lo))
            out[:, :, ch] = np.clip(stretched, 0, 255).astype(np.uint8)
    return out


def apply_unsharp_mask(image: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """Sharpen vehicle edges attenuated by fog or rain."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.6)
    return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)


def enhance_frame(
    frame: np.ndarray,
    mode: str = "AUTO",
) -> Tuple[np.ndarray, FrameCondition]:
    """Enhance frame according to detected or manually selected weather mode.

    Args:
        frame: BGR OpenCV frame.
        mode: One of "AUTO", "NONE", "DAYLIGHT", "NIGHT", "FOG", "RAIN_LOW_CONTRAST".

    Returns:
        Tuple of (enhanced_bgr_frame, FrameCondition).
    """
    info = analyze_frame_condition(frame)
    effective_mode = info.condition if mode == "AUTO" else mode.upper()

    if effective_mode == "NONE":
        info.enhancement_applied = "Disabled (Raw Frame)"
        return frame, info

    if effective_mode == "NIGHT":
        # Adaptive gamma proportional to how dark the frame actually is
        target_mean = 108.0
        gamma = float(np.clip(target_mean / max(info.brightness, 22.0), 1.35, 2.35))
        enhanced = apply_gamma(frame, gamma=gamma)
        enhanced = apply_clahe_lab(enhanced, clip_limit=3.0)
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 3, 3, 5, 11)
        info.enhancement_applied = f"Night Gamma({gamma:.2f}) + CLAHE(3.0) + Denoise"
        return enhanced, info

    if effective_mode == "FOG":
        enhanced = apply_contrast_stretch(frame, low_pct=1.5, high_pct=98.5)
        enhanced = apply_clahe_lab(enhanced, clip_limit=2.8)
        enhanced = apply_unsharp_mask(enhanced, strength=0.75)
        info.enhancement_applied = "Fog Stretch + CLAHE(2.8) + Unsharp(0.75)"
        return enhanced, info

    if effective_mode == "RAIN_LOW_CONTRAST":
        enhanced = apply_gamma(frame, gamma=1.18)
        enhanced = apply_clahe_lab(enhanced, clip_limit=2.4)
        enhanced = apply_unsharp_mask(enhanced, strength=0.45)
        info.enhancement_applied = "Rain Gamma(1.18) + CLAHE(2.4) + Sharpen"
        return enhanced, info

    # DAYLIGHT: mild adaptive CLAHE so shadows under bridges/trees stay readable
    enhanced = apply_clahe_lab(frame, clip_limit=1.4)
    info.enhancement_applied = "Daylight Adaptive CLAHE(1.4)"
    return enhanced, info


def simulate_weather_condition(
    frame: np.ndarray,
    weather: str,
    seed: int = 42,
) -> np.ndarray:
    """Apply deterministic synthetic weather/lighting augmentation for stress testing.

    Used strictly for evaluation/testing (e.g. verifying Feature 1 enhancement
    on daylight frames), never disguised as live weather footage.
    """
    weather = weather.upper()
    rng = np.random.default_rng(seed)

    if weather == "NIGHT":
        return np.clip(frame.astype(np.float32) * 0.34 - 8.0, 0, 255).astype(np.uint8)

    if weather == "FOG":
        haze = np.full_like(frame, 205, dtype=np.float32)
        blended = cv2.addWeighted(frame.astype(np.float32), 0.38, haze, 0.62, 0)
        return cv2.GaussianBlur(blended.astype(np.uint8), (5, 5), 1.4)

    if weather == "RAIN":
        out = np.clip(frame.astype(np.float32) * 0.78, 0, 255).astype(np.uint8)
        h, w = out.shape[:2]
        rain_layer = np.zeros((h, w), dtype=np.uint8)
        for _ in range(max(180, (h * w) // 1600)):
            x = int(rng.integers(0, w))
            y = int(rng.integers(0, h))
            length = int(rng.integers(10, 24))
            cv2.line(rain_layer, (x, y), (x - 4, min(h - 1, y + length)), 210, 1)
        rain_bgr = cv2.cvtColor(rain_layer, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(out, 0.92, rain_bgr, 0.38, 0)

    return frame.copy()
