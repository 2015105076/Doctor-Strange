import math
from pathlib import Path

import cv2
import numpy as np


ASSET_DIR = Path(__file__).resolve().parent / "Doctor-Strange-Filter-main" / "Models"
INNER_PORTAL_PATH = ASSET_DIR / "inner_circles" / "orange.png"
OUTER_PORTAL_PATH = ASSET_DIR / "outer_circles" / "orange.png"
_PORTAL_ASSETS = None


def draw_translucent_circle(frame, center, radius, color, alpha):
    overlay = frame.copy()
    cv2.circle(overlay, center, radius, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def load_portal_assets():
    """Load the migrated Doctor-Strange-Filter PNG overlays once."""
    global _PORTAL_ASSETS
    if _PORTAL_ASSETS is not None:
        return _PORTAL_ASSETS

    inner = cv2.imread(str(INNER_PORTAL_PATH), cv2.IMREAD_UNCHANGED)
    outer = cv2.imread(str(OUTER_PORTAL_PATH), cv2.IMREAD_UNCHANGED)
    if inner is None or outer is None or inner.shape[-1] != 4 or outer.shape[-1] != 4:
        _PORTAL_ASSETS = None
    else:
        _PORTAL_ASSETS = (inner, outer)
    return _PORTAL_ASSETS


def rotate_rgba(image, degrees):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def overlay_rgba_center(frame, overlay, center, diameter, opacity=1.0):
    if diameter <= 0:
        return

    overlay = cv2.resize(overlay, (diameter, diameter), interpolation=cv2.INTER_LINEAR)
    cx, cy = center
    x1 = int(cx - diameter / 2)
    y1 = int(cy - diameter / 2)
    x2 = x1 + diameter
    y2 = y1 + diameter

    frame_h, frame_w = frame.shape[:2]
    crop_x1 = max(0, x1)
    crop_y1 = max(0, y1)
    crop_x2 = min(frame_w, x2)
    crop_y2 = min(frame_h, y2)
    if crop_x1 >= crop_x2 or crop_y1 >= crop_y2:
        return

    overlay_x1 = crop_x1 - x1
    overlay_y1 = crop_y1 - y1
    overlay_x2 = overlay_x1 + (crop_x2 - crop_x1)
    overlay_y2 = overlay_y1 + (crop_y2 - crop_y1)
    overlay_crop = overlay[overlay_y1:overlay_y2, overlay_x1:overlay_x2]

    color = overlay_crop[:, :, :3].astype(np.float32)
    alpha = overlay_crop[:, :, 3:4].astype(np.float32) / 255.0
    alpha *= opacity

    roi = frame[crop_y1:crop_y2, crop_x1:crop_x2].astype(np.float32)
    blended = roi * (1.0 - alpha) + color * alpha
    frame[crop_y1:crop_y2, crop_x1:crop_x2] = blended.astype(np.uint8)


def draw_migrated_portal_overlays(frame, center, portal_radius, elapsed_seconds, bloom):
    assets = load_portal_assets()
    if assets is None:
        return False

    inner, outer = assets
    diameter = max(80, int(portal_radius * 2.58 * bloom))
    outer_degrees = (elapsed_seconds * 118) % 360
    inner_degrees = (-elapsed_seconds * 82) % 360
    rotated_outer = rotate_rgba(outer, outer_degrees)
    rotated_inner = rotate_rgba(inner, inner_degrees)

    overlay_rgba_center(frame, rotated_outer, center, diameter, opacity=0.95)
    overlay_rgba_center(frame, rotated_inner, center, diameter, opacity=0.88)
    return True


def draw_hand_spell_circles(frame, center, diameter, elapsed_seconds, opacity=1.0):
    """Draw rotating Doctor Strange spell circles on an open palm."""
    assets = load_portal_assets()
    if assets is None:
        return False

    inner, outer = assets
    diameter = max(110, int(diameter * 1.22))
    outer_degrees = (elapsed_seconds * 110) % 360
    inner_degrees = (-elapsed_seconds * 155) % 360

    rotated_outer = rotate_rgba(outer, outer_degrees)
    rotated_inner = rotate_rgba(inner, inner_degrees)

    glow = frame.copy()
    cv2.circle(glow, center, int(diameter * 0.55), (0, 130, 255), -1)
    cv2.addWeighted(glow, 0.22, frame, 0.78, 0, frame)
    cv2.circle(frame, center, int(diameter * 0.50), (0, 220, 255), max(2, diameter // 42))

    overlay_rgba_center(frame, rotated_outer, center, diameter, opacity=opacity)
    overlay_rgba_center(frame, rotated_inner, center, int(diameter * 0.90), opacity=opacity)
    return True


def draw_strike_sparks(frame, center, portal_radius, elapsed_seconds, bloom):
    """Draw molten iron flower sparks around the portal."""
    cx, cy = center
    spark_palette = [
        (0, 105, 255),
        (0, 165, 255),
        (30, 220, 255),
        (130, 245, 255),
        (230, 255, 255),
    ]

    for burst_index in range(5):
        burst_phase = (elapsed_seconds * (0.55 + burst_index * 0.08) + burst_index * 0.19) % 1.0
        burst_angle = -math.pi * 0.95 + burst_index * math.pi * 0.48 + elapsed_seconds * 0.34
        burst_origin = (
            int(cx + math.cos(burst_angle) * portal_radius * 0.94),
            int(cy + math.sin(burst_angle) * portal_radius * 0.94),
        )

        for spark_index in range(34):
            seed = burst_index * 97 + spark_index * 53
            spread = ((seed * 37) % 100) / 100 - 0.5
            speed = 0.62 + ((seed * 19) % 100) / 100 * 0.76
            life = (burst_phase + ((seed * 11) % 100) / 100) % 1.0
            fade = max(0.0, 1.0 - life)
            angle = burst_angle + spread * 1.35 + math.sin(elapsed_seconds * 3.0 + seed) * 0.06
            travel = portal_radius * speed * life * bloom
            gravity = portal_radius * 0.48 * life * life
            wobble = math.sin(life * math.tau * 2.0 + seed) * portal_radius * 0.035

            sx = int(burst_origin[0] + math.cos(angle) * travel + math.cos(angle + math.pi / 2) * wobble)
            sy = int(burst_origin[1] + math.sin(angle) * travel + gravity)
            tx = int(burst_origin[0] + math.cos(angle) * max(0, travel - portal_radius * 0.16 * fade))
            ty = int(burst_origin[1] + math.sin(angle) * max(0, travel - portal_radius * 0.16 * fade) + gravity * 0.76)

            color = spark_palette[seed % len(spark_palette)]
            thickness = max(1, int(1 + 3 * fade))
            cv2.line(frame, (tx, ty), (sx, sy), color, thickness)
            cv2.circle(frame, (sx, sy), max(1, int(1 + 3 * fade)), color, -1)

    for index in range(130):
        seed = index * 41
        angle = index * 2.399963 + elapsed_seconds * (1.4 + (index % 6) * 0.12)
        drift = (elapsed_seconds * (0.28 + (index % 5) * 0.035) + ((seed * 7) % 100) / 100) % 1.0
        distance = portal_radius * (0.56 + 1.04 * drift) * bloom
        fall = portal_radius * 0.34 * drift * drift
        sx = int(cx + math.cos(angle) * distance)
        sy = int(cy + math.sin(angle) * distance * 0.72 + fall)
        color = spark_palette[(index + int(elapsed_seconds * 12)) % len(spark_palette)]
        size = 1 + (index % 3)

        if index % 4 == 0:
            tail = portal_radius * 0.10 * (1.0 - drift)
            tx = int(sx - math.cos(angle) * tail)
            ty = int(sy - math.sin(angle) * tail * 0.72)
            cv2.line(frame, (tx, ty), (sx, sy), color, 1)
        cv2.circle(frame, (sx, sy), size, color, -1)


def draw_smoke_vortex(frame, center, portal_radius, elapsed_seconds, bloom):
    """Draw pale smoke around the fiery portal ring."""
    cx, cy = center
    smoke = frame.copy()
    for index in range(120):
        angle = index * 0.41 + elapsed_seconds * 0.22
        ring = 1.1 + 0.62 * ((index * 29) % 100) / 100
        wave = math.sin(elapsed_seconds * 1.6 + index * 0.37) * 0.09
        distance = portal_radius * (ring + wave) * bloom
        sx = int(cx + math.cos(angle) * distance)
        sy = int(cy + math.sin(angle) * distance * 0.82)
        axes = (
            max(8, int(portal_radius * (0.10 + ((index * 13) % 100) / 650))),
            max(5, int(portal_radius * (0.025 + ((index * 7) % 100) / 2200))),
        )
        color_level = 138 + (index * 19) % 92
        color = (color_level, color_level, color_level)
        cv2.ellipse(
            smoke,
            (sx, sy),
            axes,
            math.degrees(angle) + 18,
            0,
            360,
            color,
            -1,
        )
    cv2.addWeighted(smoke, 0.22, frame, 0.78, 0, frame)


def draw_fiery_ring(frame, center, portal_radius, elapsed_seconds, bloom):
    """Draw a thick orange-gold portal ring while keeping the center open."""
    cx, cy = center
    ring_palette = [
        (0, 70, 210),
        (0, 115, 255),
        (0, 175, 255),
        (30, 225, 255),
        (150, 250, 255),
        (245, 255, 255),
    ]

    for layer_index, ring_scale in enumerate([1.14, 1.06, 0.98, 0.90]):
        ring_radius = int(portal_radius * ring_scale)
        thickness = max(2, int(portal_radius * (0.13 - layer_index * 0.018)))
        offset = elapsed_seconds * (165 + layer_index * 48)
        for arc_index in range(46):
            jitter = math.sin(elapsed_seconds * 4.0 + arc_index * 0.9 + layer_index) * 5
            start = (arc_index * 360 / 46 + offset + jitter) % 360
            end = start + 12 + layer_index * 3
            color = ring_palette[(arc_index + layer_index * 2) % len(ring_palette)]
            cv2.ellipse(
                frame,
                center,
                (ring_radius, int(ring_radius * 0.92)),
                0,
                start,
                end,
                color,
                thickness,
            )

    for index in range(170):
        angle = index * 0.253 + elapsed_seconds * (3.1 + (index % 7) * 0.09)
        ring_noise = math.sin(index * 1.7 + elapsed_seconds * 8.0) * 0.045
        distance = portal_radius * (1.0 + ring_noise + (((index * 31) % 100) / 100 - 0.5) * 0.12)
        sx = int(cx + math.cos(angle) * distance)
        sy = int(cy + math.sin(angle) * distance * 0.92)
        length = portal_radius * (0.10 + ((index * 17) % 100) / 900)
        tx = int(cx + math.cos(angle - 0.18) * (distance - length))
        ty = int(cy + math.sin(angle - 0.18) * (distance - length) * 0.92)
        color = ring_palette[index % len(ring_palette)]
        cv2.line(frame, (tx, ty), (sx, sy), color, 1 + index % 3)


def brighten_portal_window(frame, center, portal_radius, bloom):
    """Keep the portal center open, with only a subtle warm window tint."""
    overlay = frame.copy()
    cv2.circle(overlay, center, int(portal_radius * 0.72), (20, 45, 70), -1)
    cv2.addWeighted(overlay, 0.10 * bloom, frame, 1 - 0.10 * bloom, 0, frame)
    cv2.circle(frame, center, int(portal_radius * 0.74), (0, 190, 255), 2)


def draw_portal(frame, center, radius, progress, elapsed_seconds):
    """Draw a Doctor Strange-style portal effect."""
    bloom = max(0.0, min(progress, 1.0))
    cx, cy = center
    portal_radius = max(35, int(radius * (0.35 + 0.85 * bloom)))

    draw_smoke_vortex(frame, center, portal_radius, elapsed_seconds, bloom)
    draw_translucent_circle(frame, center, int(portal_radius * 1.30), (0, 120, 255), 0.09)
    brighten_portal_window(frame, center, portal_radius, bloom)
    used_migrated_assets = draw_migrated_portal_overlays(
        frame,
        center,
        portal_radius,
        elapsed_seconds,
        bloom,
    )
    if not used_migrated_assets:
        draw_fiery_ring(frame, center, portal_radius, elapsed_seconds, bloom)

    draw_strike_sparks(frame, center, portal_radius, elapsed_seconds, bloom)

    cv2.circle(frame, center, int(portal_radius * 0.84), (0, 235, 255), max(2, int(portal_radius * 0.018)))
    cv2.circle(frame, center, int(portal_radius * 1.18), (0, 95, 255), max(2, int(portal_radius * 0.014)))
