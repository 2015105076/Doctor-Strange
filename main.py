import cv2
import os
import tempfile
from collections import deque
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(tempfile.gettempdir(), "matplotlib"),
)

import math
import mediapipe as mp
import time
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmark,
    HandLandmarksConnections,
)
from portal_effect import draw_hand_spell_circles, draw_portal
from rose_bloom_gesture import RoseBloomGesture

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"MediaPipe model not found: {MODEL_PATH}")

# 初始化新版 MediaPipe Tasks Hand Landmarker
base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH),
    delegate=python.BaseOptions.Delegate.CPU,
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)
hands = vision.HandLandmarker.create_from_options(options)
hand_connections = HandLandmarksConnections.HAND_CONNECTIONS

FINGERTIPS = [
    ("Thumb", HandLandmark.THUMB_TIP),
    ("Index", HandLandmark.INDEX_FINGER_TIP),
    ("Middle", HandLandmark.MIDDLE_FINGER_TIP),
    ("Ring", HandLandmark.RING_FINGER_TIP),
    ("Pinky", HandLandmark.PINKY_TIP),
]

FINGERTIP_COLORS = {
    "Thumb": (255, 128, 0),
    "Index": (0, 255, 0),
    "Middle": (255, 0, 255),
    "Ring": (0, 165, 255),
    "Pinky": (255, 255, 0),
}

ROSE_BLOOM_SECONDS = 3.5
PORTAL_DURATION_SECONDS = 5.0
PORTAL_MIN_RADIUS = 45
PORTAL_MAX_RADIUS = 220
PORTAL_MIN_POINTS = 20
PORTAL_MIN_ANGLE = math.radians(230)
PORTAL_MAX_RADIUS_VARIATION = 0.85

# 打开摄像头
cap = cv2.VideoCapture(0)

def get_distance(p1, p2):
    """计算两点之间距离"""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def get_center(points):
    """计算一组点的中心。"""
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )

def get_average_radius(points, center):
    """计算轨迹相对中心的平均半径。"""
    if not points:
        return 0
    return sum(get_distance(point, center) for point in points) / len(points)

def is_finger_extended(points, tip_id, pip_id):
    """根据指尖到手腕的距离判断手指是否伸出。"""
    wrist = points[HandLandmark.WRIST]
    tip_distance = get_distance(points[tip_id], wrist)
    pip_distance = get_distance(points[pip_id], wrist)
    return tip_distance > pip_distance * 1.08

def is_open_palm(points):
    """判断五只手指是否伸开。"""
    wrist = points[HandLandmark.WRIST]
    finger_checks = [
        (HandLandmark.THUMB_TIP, HandLandmark.THUMB_IP, 1.02),
        (HandLandmark.INDEX_FINGER_TIP, HandLandmark.INDEX_FINGER_PIP, 1.08),
        (HandLandmark.MIDDLE_FINGER_TIP, HandLandmark.MIDDLE_FINGER_PIP, 1.08),
        (HandLandmark.RING_FINGER_TIP, HandLandmark.RING_FINGER_PIP, 1.08),
        (HandLandmark.PINKY_TIP, HandLandmark.PINKY_PIP, 1.08),
    ]

    for tip_id, joint_id, scale in finger_checks:
        tip_distance = get_distance(points[tip_id], wrist)
        joint_distance = get_distance(points[joint_id], wrist)
        if tip_distance <= joint_distance * scale:
            return False

    palm_width = get_distance(
        points[HandLandmark.INDEX_FINGER_MCP],
        points[HandLandmark.PINKY_MCP],
    )
    thumb_index_gap = get_distance(
        points[HandLandmark.THUMB_TIP],
        points[HandLandmark.INDEX_FINGER_TIP],
    )
    ring_pinky_gap = get_distance(
        points[HandLandmark.RING_FINGER_TIP],
        points[HandLandmark.PINKY_TIP],
    )
    return thumb_index_gap > palm_width * 0.45 and ring_pinky_gap > palm_width * 0.18

def get_palm_spell_circle(points):
    """返回手掌中心和适合叠加法阵的直径。"""
    palm_points = [
        points[HandLandmark.WRIST],
        points[HandLandmark.INDEX_FINGER_MCP],
        points[HandLandmark.MIDDLE_FINGER_MCP],
        points[HandLandmark.RING_FINGER_MCP],
        points[HandLandmark.PINKY_MCP],
    ]
    center = (
        int(sum(point[0] for point in palm_points) / len(palm_points)),
        int(sum(point[1] for point in palm_points) / len(palm_points)),
    )
    palm_width = get_distance(
        points[HandLandmark.INDEX_FINGER_MCP],
        points[HandLandmark.PINKY_MCP],
    )
    palm_height = get_distance(points[HandLandmark.WRIST], points[HandLandmark.MIDDLE_FINGER_MCP])
    diameter = max(130, min(360, int(max(palm_width * 3.9, palm_height * 3.05))))
    return center, diameter

def is_portal_spell_pose(points):
    """右手食指和中指伸出，作为传送门施法姿势。"""
    index_extended = is_finger_extended(
        points,
        HandLandmark.INDEX_FINGER_TIP,
        HandLandmark.INDEX_FINGER_PIP,
    )
    middle_extended = is_finger_extended(
        points,
        HandLandmark.MIDDLE_FINGER_TIP,
        HandLandmark.MIDDLE_FINGER_PIP,
    )
    index_middle_distance = get_distance(
        points[HandLandmark.INDEX_FINGER_TIP],
        points[HandLandmark.MIDDLE_FINGER_TIP],
    )
    wrist_index_distance = get_distance(
        points[HandLandmark.WRIST],
        points[HandLandmark.INDEX_FINGER_TIP],
    )
    return (
        index_extended
        and middle_extended
        and index_middle_distance < wrist_index_distance * 0.65
    )

def detect_portal_circle(points):
    """更宽松地判断左手是否画出了传送门圆形轨迹。"""
    if len(points) < PORTAL_MIN_POINTS:
        return False, None

    center = get_center(points)
    distances = [get_distance(point, center) for point in points]
    radius = sum(distances) / len(distances)

    if radius < PORTAL_MIN_RADIUS or radius > PORTAL_MAX_RADIUS:
        return False, None

    radius_variation = max(abs(distance - radius) for distance in distances) / radius
    if radius_variation > PORTAL_MAX_RADIUS_VARIATION:
        return False, None

    angles = sorted(
        (math.atan2(point[1] - center[1], point[0] - center[0]) + math.tau) % math.tau
        for point in points
    )
    angle_gaps = [
        angles[index + 1] - angles[index]
        for index in range(len(angles) - 1)
    ]
    angle_gaps.append(angles[0] + math.tau - angles[-1])
    angle_coverage = math.tau - max(angle_gaps)

    if angle_coverage < PORTAL_MIN_ANGLE:
        return False, None

    return True, (int(center[0]), int(center[1]))

def draw_translucent_ellipse(frame, center, axes, angle, color, alpha):
    """在画面上绘制半透明花瓣。"""
    overlay = frame.copy()
    cv2.ellipse(overlay, center, axes, angle, 0, 360, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

def draw_rose(frame, center, progress):
    """绘制一朵随 progress 从 0 到 1 铺满窗口的绚丽玫瑰。"""
    bloom = max(0.0, min(progress, 1.0))
    h, w, _ = frame.shape
    cx, cy = center
    max_radius = int(math.hypot(w, h) * 0.55)

    glow = frame.copy()
    for radius_scale, color, alpha in [
        (1.05, (70, 0, 120), 0.18),
        (0.78, (180, 30, 220), 0.16),
        (0.52, (255, 80, 180), 0.14),
    ]:
        radius = max(1, int(max_radius * radius_scale * bloom))
        cv2.circle(glow, (cx, cy), radius, color, -1)
        cv2.addWeighted(glow, alpha, frame, 1 - alpha, 0, frame)

    petal_palette = [
        (35, 0, 190),
        (70, 25, 235),
        (115, 45, 255),
        (190, 70, 255),
        (255, 95, 205),
        (255, 135, 120),
        (80, 180, 255),
        (120, 80, 255),
    ]

    layers = [
        (18, 0.98, 0.30, 0.12),
        (16, 0.78, 0.28, 0.20),
        (14, 0.58, 0.24, 0.30),
        (12, 0.40, 0.19, 0.42),
        (10, 0.25, 0.14, 0.56),
    ]

    for layer_index, (count, distance_scale, width_scale, delay) in enumerate(layers):
        layer_progress = max(0.0, min((bloom - delay) / 0.72, 1.0))
        if layer_progress <= 0:
            continue

        for index in range(count):
            angle = (360 / count) * index + layer_index * 17 + bloom * 18
            radians = math.radians(angle)
            distance = max_radius * distance_scale * layer_progress
            petal_center = (
                int(cx + math.cos(radians) * distance * 0.52),
                int(cy + math.sin(radians) * distance * 0.36),
            )
            petal_axes = (
                max(8, int(max_radius * width_scale * layer_progress)),
                max(12, int(max_radius * (0.18 + distance_scale * 0.22) * layer_progress)),
            )
            color = petal_palette[(index + layer_index * 2) % len(petal_palette)]
            draw_translucent_ellipse(
                frame,
                petal_center,
                petal_axes,
                angle,
                color,
                0.60 + layer_index * 0.05,
            )

    swirl_points = []
    turns = 4.8
    for index in range(220):
        t = index / 219
        radius = max_radius * 0.34 * t * bloom
        angle = turns * math.tau * t + bloom * math.tau * 0.35
        swirl_points.append((
            int(cx + math.cos(angle) * radius),
            int(cy + math.sin(angle) * radius * 0.72),
        ))
    for previous, current in zip(swirl_points, swirl_points[1:]):
        cv2.line(frame, previous, current, (255, 205, 245), 3)

    spark_count = int(90 * bloom)
    for index in range(spark_count):
        angle = index * 2.399963 + bloom * math.tau
        radius = max_radius * (0.12 + 0.82 * ((index * 37) % 100) / 100) * bloom
        sx = int(cx + math.cos(angle) * radius)
        sy = int(cy + math.sin(angle) * radius * 0.72)
        color = petal_palette[index % len(petal_palette)]
        cv2.circle(frame, (sx, sy), 2 + (index % 3), color, -1)

    core_radius = max(10, int(max_radius * 0.075 * bloom))
    cv2.circle(frame, (cx, cy), core_radius, (70, 20, 190), -1)
    cv2.circle(frame, (cx, cy), max(6, int(core_radius * 0.52)), (255, 210, 250), -1)

rose_gesture = RoseBloomGesture()
portal_path = deque(maxlen=80)
rose_started_at = None
rose_center = None
portal_started_at = None
portal_center = None
portal_radius = 90

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 镜像画面，符合人眼交互习惯
        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        # BGR 转 RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # 手部检测
        results = hands.detect_for_video(
            mp_image,
            timestamp_ms=time.monotonic_ns() // 1_000_000,
        )

        index_points = []
        finger_points = []
        right_thumb_point = None
        right_index_point = None
        hands_by_label = {}

        if results.hand_landmarks:
            for hand_index, hand_landmarks in enumerate(results.hand_landmarks):
                points = [
                    (int(landmark.x * w), int(landmark.y * h))
                    for landmark in hand_landmarks
                ]
                handedness = "Hand"
                if results.handedness and hand_index < len(results.handedness):
                    handedness = results.handedness[hand_index][0].category_name
                hands_by_label[handedness] = points

                # 绘制手部骨架
                for connection in hand_connections:
                    start = points[connection.start]
                    end = points[connection.end]
                    cv2.line(frame, start, end, (0, 255, 255), 2)

                for point in points:
                    cv2.circle(frame, point, 3, (255, 255, 255), -1)

                # 识别并标注 5 个指尖；两只手最多就是 10 个手指头。
                for finger_name, landmark_id in FINGERTIPS:
                    fx, fy = points[landmark_id]
                    finger_points.append((fx, fy))
                    color = FINGERTIP_COLORS[finger_name]
                    cv2.circle(frame, (fx, fy), 10, color, -1)
                    cv2.putText(
                        frame,
                        f"{handedness} {finger_name}",
                        (fx + 8, fy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1
                    )

                    if landmark_id == HandLandmark.INDEX_FINGER_TIP:
                        index_points.append((fx, fy))

                if handedness == "Right":
                    right_thumb_point = points[HandLandmark.THUMB_TIP]
                    right_index_point = points[HandLandmark.INDEX_FINGER_TIP]

        cv2.putText(
            frame,
            f"Fingertips: {len(finger_points)} / 10",
            (30, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        now = time.monotonic()

        if right_thumb_point is not None and right_index_point is not None:
            cv2.line(frame, right_thumb_point, right_index_point, (0, 200, 255), 2)

        right_hand_points = hands_by_label.get("Right")
        left_hand_points = hands_by_label.get("Left")
        open_palm_hands = [
            points
            for points in (right_hand_points, left_hand_points)
            if points is not None and is_open_palm(points)
        ]
        portal_spell_active = (
            right_hand_points is not None
            and not is_open_palm(right_hand_points)
            and is_portal_spell_pose(right_hand_points)
        )

        if portal_spell_active and left_hand_points is not None:
            left_index_point = left_hand_points[HandLandmark.INDEX_FINGER_TIP]
            portal_path.append(left_index_point)
            cv2.circle(frame, left_index_point, 12, (0, 165, 255), 2)

            for previous, current in zip(portal_path, list(portal_path)[1:]):
                cv2.line(frame, previous, current, (0, 165, 255), 3)

            portal_circle_detected, detected_center = detect_portal_circle(list(portal_path))
            if portal_circle_detected:
                portal_started_at = now
                portal_center = detected_center
                portal_radius = max(
                    PORTAL_MIN_RADIUS,
                    int(get_average_radius(list(portal_path), detected_center) * 1.18),
                )
                portal_path.clear()
        else:
            portal_path.clear()

        for hand_points in open_palm_hands:
            palm_center, spell_diameter = get_palm_spell_circle(hand_points)
            draw_hand_spell_circles(
                frame,
                palm_center,
                spell_diameter,
                now,
            )

        rose_result = rose_gesture.update(
            now=now,
            frame_size=(w, h),
            index_points=index_points,
            right_thumb_point=right_thumb_point,
            right_index_point=right_index_point,
        )

        for path in rose_result.single_index_paths:
            for previous, current in zip(path, path[1:]):
                cv2.line(frame, previous, current, (0, 255, 180), 2)

        for path in rose_result.circle_paths:
            for previous, current in zip(path, path[1:]):
                cv2.line(frame, previous, current, (180, 105, 255), 2)

        if rose_result.drawing_active and len(index_points) == 2:
            p1, p2 = index_points[0], index_points[1]
            cv2.line(frame, p1, p2, (255, 0, 0), 3)

        if rose_result.current_distance is not None:
            cv2.putText(
                frame,
                f"Index distance: {rose_result.current_distance:.0f}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        if rose_result.rose_started:
            rose_started_at = now
            rose_center = rose_result.rose_center

        gesture_text = (
            "Open palm spell circles active"
            if open_palm_hands
            else
            "Portal spell: draw a circle with left index finger"
            if portal_spell_active and not rose_result.drawing_active
            else rose_result.text
        )

        cv2.putText(
            frame,
            gesture_text,
            (30, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (180, 105, 255),
            2
        )

        if rose_started_at is not None and rose_center is not None:
            rose_progress = (time.monotonic() - rose_started_at) / ROSE_BLOOM_SECONDS
            if rose_progress <= 1.35:
                draw_rose(frame, rose_center, rose_progress)
            else:
                rose_started_at = None
                rose_center = None

        if portal_started_at is not None and portal_center is not None:
            portal_elapsed = time.monotonic() - portal_started_at
            portal_progress = min(portal_elapsed / 1.0, 1.0)
            if portal_elapsed <= PORTAL_DURATION_SECONDS:
                draw_portal(
                    frame,
                    portal_center,
                    portal_radius,
                    portal_progress,
                    portal_elapsed,
                )
            else:
                portal_started_at = None
                portal_center = None

        cv2.imshow("MediaPipe Finger Rose Demo", frame)

        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    hands.close()
    cap.release()
    cv2.destroyAllWindows()
