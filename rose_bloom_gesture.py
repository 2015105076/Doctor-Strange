import math
from collections import deque
from dataclasses import dataclass

from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark


INDEX_MERGE_DISTANCE = 45
INDEX_SEPARATE_DISTANCE = 95
PINCH_DISTANCE = 40
PINCH_RELEASE_DISTANCE = 70
PINCH_HOLD_SECONDS = 2.0
CIRCLE_MIN_POINTS = 36
CIRCLE_MIN_RADIUS = 28
CIRCLE_MAX_RADIUS = 220
CIRCLE_MIN_ANGLE = math.radians(300)
CIRCLE_MAX_RADIUS_VARIATION = 0.45
GESTURE_TIMEOUT_SECONDS = 5.0


@dataclass
class RoseGestureResult:
    text: str
    rose_started: bool
    rose_center: tuple[int, int] | None
    single_index_paths: list[list[tuple[int, int]]]
    circle_paths: list[list[tuple[int, int]]]
    current_distance: float | None
    drawing_active: bool
    state: str


def get_distance(p1, p2):
    """Return the distance between two screen points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_center(points):
    """Return the center point for a path."""
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def detect_circle(points):
    """Detect whether a fingertip path has traced a near-complete circle."""
    if len(points) < CIRCLE_MIN_POINTS:
        return False, None

    center = get_center(points)
    distances = [get_distance(point, center) for point in points]
    radius = sum(distances) / len(distances)

    if radius < CIRCLE_MIN_RADIUS or radius > CIRCLE_MAX_RADIUS:
        return False, None

    radius_variation = max(abs(distance - radius) for distance in distances) / radius
    if radius_variation > CIRCLE_MAX_RADIUS_VARIATION:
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

    if angle_coverage < CIRCLE_MIN_ANGLE:
        return False, None

    return True, (int(center[0]), int(center[1]))


class RoseBloomGesture:
    """State machine for waking the blooming rose effect."""

    def __init__(self):
        self.state = "waiting_merge"
        self.gesture_started_at = 0.0
        self.single_index_paths = [deque(maxlen=90), deque(maxlen=90)]
        self.circle_paths = [deque(maxlen=90), deque(maxlen=90)]
        self.drawing_active = False
        self.pinch_started_at = None
        self.pinch_ready = False

    def reset_paths(self):
        for path in self.single_index_paths + self.circle_paths:
            path.clear()

    def _snapshot(self, text, rose_started=False, rose_center=None, current_distance=None):
        return RoseGestureResult(
            text=text,
            rose_started=rose_started,
            rose_center=rose_center,
            single_index_paths=[list(path) for path in self.single_index_paths],
            circle_paths=[list(path) for path in self.circle_paths],
            current_distance=current_distance,
            drawing_active=self.drawing_active,
            state=self.state,
        )

    def update(self, *, now, frame_size, index_points, right_thumb_point, right_index_point):
        """Advance the rose wake gesture state with the latest hand points."""
        width, height = frame_size
        pinch_text = "Pinch right thumb + index for 2s to start"
        current_distance = None

        if right_thumb_point is not None and right_index_point is not None:
            pinch_distance = get_distance(right_thumb_point, right_index_point)

            if not self.drawing_active:
                if pinch_distance <= PINCH_DISTANCE:
                    if self.pinch_started_at is None:
                        self.pinch_started_at = now
                    held_seconds = now - self.pinch_started_at
                    if held_seconds >= PINCH_HOLD_SECONDS:
                        self.pinch_ready = True
                        pinch_text = "Release pinch to wake rose gesture"
                    else:
                        pinch_text = f"Hold pinch: {held_seconds:.1f}s / {PINCH_HOLD_SECONDS:.0f}s"
                elif self.pinch_ready and pinch_distance >= PINCH_RELEASE_DISTANCE:
                    self.drawing_active = True
                    self.pinch_started_at = None
                    self.pinch_ready = False
                    self.state = "waiting_merge"
                    self.reset_paths()
                    pinch_text = "Rose gesture awake"
                elif not self.pinch_ready:
                    self.pinch_started_at = None
            else:
                self.pinch_started_at = None
                self.pinch_ready = False
                pinch_text = "Drawing active: draw a circle with one index finger"
        elif not self.drawing_active:
            self.pinch_started_at = None
            self.pinch_ready = False

        if self.drawing_active:
            for path_index, path in enumerate(self.single_index_paths):
                if path_index < len(index_points):
                    path.append(index_points[path_index])
                else:
                    path.clear()
        else:
            self.reset_paths()
            self.state = "waiting_merge"

        if self.drawing_active:
            for path in self.single_index_paths:
                single_circle_detected, _ = detect_circle(list(path))
                if single_circle_detected:
                    rose_center = (width // 2, height // 2)
                    self.drawing_active = False
                    self.state = "waiting_merge"
                    self.reset_paths()
                    return self._snapshot(
                        "Rose bloom awakened",
                        rose_started=True,
                        rose_center=rose_center,
                    )

        if self.drawing_active and len(index_points) == 2:
            p1, p2 = index_points[0], index_points[1]
            current_distance = get_distance(p1, p2)

            if self.state == "waiting_merge":
                if current_distance <= INDEX_MERGE_DISTANCE:
                    self.state = "merged"
                    self.gesture_started_at = now
                    for path in self.circle_paths:
                        path.clear()

            elif self.state == "merged":
                if current_distance >= INDEX_SEPARATE_DISTANCE:
                    self.state = "drawing_circle"
                    self.gesture_started_at = now
                    for path in self.circle_paths:
                        path.clear()
                    self.circle_paths[0].append(p1)
                    self.circle_paths[1].append(p2)
                elif now - self.gesture_started_at > GESTURE_TIMEOUT_SECONDS:
                    self.state = "waiting_merge"

            elif self.state == "drawing_circle":
                if now - self.gesture_started_at > GESTURE_TIMEOUT_SECONDS:
                    self.state = "waiting_merge"
                    for path in self.circle_paths:
                        path.clear()
                else:
                    self.circle_paths[0].append(p1)
                    self.circle_paths[1].append(p2)

                    combined_path = list(self.circle_paths[0]) + list(self.circle_paths[1])
                    circle_detected, _ = detect_circle(combined_path)

                    if circle_detected:
                        rose_center = (width // 2, height // 2)
                        self.drawing_active = False
                        self.state = "waiting_merge"
                        self.reset_paths()
                        return self._snapshot(
                            "Rose bloom awakened",
                            rose_started=True,
                            rose_center=rose_center,
                            current_distance=current_distance,
                        )
        elif (
            self.drawing_active
            and self.state != "waiting_merge"
            and now - self.gesture_started_at > GESTURE_TIMEOUT_SECONDS
        ):
            self.state = "waiting_merge"
            for path in self.circle_paths:
                path.clear()

        if not self.drawing_active:
            text = pinch_text
        elif self.state == "waiting_merge":
            text = "Drawing active: draw a circle with one index finger"
        elif self.state == "merged":
            text = "Rose gesture: separate or draw a circle"
        else:
            text = "Rose gesture: drawing circle..."

        return self._snapshot(text, current_distance=current_distance)
