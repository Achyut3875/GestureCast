"""
Video-to-Holistic Landmark Extractor for GestureCast.

Reads .mp4 / .mov / .webm sign videos with OpenCV + MediaPipe, uniformly
samples/resamples them to `seq_len=30` frames, and extracts the exact same
159-float feature vector per frame as `buildHolisticFrameVector` in
`src/utils/apiClassifier.ts`:
  - Left Hand  0..20 (x, y, z) -> indices 0..62
  - Right Hand 0..20 (x, y, z) -> indices 63..125
  - Upper-body Pose [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] -> indices 126..158
  - Unmirrored anatomical wrist matching against pose[15] (left) / pose[16] (right)
  - Missing landmarks = 0.0
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

SEQ_LEN = 30
NUM_FEATURES = 159
POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}

BASE_DIR = Path(__file__).resolve().parent
MP_CACHE_DIR = BASE_DIR / "models" / ".mp_cache"
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def _safe_coord(val: Any) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _write_hand(frame_vec: np.ndarray, offset: int, hand_pts: list[tuple[float, float, float]] | None) -> None:
    if not hand_pts or len(hand_pts) < 21:
        return
    for i in range(21):
        x, y, z = hand_pts[i]
        frame_vec[offset + i * 3] = _safe_coord(x)
        frame_vec[offset + i * 3 + 1] = _safe_coord(y)
        frame_vec[offset + i * 3 + 2] = _safe_coord(z)


def build_frame_vector(
    hands: list[list[tuple[float, float, float]]],
    handedness_labels: list[str],
    pose_pts: list[tuple[float, float, float]] | None,
) -> np.ndarray:
    """
    Exact Python mirror of `buildHolisticFrameVector` in `src/utils/apiClassifier.ts`.
    Matches detected hands to anatomical Pose wrists pose[15] (left) / pose[16] (right)
    first on unmirrored video frames, with inverted selfie-mode handedness fallback.
    """
    vec = np.zeros(NUM_FEATURES, dtype=np.float32)

    left_hand: list[tuple[float, float, float]] | None = None
    right_hand: list[tuple[float, float, float]] | None = None
    has_pose_wrists = bool(pose_pts and len(pose_pts) > 16)

    if len(hands) == 1 and len(hands[0]) >= 21:
        if has_pose_wrists and pose_pts is not None:
            wx, wy, _ = hands[0][0]
            d_left = math.hypot(wx - pose_pts[15][0], wy - pose_pts[15][1])
            d_right = math.hypot(wx - pose_pts[16][0], wy - pose_pts[16][1])
            if d_left <= d_right:
                left_hand = hands[0]
            else:
                right_hand = hands[0]
        else:
            label = (handedness_labels[0] if handedness_labels else "").lower()
            if label == "left":
                right_hand = hands[0]
            elif label == "right":
                left_hand = hands[0]
            else:
                right_hand = hands[0]

    elif len(hands) >= 2 and len(hands[0]) >= 21 and len(hands[1]) >= 21:
        if has_pose_wrists and pose_pts is not None:
            d0_l = math.hypot(hands[0][0][0] - pose_pts[15][0], hands[0][0][1] - pose_pts[15][1])
            d0_r = math.hypot(hands[0][0][0] - pose_pts[16][0], hands[0][0][1] - pose_pts[16][1])
            d1_l = math.hypot(hands[1][0][0] - pose_pts[15][0], hands[1][0][1] - pose_pts[15][1])
            d1_r = math.hypot(hands[1][0][0] - pose_pts[16][0], hands[1][0][1] - pose_pts[16][1])
            if d0_l + d1_r <= d1_l + d0_r:
                left_hand, right_hand = hands[0], hands[1]
            else:
                left_hand, right_hand = hands[1], hands[0]
        else:
            lower = [h.lower() for h in handedness_labels]
            l_idx = lower.index("right") if "right" in lower else -1
            r_idx = lower.index("left") if "left" in lower else -1
            if l_idx != -1 and r_idx != -1 and l_idx != r_idx:
                left_hand, right_hand = hands[l_idx], hands[r_idx]
            elif hands[0][0][0] >= hands[1][0][0]:
                left_hand, right_hand = hands[0], hands[1]
            else:
                left_hand, right_hand = hands[1], hands[0]

    _write_hand(vec, 0, left_hand)
    _write_hand(vec, 63, right_hand)

    if pose_pts and len(pose_pts) > 20:
        for i, idx in enumerate(POSE_INDICES):
            px, py, pz = pose_pts[idx]
            base = 126 + i * 3
            vec[base] = _safe_coord(px)
            vec[base + 1] = _safe_coord(py)
            vec[base + 2] = _clamp(_safe_coord(pz), -1.5, 1.5)

    return vec


def _sample_video_frames_rgb(video_path: Path, seq_len: int = SEQ_LEN) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path.name}")

    raw_frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            # Downscale very large videos (>640px wide) to keep cloud CPU extraction fast
            h, w = bgr.shape[:2]
            if w > 640:
                new_h = max(1, int(round(h * (640.0 / w))))
                bgr = cv2.resize(bgr, (640, new_h), interpolation=cv2.INTER_AREA)
            raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    if not raw_frames:
        raise ValueError(f"Video contains no readable frames: {video_path.name}")

    indices = np.linspace(0, len(raw_frames) - 1, seq_len).astype(int)
    return [raw_frames[int(i)] for i in indices]


def _extract_with_solutions(rgb_frames: list[np.ndarray], seq_len: int) -> np.ndarray:
    import mediapipe as mp

    seq = np.zeros((seq_len, NUM_FEATURES), dtype=np.float32)

    with (
        mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hands_model,
        mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose_model,
    ):
        for t, rgb in enumerate(rgb_frames[:seq_len]):
            hand_res = hands_model.process(rgb)
            pose_res = pose_model.process(rgb)

            hands_list: list[list[tuple[float, float, float]]] = []
            labels: list[str] = []
            if hand_res.multi_hand_landmarks:
                for idx, h_lm in enumerate(hand_res.multi_hand_landmarks):
                    hands_list.append([(lm.x, lm.y, lm.z) for lm in h_lm.landmark])
                    lbl = ""
                    if hand_res.multi_handedness and idx < len(hand_res.multi_handedness):
                        cats = hand_res.multi_handedness[idx].classification
                        if cats:
                            lbl = cats[0].label or ""
                    labels.append(lbl)

            pose_pts: list[tuple[float, float, float]] | None = None
            if pose_res.pose_landmarks:
                pose_pts = [(lm.x, lm.y, lm.z) for lm in pose_res.pose_landmarks.landmark]

            seq[t] = build_frame_vector(hands_list, labels, pose_pts)

    return seq


def _ensure_task_asset(url: str, filename: str) -> Path:
    MP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = MP_CACHE_DIR / filename
    if not target.exists():
        urllib.request.urlretrieve(url, target)
    return target


def _extract_with_tasks(rgb_frames: list[np.ndarray], seq_len: int) -> np.ndarray:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    hand_model_path = _ensure_task_asset(HAND_TASK_URL, "hand_landmarker.task")
    pose_model_path = _ensure_task_asset(POSE_TASK_URL, "pose_landmarker_lite.task")

    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )

    seq = np.zeros((seq_len, NUM_FEATURES), dtype=np.float32)

    with (
        vision.HandLandmarker.create_from_options(hand_opts) as hand_lm,
        vision.PoseLandmarker.create_from_options(pose_opts) as pose_lm,
    ):
        for t, rgb in enumerate(rgb_frames[:seq_len]):
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_res = hand_lm.detect(mp_img)
            pose_res = pose_lm.detect(mp_img)

            hands_list: list[list[tuple[float, float, float]]] = []
            labels: list[str] = []
            for idx, h_pts in enumerate(hand_res.hand_landmarks or []):
                hands_list.append([(p.x, p.y, p.z) for p in h_pts])
                lbl = ""
                if hand_res.handedness and idx < len(hand_res.handedness) and hand_res.handedness[idx]:
                    lbl = hand_res.handedness[idx][0].category_name or ""
                labels.append(lbl)

            pose_pts: list[tuple[float, float, float]] | None = None
            if pose_res.pose_landmarks and len(pose_res.pose_landmarks) > 0:
                pose_pts = [(p.x, p.y, p.z) for p in pose_res.pose_landmarks[0]]

            seq[t] = build_frame_vector(hands_list, labels, pose_pts)

    return seq


def extract_video_sequence(video_path: str | Path, seq_len: int = SEQ_LEN) -> np.ndarray:
    """
    Extracts a raw (seq_len, 159) float32 holistic landmark sequence from a video file.
    Raises ValueError if the video cannot be read or contains no detected hands/pose.
    """
    import mediapipe as mp

    path = Path(video_path)
    rgb_frames = _sample_video_frames_rgb(path, seq_len=seq_len)

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands") and hasattr(mp.solutions, "pose"):
        seq = _extract_with_solutions(rgb_frames, seq_len=seq_len)
    else:
        seq = _extract_with_tasks(rgb_frames, seq_len=seq_len)

    # Ensure at least some hand landmarks were detected across the sequence
    if float(np.sum(np.abs(seq[:, :126]))) < 1e-4:
        raise ValueError(f"No hand landmarks detected in {path.name}")

    return seq.astype(np.float32)
