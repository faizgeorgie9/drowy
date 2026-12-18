"""Eye/Mouth Aspect Ratio (EAR/MAR), blink feature extraction, and drowsiness state logic."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np

# MediaPipe FaceMesh 468-landmark indices
RIGHT_EYE_IDX = [33, 160, 159, 158, 133, 153, 145, 144]
LEFT_EYE_IDX = [362, 385, 386, 387, 263, 373, 374, 380]

# Outer/inner mouth landmarks for yawn detection (MAR)
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
MOUTH_TOP = 13
MOUTH_BOTTOM = 14

CLASS_NAMES = {
    0: "ALERT",
    1: "LOW VIGILANT",
    2: "DROWSY",
}


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def extract_eye_points(
    face_landmarks,
    indices: List[int],
    frame_w: int,
    frame_h: int,
) -> List[Tuple[float, float]]:
    return [
        (face_landmarks.landmark[idx].x * frame_w, face_landmarks.landmark[idx].y * frame_h)
        for idx in indices
    ]


def compute_ear(eye_pts: List[Tuple[float, float]]) -> float:
    """Compute 8-point Eye Aspect Ratio (EAR)."""
    a = euclidean_distance(eye_pts[1], eye_pts[7])
    b = euclidean_distance(eye_pts[2], eye_pts[6])
    c = euclidean_distance(eye_pts[3], eye_pts[5])
    d = euclidean_distance(eye_pts[0], eye_pts[4])
    if d <= 1e-6:
        return 0.0
    return (a + b + c) / (3.0 * d)


def compute_mar(face_landmarks, frame_w: int, frame_h: int) -> float:
    """Compute Mouth Aspect Ratio (MAR) for yawn detection."""
    lm = face_landmarks.landmark
    left = (lm[MOUTH_LEFT].x * frame_w, lm[MOUTH_LEFT].y * frame_h)
    right = (lm[MOUTH_RIGHT].x * frame_w, lm[MOUTH_RIGHT].y * frame_h)
    top = (lm[MOUTH_TOP].x * frame_w, lm[MOUTH_TOP].y * frame_h)
    bottom = (lm[MOUTH_BOTTOM].x * frame_w, lm[MOUTH_BOTTOM].y * frame_h)
    width = euclidean_distance(left, right)
    if width <= 1e-6:
        return 0.0
    return euclidean_distance(top, bottom) / width


@dataclass
class FrameAnalysis:
    face_detected: bool
    ear: float
    mar: float
    blink_count: int
    blink_detected_this_frame: bool
    closed_duration_s: float
    perclos: float
    state_id: int
    state_label: str
    confidence: float
    reason: str
    calibrating: bool
    right_eye_pts: Optional[List[Tuple[float, float]]] = None
    left_eye_pts: Optional[List[Tuple[float, float]]] = None


class DrowsinessAnalyzer:
    """
    Stateful real-time blink feature extractor & hybrid drowsiness classifier.

    Fixes all bugs from the original prototype:
    - Proper valley peak indexing (arr[7 + end_idx] instead of arr[end_idx])
    - Safe z-score normalization with epsilon guard against std == 0
    - Graceful handling of missing-face frames (no crash / loop exit)
    - Prolonged eye-closure (microsleep) and PERCLOS safety overrides
    - Majority-vote prediction smoothing to prevent label flickering
    """

    def __init__(
        self,
        model=None,
        fps: float = 30.0,
        ear_threshold: float = 0.21,
        mar_threshold: float = 0.60,
        microsleep_sec: float = 1.5,
        calibration_blinks: int = 5,
        perclos_window_sec: float = 15.0,
    ):
        self.model = model
        self.fps = max(float(fps), 5.0)
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold
        self.microsleep_sec = microsleep_sec
        self.calibration_blinks = calibration_blinks

        # Rolling 13-frame EAR buffer for valley/blink detection (matches training formulation)
        self.ear_buf = np.zeros(13, dtype=np.float64)
        self.frames_seen = 0
        self.valid_frames = 0
        self.blink_count = 0

        # Blink feature buffers: [frequency, amplitude, duration, eye_velocity]
        self.raw_blink_features: List[List[float]] = []
        self.norm_blink_features: Deque[List[float]] = deque(maxlen=30)
        self.baseline_mean: Optional[np.ndarray] = None
        self.baseline_std: Optional[np.ndarray] = None

        # Continuous eye-closure & PERCLOS tracking
        self.closed_frames = 0
        self.perclos_history: Deque[int] = deque(maxlen=max(int(self.fps * perclos_window_sec), 30))
        self.yawn_frames = 0

        # Smoothed ML prediction history
        self.pred_history: Deque[int] = deque(maxlen=5)
        self.last_ml_class: int = 0
        self.last_ml_conf: float = 1.0

    def _update_baseline_if_ready(self) -> None:
        if self.baseline_mean is None and len(self.raw_blink_features) >= self.calibration_blinks:
            arr = np.asarray(self.raw_blink_features, dtype=np.float64)
            self.baseline_mean = arr.mean(axis=0)
            # Guard against zero std when initial blinks are very uniform
            self.baseline_std = np.maximum(arr.std(axis=0), np.array([1.0, 0.05, 1.0, 0.01]))

    def _predict_from_blinks(self) -> Tuple[int, float]:
        if self.model is None or not self.norm_blink_features:
            return 0, 1.0

        recent = np.asarray(list(self.norm_blink_features)[-5:], dtype=np.float64)
        mean_feat = recent.mean(axis=0, keepdims=True)
        # Clip extreme outliers for stable inference
        mean_feat = np.clip(mean_feat, -25.0, 25.0)

        pred = int(self.model.predict(mean_feat)[0])
        conf = 1.0
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(mean_feat)[0]
            conf = float(np.max(probs))

        self.pred_history.append(pred)
        # Majority vote smoothing over last 5 blink predictions
        counts = np.bincount(list(self.pred_history), minlength=3)
        smoothed = int(np.argmax(counts))
        return smoothed, conf

    def process_landmarks(
        self,
        face_landmarks,
        frame_w: int,
        frame_h: int,
    ) -> FrameAnalysis:
        self.frames_seen += 1

        if face_landmarks is None:
            self.closed_frames = 0
            return FrameAnalysis(
                face_detected=False,
                ear=0.0,
                mar=0.0,
                blink_count=self.blink_count,
                blink_detected_this_frame=False,
                closed_duration_s=0.0,
                perclos=self._current_perclos(),
                state_id=self.last_ml_class,
                state_label="NO FACE",
                confidence=0.0,
                reason="Waiting for face in frame",
                calibrating=self.baseline_mean is None,
            )

        right_pts = extract_eye_points(face_landmarks, RIGHT_EYE_IDX, frame_w, frame_h)
        left_pts = extract_eye_points(face_landmarks, LEFT_EYE_IDX, frame_w, frame_h)
        ear = 0.5 * (compute_ear(right_pts) + compute_ear(left_pts))
        mar = compute_mar(face_landmarks, frame_w, frame_h)

        self.valid_frames += 1
        is_closed = ear < self.ear_threshold
        self.perclos_history.append(1 if is_closed else 0)
        if is_closed:
            self.closed_frames += 1
        else:
            self.closed_frames = 0

        if mar > self.mar_threshold:
            self.yawn_frames += 1
        else:
            self.yawn_frames = 0

        closed_sec = self.closed_frames / self.fps
        perclos = self._current_perclos()

        # Shift rolling EAR window (faster than scipy.ndimage.shift)
        self.ear_buf[:-1] = self.ear_buf[1:]
        self.ear_buf[-1] = ear

        blink_detected = False
        peak = self.ear_buf[4:9]
        if self.valid_frames > 12 and int(np.argmin(peak)) == 2:
            if peak[2] < self.ear_threshold and float(self.ear_buf[6:].max()) > self.ear_threshold:
                start_idx = int(np.argmax(self.ear_buf[:6]))
                end_rel_idx = int(np.argmax(self.ear_buf[7:]))
                end_idx = 7 + end_rel_idx  # Fixed index offset bug from original notebook

                start_val = float(self.ear_buf[start_idx])
                end_val = float(self.ear_buf[end_idx])
                bottom_val = float(self.ear_buf[6])

                if start_val > self.ear_threshold and end_val > self.ear_threshold:
                    blink_detected = True
                    self.blink_count += 1

                    duration = float(max(end_idx - start_idx + 1, 1))
                    amplitude = (start_val + 2.0 * bottom_val + end_val) / 2.0
                    reopen_frames = max(end_idx - 6, 1)
                    eye_velocity = (end_val - bottom_val) / float(reopen_frames)
                    elapsed_denom = max(self.valid_frames - (12 - end_idx), 1)
                    freq = (self.blink_count / float(elapsed_denom)) * 100.0

                    raw_vec = [freq, amplitude, duration, eye_velocity]
                    if len(self.raw_blink_features) < self.calibration_blinks:
                        self.raw_blink_features.append(raw_vec)
                        self._update_baseline_if_ready()
                    else:
                        self._update_baseline_if_ready()
                        norm_vec = (
                            (np.asarray(raw_vec, dtype=np.float64) - self.baseline_mean)
                            / self.baseline_std
                        )
                        self.norm_blink_features.append(norm_vec.tolist())
                        self.last_ml_class, self.last_ml_conf = self._predict_from_blinks()

        # Hybrid safety decisioning: combine ML blink model with microsleep & PERCLOS guards
        calibrating = self.baseline_mean is None or not self.norm_blink_features
        if closed_sec >= self.microsleep_sec:
            state_id = 2
            state_label = "DROWSY"
            confidence = 0.99
            reason = f"Microsleep alert (eyes closed {closed_sec:.1f}s)"
        elif perclos >= 0.40 and self.valid_frames >= int(self.fps * 3):
            state_id = 2
            state_label = "DROWSY"
            confidence = max(self.last_ml_conf, 0.90)
            reason = f"High PERCLOS ({perclos * 100:.0f}%)"
        elif (self.yawn_frames / self.fps) >= 1.2:
            state_id = max(self.last_ml_class, 1)
            state_label = CLASS_NAMES[state_id]
            confidence = max(self.last_ml_conf, 0.85)
            reason = f"Yawn detected (MAR {mar:.2f})"
        elif calibrating:
            state_id = 0
            state_label = "CALIBRATING"
            confidence = 0.0
            reason = f"Calibrating baseline ({len(self.raw_blink_features)}/{self.calibration_blinks} blinks)"
        else:
            state_id = self.last_ml_class
            state_label = CLASS_NAMES[state_id]
            confidence = self.last_ml_conf
            reason = "ML blink temporal classifier"

        return FrameAnalysis(
            face_detected=True,
            ear=ear,
            mar=mar,
            blink_count=self.blink_count,
            blink_detected_this_frame=blink_detected,
            closed_duration_s=closed_sec,
            perclos=perclos,
            state_id=state_id,
            state_label=state_label,
            confidence=confidence,
            reason=reason,
            calibrating=calibrating,
            right_eye_pts=right_pts,
            left_eye_pts=left_pts,
        )

    def _current_perclos(self) -> float:
        if not self.perclos_history:
            return 0.0
        return float(sum(self.perclos_history)) / float(len(self.perclos_history))
