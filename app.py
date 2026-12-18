"""Real-time Driver Drowsiness Detection app supporting Webcam, Video files, and RTSP CCTV streams."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np

from src.blink_extractor import DrowsinessAnalyzer, FrameAnalysis
from src.stream_reader import VideoStreamReader

STATE_COLORS = {
    "ALERT": (46, 204, 113),        # Green (BGR)
    "LOW VIGILANT": (0, 196, 255),  # Amber
    "DROWSY": (60, 76, 231),        # Red
    "CALIBRATING": (235, 180, 52),  # Cyan/Blue
    "NO FACE": (160, 160, 160),     # Gray
}


def draw_hud(
    frame: np.ndarray,
    analysis: FrameAnalysis,
    fps: float,
    latency_ms: float,
) -> np.ndarray:
    h, w = frame.shape[:2]
    color = STATE_COLORS.get(analysis.state_label, (200, 200, 200))

    # Draw eye contours
    if analysis.face_detected and analysis.right_eye_pts and analysis.left_eye_pts:
        for pts in (analysis.right_eye_pts, analysis.left_eye_pts):
            poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

    # Translucent HUD panel (top-left)
    panel_w = min(370, w - 20)
    panel_h = 162
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (12, 12), (12 + panel_w, 12 + panel_h), color, 2)

    # Status header badge
    status_text = f"STATUS: {analysis.state_label}"
    if analysis.confidence > 0 and not analysis.calibrating:
        status_text += f" ({analysis.confidence * 100:.0f}%)"
    cv2.putText(frame, status_text, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color, 2, cv2.LINE_AA)

    # Telemetry rows
    lines = [
        f"EAR: {analysis.ear:.3f}   MAR: {analysis.mar:.3f}   Blinks: {analysis.blink_count}",
        f"PERCLOS: {analysis.perclos * 100:4.1f}%   Closed: {analysis.closed_duration_s:.1f}s",
        f"FPS: {fps:4.1f}   Latency: {latency_ms:4.1f} ms",
        f"Note: {analysis.reason[:42]}",
    ]
    y = 72
    for line in lines:
        cv2.putText(
            frame,
            line,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        y += 24

    # Flashing alert banner when DROWSY
    if analysis.state_label == "DROWSY":
        banner = "DROWSINESS ALERT - TAKE A BREAK"
        text_size = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0]
        bx = max((w - text_size[0]) // 2, 16)
        by = h - 28
        cv2.rectangle(frame, (bx - 14, by - 28), (bx + text_size[0] + 14, by + 10), (40, 40, 220), -1)
        cv2.putText(frame, banner, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    return frame


def load_model_bundle(model_path: Path):
    if not model_path.exists():
        print(f"[WARN] Model file not found at {model_path}. Running in EAR/PERCLOS-only fallback mode.", file=sys.stderr)
        return None
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict) and "model" in bundle:
        return bundle["model"]
    return bundle


def main():
    parser = argparse.ArgumentParser(
        description="Real-time Driver Drowsiness Detection (Webcam / Video / RTSP)"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0), path to video file, or RTSP stream URL (rtsp://...).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("model/drowsiness_model.joblib"),
        help="Path to trained joblib model.",
    )
    parser.add_argument(
        "--ear-threshold",
        type=float,
        default=0.21,
        help="Eye Aspect Ratio threshold for blink / closed-eye detection (default: 0.21).",
    )
    parser.add_argument(
        "--microsleep-sec",
        type=float,
        default=1.5,
        help="Continuous closed-eye seconds to trigger immediate DROWSY alert (default: 1.5).",
    )
    parser.add_argument(
        "--calibration-blinks",
        type=int,
        default=5,
        help="Initial blinks used to calibrate personal baseline (default: 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output MP4 video path to save annotated stream.",
    )
    parser.add_argument(
        "--save-preview",
        type=Path,
        default=None,
        help="Optional path to save a sample annotated frame (JPG/PNG) once calibrated.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV window (useful for Docker / servers).",
    )
    parser.add_argument(
        "--json-events",
        action="store_true",
        help="Print structured JSON telemetry on every blink or state change.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = run until stream ends or 'q' pressed).",
    )
    args = parser.parse_args()

    model = load_model_bundle(args.model)
    reader = VideoStreamReader(args.source)
    if not reader.open():
        print(f"[ERROR] Unable to open video source: {args.source}", file=sys.stderr)
        sys.exit(1)

    analyzer = DrowsinessAnalyzer(
        model=model,
        fps=reader.fps,
        ear_threshold=args.ear_threshold,
        microsleep_sec=args.microsleep_sec,
        calibration_blinks=args.calibration_blinks,
    )

    writer: Optional[cv2.VideoWriter] = None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.output), fourcc, reader.fps, (reader.width, reader.height))

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    print(
        f"[INFO] Started Drowsiness Detector | source={args.source} "
        f"| resolution={reader.width}x{reader.height} @ {reader.fps:.1f} FPS"
    )

    frame_idx = 0
    latencies = []
    preview_saved = False
    last_state = None
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame = reader.read()
            if not ret or frame is None:
                break

            frame_idx += 1
            t0 = time.perf_counter()

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            face_lm = results.multi_face_landmarks[0] if results.multi_face_landmarks else None
            analysis = analyzer.process_landmarks(face_lm, w, h)

            latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(latency_ms)
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            live_fps = frame_idx / elapsed

            annotated = draw_hud(frame, analysis, live_fps, latency_ms)

            if args.json_events and (
                analysis.blink_detected_this_frame or analysis.state_label != last_state
            ):
                event = {
                    "frame": frame_idx,
                    "timestamp": round(time.time(), 3),
                    "state": analysis.state_label,
                    "confidence": round(analysis.confidence, 3),
                    "ear": round(analysis.ear, 4),
                    "mar": round(analysis.mar, 4),
                    "blinks": analysis.blink_count,
                    "perclos": round(analysis.perclos, 3),
                    "latency_ms": round(latency_ms, 2),
                    "reason": analysis.reason,
                }
                print(json.dumps(event), flush=True)
            last_state = analysis.state_label

            if writer is not None:
                writer.write(annotated)

            if (
                args.save_preview is not None
                and not preview_saved
                and analysis.face_detected
                and not analysis.calibrating
            ):
                args.save_preview.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.save_preview), annotated)
                preview_saved = True

            if not args.no_display:
                cv2.imshow("Driver Drowsiness Detection (Press 'q' to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        reader.release()
        face_mesh.close()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0
    print(
        f"[SUMMARY] frames={frame_idx} | blinks={analyzer.blink_count} "
        f"| last_state={last_state} | avg_latency={avg_lat:.2f} ms | p95_latency={p95_lat:.2f} ms"
    )


if __name__ == "__main__":
    main()
