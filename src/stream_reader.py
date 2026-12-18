"""Video / Webcam / RTSP stream reader with auto-reconnect and zero-lag threading for live streams."""

import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


class VideoStreamReader:
    """
    Supports three input modes:
    - Webcam index (e.g. 0) -> threaded non-blocking latest-frame capture
    - RTSP / HTTP CCTV stream (e.g. 'rtsp://...') -> threaded capture with auto-reconnect
    - Local video file (e.g. 'video.mp4') -> deterministic sequential frame reading
    """

    def __init__(self, source: Union[int, str], reconnect_delay_s: float = 2.0):
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.is_live = isinstance(self.source, int) or (
            isinstance(self.source, str)
            and self.source.lower().startswith(("rtsp://", "http://", "https://"))
        )
        self.reconnect_delay_s = reconnect_delay_s
        self.cap: Optional[cv2.VideoCapture] = None

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._stopped = False
        self._thread: Optional[threading.Thread] = None
        self.fps: float = 30.0
        self.width: int = 640
        self.height: int = 480

    def open(self) -> bool:
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            return False

        # Reduce internal capture buffer on live streams to keep latency low
        if self.is_live:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and fps > 1.0 else 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        if self.is_live:
            self._stopped = False
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()
        return True

    def _reader_loop(self) -> None:
        while not self._stopped:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(self.reconnect_delay_s)
                self.cap = cv2.VideoCapture(self.source)
                if self.cap.isOpened():
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                self.cap.release()
                time.sleep(self.reconnect_delay_s)
                continue

            with self._lock:
                self._latest_frame = frame

    def read(self, timeout_s: float = 3.0) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.is_live:
            if self.cap is None:
                return False, None
            return self.cap.read()

        deadline = time.time() + timeout_s
        while time.time() < deadline and not self._stopped:
            with self._lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame
                    self._latest_frame = None
                    return True, frame
            time.sleep(0.005)
        return False, None

    def release(self) -> None:
        self._stopped = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
