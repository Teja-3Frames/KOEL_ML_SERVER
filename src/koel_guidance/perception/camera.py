"""Frame sources for the live loop: an RTSP / USB camera, or a video file played at real speed.

Both keep only the newest frame, so the pipeline never works on a backlog: if processing is
slower than the camera, frames are skipped, never queued. Each frame comes with its capture
time in seconds (camera: monotonic clock from the start; file: the frame's time in the video).

    src = FrameSource("rtsp://...")              # or "0" for a USB camera, or "video.mp4"
    frame, index, t = src.read_new(last_index)   # waits for a frame newer than last_index
"""
from __future__ import annotations

import os

# RTSP over TCP: no smeared frames from lost UDP packets. Must be set before cv2 opens a stream.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402


def _open(src: str):
    import cv2
    cap = cv2.VideoCapture(int(src)) if src.isdigit() else cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class FrameSource:
    def __init__(self, src: str, realtime: bool = True):
        """`realtime` (files only): pace playback at the video's fps, skipping frames the
        pipeline can't keep up with, as a camera would. False: every frame, as fast as read."""
        self.src = str(src)
        self.is_file = Path(self.src).is_file()
        self.realtime = realtime
        self.cap = _open(self.src)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {self._safe_name()}: check the URL / file, and that "
                               f"this PC can reach the camera")
        self.fps = float(self.cap.get(5) or 0) or 15.0          # CAP_PROP_FPS
        self.size = (int(self.cap.get(3)), int(self.cap.get(4)))  # width, height
        self.ended = False
        self.reconnects = 0
        self._frame, self._index, self._t = None, -1, None
        self._cond = threading.Condition()
        self._stop = False
        self._t0 = time.monotonic()
        if self.is_file and not realtime:
            return                                              # read_new reads directly
        threading.Thread(target=self._file_loop if self.is_file else self._camera_loop, daemon=True).start()

    def _safe_name(self) -> str:
        """The source without user:password, for messages and logs."""
        s = self.src
        if "://" in s and "@" in s:
            scheme, rest = s.split("://", 1)
            s = f"{scheme}://***@{rest.split('@', 1)[1]}"
        return s

    def _publish(self, img, t):
        with self._cond:
            self._frame, self._index, self._t = img, self._index + 1, t
            self._cond.notify_all()

    def _camera_loop(self):
        fails = 0
        while not self._stop:
            ok, img = self.cap.read()
            if not ok:
                fails += 1
                if fails >= 20:                                 # stream dropped: reconnect
                    self.cap.release()
                    time.sleep(1.0)
                    self.cap = _open(self.src)
                    self.reconnects += 1
                    fails = 0
                time.sleep(0.02)
                continue
            fails = 0
            self._publish(img, time.monotonic() - self._t0)

    def _file_loop(self):
        i = 0
        while not self._stop:
            ok, img = self.cap.read()
            if not ok:
                break
            due = self._t0 + i / self.fps
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._publish(img, i / self.fps)
            i += 1
        with self._cond:
            self.ended = True
            self._cond.notify_all()

    def read_new(self, last_index: int, timeout_s: float = 2.0):
        """(frame, index, t) for the newest frame after `last_index`, or (None, last_index, None)
        if none arrives within `timeout_s` (camera stalled) or the file has ended (`ended`)."""
        if self.is_file and not self.realtime:
            ok, img = self.cap.read()
            if not ok:
                self.ended = True
                return None, last_index, None
            self._index += 1
            return img, self._index, self._index / self.fps
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while self._index <= last_index and not self.ended:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None, last_index, None
                self._cond.wait(left)
            if self._index <= last_index:
                return None, last_index, None
            return self._frame, self._index, self._t

    def close(self):
        self._stop = True
        time.sleep(0.05)
        self.cap.release()
