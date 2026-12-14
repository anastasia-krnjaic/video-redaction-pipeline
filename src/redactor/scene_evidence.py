"""Source-bound continuity checks. A checked interval is not proof of continuity."""

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2 as cv
import numpy as np

SceneStatus = Literal["checked", "cut", "unavailable"]


class SceneEvidence:
    """Check transitions (left, right], caching decisions, never decoded intervals.

    One instance per immutable source and policy. `cuts` describes the most recent
    check; an endpoint-only veto does not invent a transition location.
    """

    def __init__(
        self,
        read_frame: Callable[[int], np.ndarray | None],
        threshold: float,
        *,
        size: tuple[int, int] | None = None,
        compare_anchors: bool = False,
    ) -> None:
        self._read = read_frame
        self._threshold = threshold
        self._size = size
        self._compare_anchors = compare_anchors
        self._cached = lru_cache(maxsize=256)(self._scan)
        self.cuts: set[int] = set()

    def _pixels(self, index: int) -> np.ndarray:
        frame = self._read(index)
        if frame is None or not frame.size or frame.dtype != np.uint8:
            raise ValueError(f"missing or invalid frame {index}")
        if self._size is None:
            return frame
        reduced = cv.resize(frame, self._size, interpolation=cv.INTER_AREA)
        return cv.cvtColor(reduced, cv.COLOR_BGR2GRAY).astype(np.float32)

    def _changed(self, previous: np.ndarray, current: np.ndarray) -> bool:
        return float(np.mean(cv.absdiff(previous, current))) > self._threshold

    def _scan(self, left: int, right: int) -> tuple[SceneStatus, frozenset[int]]:
        if left < 0 or right <= left:
            return "unavailable", frozenset()
        cuts = set()
        try:
            previous = self._pixels(left)
            anchor = previous if self._compare_anchors else None
            for index in range(left + 1, right + 1):
                current = self._pixels(index)
                if self._changed(previous, current):
                    cuts.add(index)
                previous = current
            if cuts or (anchor is not None and self._changed(anchor, previous)):
                return "cut", frozenset(cuts)
        except (ValueError, OSError, IndexError, KeyError, cv.error):
            return "unavailable", frozenset(cuts)
        return "checked", frozenset()

    def check(self, left: int, right: int) -> SceneStatus:
        status, cuts = self._cached(left, right)
        self.cuts = set(cuts)
        return status


def read_frame(capture: cv.VideoCapture, frame_index: int) -> np.ndarray | None:
    if capture.get(cv.CAP_PROP_POS_FRAMES) != frame_index:
        if not capture.set(cv.CAP_PROP_POS_FRAMES, frame_index):
            return None
        if capture.get(cv.CAP_PROP_POS_FRAMES) != frame_index:
            return None
    ok, frame = capture.read()
    return frame if ok else None


class VideoFrameProvider:
    """Lazy sequential decoder with explicit failures and no frame history."""

    def __init__(self, video_path: Path):
        self.video_path = video_path
        self._capture: cv.VideoCapture | None = None

    def frame(self, frame_index: int) -> np.ndarray:
        if self._capture is None:
            self._capture = cv.VideoCapture(str(self.video_path))
        if not self._capture.isOpened():
            raise ValueError(f"could not open video: {self.video_path}")
        frame = read_frame(self._capture, frame_index)
        if frame is None:
            raise ValueError(f"could not read frame {frame_index} from {self.video_path}")
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
