"""Multi-view video access. Every view is decoded once at a fixed rate; a clip
for decision time t only ever contains frames with timestamp <= t (causal)."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path

import cv2


@dataclass
class View:
    name: str
    path: Path
    fps: float = 4.0
    size: tuple[int, int] = (640, 480)
    frames: list[bytes] = field(default_factory=list)  # JPEG bytes at 1/fps spacing
    duration: float = 0.0

    def load(self) -> "View":
        cap = cv2.VideoCapture(str(self.path))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = n / src_fps
        step = src_fps / self.fps
        nxt, i = 0.0, 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i >= nxt:
                ok, img = cap.retrieve()
                if not ok:
                    break
                img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
                self.frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
                nxt += step
            i += 1
        cap.release()
        return self

    def clip(self, t: float, span: float, n: int) -> list[tuple[float, bytes]]:
        """n frames evenly spaced over [t-span, t], never after t."""
        out = []
        for k in range(n):
            ts = max(0.0, t - span + span * k / max(1, n - 1))
            idx = min(int(ts * self.fps), len(self.frames) - 1)
            out.append((idx / self.fps, self.frames[idx]))
        return out


def b64(jpg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()


class MultiView:
    def __init__(self, views: dict[str, Path], fps: float = 4.0):
        self.views = {k: View(k, Path(p), fps).load() for k, p in views.items()}
        self.duration = min(v.duration for v in self.views.values())

    def clip(self, t: float, span: float = 4.0, n: int = 6) -> dict[str, list[tuple[float, bytes]]]:
        return {k: v.clip(t, span, n) for k, v in self.views.items()}

    def frame(self, view: str, t: float) -> bytes:
        v = self.views[view]
        return v.frames[min(int(t * v.fps), len(v.frames) - 1)]
