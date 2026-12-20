"""Drawing helpers for annotated output frames."""

from __future__ import annotations

import cv2
import numpy as np

from .tracker import LipFrame

OUTER_COLOR = (0, 0, 255)    # red (BGR)
INNER_COLOR = (0, 255, 255)  # yellow
RAW_COLOR = (255, 200, 0)    # light blue
BOX_COLOR = (0, 200, 0)      # green


def mouth_box(points: np.ndarray, pad: float = 0.25) -> tuple[int, int, int, int]:
    """(x, y, w, h) box around the lip points, padded by ``pad`` on each side."""
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return int(x0 - px), int(y0 - py), int(x1 - x0 + 2 * px), int(y1 - y0 + 2 * py)


def draw_lips(
    frame: np.ndarray,
    lip: LipFrame,
    show_raw: bool = False,
    show_face_box: bool = True,
    show_mouth_box: bool = True,
) -> np.ndarray:
    """Draw the lip outline and boxes on a copy of ``frame``."""
    out = frame.copy()
    scale = max(1, round(min(out.shape[:2]) / 480))

    if show_face_box and lip.face_box is not None:
        x, y, w, h = lip.face_box
        cv2.rectangle(out, (x, y), (x + w, y + h), BOX_COLOR, scale)

    if show_raw and lip.raw is not None:
        for p in lip.raw.round().astype(int):
            cv2.circle(out, tuple(p), scale + 1, RAW_COLOR, -1, cv2.LINE_AA)

    if lip.smoothed is not None:
        pts = lip.smoothed.round().astype(np.int32)
        outer, inner = pts[:20], pts[20:]
        cv2.polylines(out, [outer], True, OUTER_COLOR, scale + 1, cv2.LINE_AA)
        cv2.polylines(out, [inner], True, INNER_COLOR, scale, cv2.LINE_AA)
        if show_mouth_box:
            x, y, w, h = mouth_box(lip.smoothed[:20])
            cv2.rectangle(out, (x, y), (x + w, y + h), OUTER_COLOR, 1)

    status = "tracking" if lip.detected else ("holding" if lip.smoothed is not None else "no face")
    label = f"frame {lip.frame_index}  t={lip.timestamp:.2f}s  {status}"
    cv2.putText(out, label, (10, 25 * scale), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale,
                (0, 0, 0), 3 * scale, cv2.LINE_AA)
    cv2.putText(out, label, (10, 25 * scale), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale,
                (255, 255, 255), scale, cv2.LINE_AA)
    return out
