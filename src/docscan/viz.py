"""docscan.viz -- debug overlays. Owner: B. Signature frozen; A may import it freely."""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .types import Detection


def draw_detections(scene_bgr: np.ndarray, dets: List[Detection]) -> np.ndarray:
    """Return a copy of the scene with quads drawn: green = accepted, labelled `id:score:stage`;
    red = rejected, thin and unlabelled (there can be dozens, they would hide the result)."""
    out = scene_bgr.copy()
    thick = max(2, round(max(out.shape[:2]) / 500))  # readable on a 1600 px scene and a 4000 px photo
    for d in sorted(dets, key=lambda d: d.accepted):  # rejected first, accepted drawn on top
        pts = np.round(d.quad).astype(np.int32).reshape(-1, 1, 2)
        if not d.accepted:
            cv2.polylines(out, [pts], True, (0, 0, 220), 1, cv2.LINE_AA)
            continue
        cv2.polylines(out, [pts], True, (0, 200, 0), thick, cv2.LINE_AA)
        x, y = int(d.quad[0, 0]), int(d.quad[0, 1])
        cv2.putText(out, f"{d.det_id}:{d.score:.2f}:{d.decided_by[0]}", (x + 4, max(14, y + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3 * thick, (0, 200, 0), max(1, thick // 2), cv2.LINE_AA)
    return out
