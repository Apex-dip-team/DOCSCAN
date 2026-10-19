"""
docscan.detect.heuristics -- Member A. Stage 1 of the rejection cascade (PLAN A4).

    heuristic_stage(feats, cand, cfg) -> Optional[str]   # reason string = reject, None = pass on

Reject-only and deliberately conservative: it removes candidates that cannot be a document
(impossible size or shape, blank page) and leaves every real decision to stage 2.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..types import Candidate
from .features import FEATURE_NAMES

_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def heuristic_stage(feats: np.ndarray, cand: Candidate, cfg) -> Optional[str]:
    """Reason string if the candidate is clearly not a document, else None."""
    h = cfg.cascade.heuristic
    if not np.any(feats):
        return "degenerate"  # extract_features returns zeros for degenerate quads
    area_frac = float(feats[_IDX["area_frac"]])
    if not (h.min_area_frac <= area_frac <= h.max_area_frac):
        return "area"
    aspect = float(feats[_IDX["aspect_ratio"]])
    if not (h.aspect_min <= aspect <= h.aspect_max):
        return "aspect"
    # blank page: almost no ink AND too few character-sized blobs (n_components is stored as log1p)
    n_comp = float(np.expm1(feats[_IDX["n_components"]]))
    if feats[_IDX["ink_frac"]] < h.min_ink_frac and n_comp < h.min_text_components:
        return "blank"
    return None
