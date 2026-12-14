"""Track/DSL plugin layer decoupling operator implementation language from SEAM's loop."""
from __future__ import annotations

from .ascendc import AscendCTrack
from .base import (
    VALID_TRACKS,
    StaticAuditResult,
    TrackSpec,
    normalize_track_name,
)
from .pypto import PyPTOTrack
from .tilelang import TileLangTrack
from .triton import TritonTrack

_TRACKS: dict[str, type[TrackSpec]] = {
    "ascendc": AscendCTrack,
    "tilelang": TileLangTrack,
    "pypto": PyPTOTrack,
    "triton": TritonTrack,
}


def get_track(name: str) -> TrackSpec:
    canonical = normalize_track_name(name)
    cls = _TRACKS.get(canonical)
    if cls is None:
        raise ValueError(f"Unsupported track {name!r}. Valid: {VALID_TRACKS}")
    return cls()


__all__ = [
    "VALID_TRACKS",
    "StaticAuditResult",
    "TrackSpec",
    "AscendCTrack",
    "TileLangTrack",
    "PyPTOTrack",
    "TritonTrack",
    "normalize_track_name",
    "get_track",
]
