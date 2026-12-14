from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class Detection:
    category: str
    score: float
    bbox_xyxy: tuple[int, int, int, int]
    detector_id: str | None = None
    label: int | None = None
    source_detection_index: int | None = None
    candidate_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.category:
            raise ValueError("detection category is required")
        if not isfinite(self.score):
            raise ValueError("detection score must be finite")
        x1, y1, x2, y2 = self.bbox_xyxy
        if x2 <= x1:
            raise ValueError("detection bbox must satisfy x2 > x1")
        if y2 <= y1:
            raise ValueError("detection bbox must satisfy y2 > y1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": list(self.bbox_xyxy),
            "category": self.category,
            "score": self.score,
            **_optional_dict_field("candidate_id", self.candidate_id),
            **_optional_dict_field("detector_id", self.detector_id),
            **_optional_dict_field("label", self.label),
            **_optional_dict_field("metadata", self.metadata or None),
            **_optional_dict_field("source_detection_index", self.source_detection_index),
        }


@dataclass(frozen=True)
class TrackBox:
    frame_index: int
    track_id: int
    bbox_xyxy: tuple[int, int, int, int]
    score: float | None
    provenance: str
    track_state: str
    quality_status: str
    render_eligible: bool
    action: str | None = None
    detector_id: str | None = None
    candidate_id: str | None = None
    scene_checked: bool = False

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("track box frame_index cannot be negative")
        if self.track_id <= 0:
            raise ValueError("track_id must be positive")
        x1, y1, x2, y2 = self.bbox_xyxy
        if x2 <= x1:
            raise ValueError("track bbox must satisfy x2 > x1")
        if y2 <= y1:
            raise ValueError("track bbox must satisfy y2 > y1")
        if self.score is not None and not isfinite(self.score):
            raise ValueError("track score must be finite")
        if self.provenance not in {
            "observed_strong",
            "observed_weak",
            "interpolated",
            "predicted",
            "manual",
        }:
            raise ValueError("unsupported track provenance")
        if self.track_state not in {"tentative", "active", "ended"}:
            raise ValueError("unsupported track state")
        if self.quality_status not in {"auto_confirmed", "review_candidate", "rejected"}:
            raise ValueError("unsupported track quality status")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "bbox_xyxy": list(self.bbox_xyxy),
            **_optional_dict_field("candidate_id", self.candidate_id),
            **_optional_dict_field("detector_id", self.detector_id),
            "frame_index": self.frame_index,
            "provenance": self.provenance,
            "quality_status": self.quality_status,
            "render_eligible": self.render_eligible,
            **({"scene_checked": True} if self.scene_checked else {}),
            "score": self.score,
            "track_id": self.track_id,
            "track_state": self.track_state,
        }


def _optional_dict_field(key: str, value: Any) -> dict[str, Any]:
    return {} if value is None else {key: value}


@dataclass(frozen=True)
class VideoStreamInfo:
    index: int
    codec: str | None
    width: int
    height: int
    pixel_format: str | None
    nominal_frame_rate: str | None
    average_frame_rate: str | None
    time_base: str | None
    frame_count: str | None = None

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError("video width must be positive")
        if self.height <= 0:
            raise ValueError("video height must be positive")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "stream_index": self.index,
            "codec": self.codec,
            "width": self.width,
            "height": self.height,
            "pixel_format": self.pixel_format,
            "nominal_frame_rate": self.nominal_frame_rate,
            "average_frame_rate": self.average_frame_rate,
            "time_base": self.time_base,
        }
        if self.frame_count is not None:
            data["frame_count"] = self.frame_count
        return data


@dataclass(frozen=True)
class AudioStreamInfo:
    index: int
    codec: str | None
    sample_rate: int | None
    channels: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_index": self.index,
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }


@dataclass(frozen=True)
class MediaInfo:
    schema_version: str
    created_at: str
    source_filename: str
    source_path: str
    file_size_bytes: int
    sha256: str
    container_format: str | None
    duration_seconds: float | None
    video_stream: VideoStreamInfo
    audio_stream: AudioStreamInfo | None
    ffprobe_version: str

    def __post_init__(self) -> None:
        if self.duration_seconds is not None and self.duration_seconds < 0:
            raise ValueError("duration cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "source_filename": self.source_filename,
            "source_path": self.source_path,
            "file_size_bytes": self.file_size_bytes,
            "sha256": self.sha256,
            "container_format": self.container_format,
            "duration_seconds": self.duration_seconds,
            "video_stream": self.video_stream.to_dict(),
            "audio_stream": self.audio_stream.to_dict() if self.audio_stream else None,
            "ffprobe_version": self.ffprobe_version,
        }
