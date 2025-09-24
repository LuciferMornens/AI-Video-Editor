from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass(slots=True)
class TranscriptWord:
    start: float
    end: float
    text: str
    confidence: float | None = None


@dataclass(slots=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: List[TranscriptWord] = field(default_factory=list)
    speaker: Optional[str] = None
    utterance_id: Optional[str] = None


@dataclass(slots=True)
class TranscriptBundle:
    duration: float
    language: str
    segments: List[TranscriptSegment]

    def iter_words(self) -> Iterable[TranscriptWord]:
        for segment in self.segments:
            yield from segment.words


@dataclass(slots=True)
class CutSpan:
    start: float
    end: float
    reason: str
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class PipelineArtifacts:
    run_id: str
    work_dir: Path
    audio_path: Path
    transcript_path: Path
    transcript: TranscriptBundle
    cuts: List[CutSpan]
    rendered_video: Optional[Path] = None
    metadata_path: Optional[Path] = None


__all__ = [
    "TranscriptWord",
    "TranscriptSegment",
    "TranscriptBundle",
    "CutSpan",
    "PipelineArtifacts",
]
