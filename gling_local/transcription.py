from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from .config import PipelineConfig
from .types import TranscriptBundle, TranscriptSegment, TranscriptWord

LOGGER = logging.getLogger(__name__)


class TranscriptionProvider:
    """Abstract transcription provider."""

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> TranscriptBundle:
        raise NotImplementedError


class FasterWhisperProvider(TranscriptionProvider):
    def __init__(self, model_size: str = "medium") -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_size, compute_type="auto")

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> TranscriptBundle:
        segments_iter, info = self.model.transcribe(
            str(audio_path),
            language=language,
            beam_size=5,
            best_of=5,
            word_timestamps=True,
        )
        segments: List[TranscriptSegment] = []
        for seg in segments_iter:
            words = [
                TranscriptWord(
                    start=word.start or seg.start,
                    end=word.end or seg.end,
                    text=word.word.strip(),
                    confidence=getattr(word, "probability", None),
                )
                for word in seg.words or []
            ]
            segments.append(
                TranscriptSegment(
                    start=seg.start,
                    end=seg.end,
                    text=seg.text.strip(),
                    words=words,
                )
            )
        return TranscriptBundle(
            duration=info.duration if info.duration is not None else segments[-1].end,
            language=info.language or "unknown",
            segments=segments,
        )


class OpenAIWhisperProvider(TranscriptionProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o-transcribe") -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> TranscriptBundle:
        with audio_path.open("rb") as fd:
            transcript = self.client.audio.transcriptions.create(
                model=self.model,
                file=fd,
                response_format="verbose_json",
                language=language,
            )
        segments: List[TranscriptSegment] = []
        for chunk in transcript.segments:
            words = [
                TranscriptWord(
                    start=word.get("start", chunk["start"]),
                    end=word.get("end", chunk["end"]),
                    text=word["word"].strip(),
                    confidence=word.get("confidence"),
                )
                for word in chunk.get("words", [])
            ]
            segments.append(
                TranscriptSegment(
                    start=chunk["start"],
                    end=chunk["end"],
                    text=chunk["text"].strip(),
                    words=words,
                )
            )
        return TranscriptBundle(
            duration=transcript.duration or segments[-1].end,
            language=transcript.language or "unknown",
            segments=segments,
        )


class ExternalProvider(TranscriptionProvider):
    def __init__(self, endpoint: str, api_key: Optional[str] = None) -> None:
        import httpx

        self.client = httpx.Client(timeout=60.0)
        self.endpoint = endpoint
        self.api_key = api_key

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> TranscriptBundle:
        files = {"file": audio_path.open("rb")}
        data = {"language": language} if language else {}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = self.client.post(self.endpoint, files=files, data=data, headers=headers)
        response.raise_for_status()
        payload = response.json()
        segments: List[TranscriptSegment] = []
        for chunk in payload["segments"]:
            words = [
                TranscriptWord(
                    start=word.get("start", chunk["start"]),
                    end=word.get("end", chunk["end"]),
                    text=word["text"].strip(),
                    confidence=word.get("confidence"),
                )
                for word in chunk.get("words", [])
            ]
            segments.append(
                TranscriptSegment(
                    start=chunk["start"],
                    end=chunk["end"],
                    text=chunk["text"].strip(),
                    words=words,
                )
            )
        return TranscriptBundle(
            duration=payload.get("duration", segments[-1].end),
            language=payload.get("language", "unknown"),
            segments=segments,
        )


def build_transcriber(config: PipelineConfig) -> TranscriptionProvider:
    if config.transcription_provider == "faster_whisper":
        return FasterWhisperProvider(config.whisper_model_size)
    if config.transcription_provider == "openai_whisper":
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set for openai_whisper provider")
        return OpenAIWhisperProvider(api_key=config.openai_api_key)
    if config.transcription_provider == "external":
        from os import getenv

        endpoint = getenv("GLING_EXTERNAL_TRANSCRIBE_URL")
        if not endpoint:
            raise ValueError("GLING_EXTERNAL_TRANSCRIBE_URL must be provided")
        return ExternalProvider(endpoint=endpoint, api_key=getenv("GLING_EXTERNAL_API_KEY"))
    raise ValueError(f"Unsupported transcription provider: {config.transcription_provider}")


__all__ = [
    "TranscriptionProvider",
    "FasterWhisperProvider",
    "OpenAIWhisperProvider",
    "ExternalProvider",
    "build_transcriber",
]
