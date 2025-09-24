from __future__ import annotations

import logging
import mimetypes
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


class DeepgramNovaProvider(TranscriptionProvider):
    def __init__(self, config: PipelineConfig) -> None:
        from deepgram import DeepgramClient, PrerecordedOptions

        if not config.deepgram_api_key:
            raise ValueError("DEEPGRAM_API_KEY must be set for deepgram_nova provider")
        self.client = DeepgramClient(api_key=config.deepgram_api_key)
        self.config = config
        self._options_factory = PrerecordedOptions

    def _guess_mimetype(self, audio_path: Path) -> str:
        mime, _ = mimetypes.guess_type(str(audio_path))
        return mime or "audio/wav"

    def _build_options(self, language: Optional[str]) -> object:
        kwargs: dict[str, object] = {
            "model": self.config.deepgram_model,
            "smart_format": self.config.deepgram_smart_format,
            "filler_words": self.config.deepgram_filler_words,
            "utterances": self.config.deepgram_utterances,
        }
        if not self.config.deepgram_smart_format:
            kwargs["punctuate"] = self.config.deepgram_punctuate
        if language:
            kwargs["language"] = language
        if self.config.deepgram_utterances and self.config.deepgram_utt_split:
            kwargs["utt_split"] = self.config.deepgram_utt_split
        return self._options_factory(**kwargs)

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> TranscriptBundle:
        options = self._build_options(language)
        mimetype_hint = self._guess_mimetype(audio_path)
        with audio_path.open("rb") as fd:
            buffer = fd.read()
        source = {"buffer": buffer, "mimetype": mimetype_hint}
        response = self.client.listen.rest.v("1").transcribe_file(source, options)

        duration = 0.0
        segments: List[TranscriptSegment] = []
        detected_language: Optional[str] = None

        if getattr(response, "metadata", None) and getattr(response.metadata, "duration", None):
            duration = float(response.metadata.duration)
        results = getattr(response, "results", None)

        if results and getattr(results, "channels", None):
            channel = results.channels[0]
            if getattr(channel, "detected_language", None):
                detected_language = channel.detected_language

        if results and getattr(results, "utterances", None):
            for idx, utterance in enumerate(results.utterances):
                words: List[TranscriptWord] = []
                for word in getattr(utterance, "words", []) or []:
                    text = word.word.strip()
                    if not text:
                        continue
                    words.append(
                        TranscriptWord(
                            start=float(word.start),
                            end=float(word.end),
                            text=text,
                            confidence=float(word.confidence) if word.confidence is not None else None,
                        )
                )
                text = utterance.transcript.strip()
                utterance_id = (
                    getattr(utterance, "utterance_id", None)
                    or getattr(utterance, "id", None)
                    or f"dg-utt-{idx:04d}"
                )
                segments.append(
                    TranscriptSegment(
                        start=float(utterance.start),
                        end=float(utterance.end),
                        text=text,
                        words=words,
                        speaker=getattr(utterance, "speaker", None),
                        utterance_id=str(utterance_id) if utterance_id is not None else None,
                    )
                )

        if not segments and results and getattr(results, "channels", None):
            channel = results.channels[0]
            alternative = channel.alternatives[0] if channel.alternatives else None
            if alternative:
                words: List[TranscriptWord] = []
                for word in getattr(alternative, "words", []) or []:
                    text = word.word.strip()
                    if not text:
                        continue
                    words.append(
                        TranscriptWord(
                            start=float(word.start),
                            end=float(word.end),
                            text=text,
                            confidence=float(word.confidence) if word.confidence is not None else None,
                        )
                    )
                segments.append(
                    TranscriptSegment(
                        start=words[0].start if words else 0.0,
                        end=words[-1].end if words else 0.0,
                        text=alternative.transcript.strip(),
                        words=words,
                    )
                )

        if not segments:
            LOGGER.warning("Deepgram transcription returned no segments; falling back to faster_whisper")
            fallback = FasterWhisperProvider(self.config.whisper_model_size)
            return fallback.transcribe(audio_path, language=language)

        segments.sort(key=lambda seg: seg.start)
        if duration <= 0.0:
            duration = max((segments[-1].end if segments else 0.0), duration)

        return TranscriptBundle(
            duration=duration,
            language=detected_language or language or "unknown",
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
    if config.transcription_provider == "deepgram_nova":
        return DeepgramNovaProvider(config)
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
    "DeepgramNovaProvider",
    "ExternalProvider",
    "build_transcriber",
]
