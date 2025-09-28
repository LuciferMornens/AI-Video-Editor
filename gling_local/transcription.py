from __future__ import annotations

import logging
import mimetypes
from collections import Counter
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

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


class AssemblyAIProvider(TranscriptionProvider):
    def __init__(self, config: PipelineConfig) -> None:
        try:
            import assemblyai as aai  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - missing optional dependency
            raise RuntimeError("assemblyai package is required for assemblyai provider") from exc

        if not config.assemblyai_api_key:
            raise ValueError("ASSEMBLYAI_API_KEY must be set for assemblyai provider")

        self.config = config
        self._module = aai
        self._module.settings.api_key = config.assemblyai_api_key
        self._transcriber = aai.Transcriber()

    def _build_config(self, language: Optional[str]) -> Any:
        detection = self.config.assemblyai_language_detection
        config_kwargs: dict[str, Any] = {
            "speech_model": self.config.assemblyai_model,
            "speaker_labels": self.config.assemblyai_speaker_labels,
            "format_text": self.config.assemblyai_format_text,
            "punctuate": self.config.assemblyai_punctuate,
            "disfluencies": self.config.assemblyai_disfluencies,
            "language_detection": detection,
        }
        if language:
            config_kwargs["language_code"] = language
            config_kwargs["language_detection"] = False
        return self._module.TranscriptionConfig(**config_kwargs)

    def _prepare_source(self, audio_path: Path) -> str:
        path_str = str(audio_path)
        if audio_path.exists() and audio_path.is_file():
            upload = self._transcriber.upload_file(path_str)
            return str(upload)
        if path_str.startswith("http://") or path_str.startswith("https://"):
            return path_str
        return path_str

    def _infer_time_divisor(self, words: Sequence[Any], duration_hint: float) -> float:
        max_value = 0.0
        for word in words:
            val = float(getattr(word, "end", 0.0) or 0.0)
            if val > max_value:
                max_value = val
        if max_value <= 0.0:
            return 1.0
        if duration_hint > 0.0 and max_value > duration_hint * 10.0:
            return 1000.0
        if max_value > 10000.0:
            return 1000.0
        return 1.0

    def _convert_timestamp(self, value: Any, divisor: float, default: float = 0.0) -> float:
        if value is None:
            return default
        try:
            return float(value) / divisor
        except (TypeError, ValueError):
            return default

    def _build_transcript_words(
        self, raw_words: Sequence[Any], divisor: float
    ) -> Tuple[List[TranscriptWord], List[Optional[str]]]:
        converted: List[TranscriptWord] = []
        speakers: List[Optional[str]] = []
        for word in raw_words:
            text = getattr(word, "text", "").strip()
            if not text:
                continue
            start = self._convert_timestamp(getattr(word, "start", None), divisor)
            end = self._convert_timestamp(getattr(word, "end", None), divisor, default=start)
            confidence_raw = getattr(word, "confidence", None)
            confidence = float(confidence_raw) if confidence_raw is not None else None
            converted.append(
                TranscriptWord(
                    start=start,
                    end=end,
                    text=text,
                    confidence=confidence,
                )
            )
            speaker = getattr(word, "speaker", None) or getattr(word, "speaker_label", None)
            speakers.append(speaker)
        return converted, speakers

    def _majority_speaker(self, speakers: Sequence[Optional[str]]) -> Optional[str]:
        labels = [speaker for speaker in speakers if speaker]
        if not labels:
            return None
        counter = Counter(labels)
        return counter.most_common(1)[0][0]

    def _make_segment(
        self,
        words: List[TranscriptWord],
        speakers: Sequence[Optional[str]],
        index: int,
        prefix: str = "aai-utt",
    ) -> TranscriptSegment:
        text = " ".join(word.text for word in words).strip()
        speaker = self._majority_speaker(speakers)
        return TranscriptSegment(
            start=words[0].start,
            end=words[-1].end,
            text=text,
            words=words,
            speaker=speaker,
            utterance_id=f"{prefix}-{index:04d}",
        )

    def _chunk_words(
        self,
        words: List[TranscriptWord],
        speakers: List[Optional[str]],
        prefix: str = "aai-utt",
    ) -> List[TranscriptSegment]:
        if not words:
            return []
        gap_threshold = max(self.config.min_pause_duration_sec, 0.6)
        max_duration_setting = self.config.llm_cut_max_duration or 0.0
        max_duration = max(max_duration_setting, 15.0)
        segments: List[TranscriptSegment] = []
        current_words: List[TranscriptWord] = [words[0]]
        current_speakers: List[Optional[str]] = [speakers[0] if speakers else None]
        segment_start = words[0].start
        previous_end = words[0].end
        segment_index = 0

        for idx in range(1, len(words)):
            word = words[idx]
            speaker = speakers[idx] if idx < len(speakers) else None
            gap = word.start - previous_end
            duration = word.end - segment_start
            if gap >= gap_threshold or duration >= max_duration:
                segments.append(
                    self._make_segment(current_words, current_speakers, segment_index, prefix)
                )
                segment_index += 1
                current_words = [word]
                current_speakers = [speaker]
                segment_start = word.start
            else:
                current_words.append(word)
                current_speakers.append(speaker)
            previous_end = word.end

        if current_words:
            segments.append(self._make_segment(current_words, current_speakers, segment_index, prefix))

        return segments

    def _ensure_granularity(
        self,
        segments: List[TranscriptSegment],
        words: List[TranscriptWord],
        speakers: List[Optional[str]],
    ) -> List[TranscriptSegment]:
        if not words:
            return segments
        if not segments or len(segments) == 1:
            return self._chunk_words(words, speakers)
        max_duration_setting = self.config.llm_cut_max_duration or 0.0
        max_duration = max(max_duration_setting, 15.0)
        refined: List[TranscriptSegment] = []
        for segment in segments:
            duration = segment.end - segment.start
            if duration <= max_duration or not segment.words:
                refined.append(segment)
                continue
            segment_words = segment.words
            segment_speakers = [segment.speaker] * len(segment_words)
            refined.extend(
                self._chunk_words(
                    segment_words,
                    segment_speakers,
                    segment.utterance_id or "aai-utt",
                )
            )
        refined.sort(key=lambda seg: seg.start)
        return refined

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> TranscriptBundle:
        config = self._build_config(language)
        source = self._prepare_source(audio_path)

        try:
            transcript = self._transcriber.transcribe(source, config=config)
        except Exception as exc:  # pragma: no cover - network dependency
            LOGGER.error("AssemblyAI transcription failed: %s", exc)
            fallback = FasterWhisperProvider(self.config.whisper_model_size)
            return fallback.transcribe(audio_path, language=language)

        status_error = "error"
        status_enum = getattr(self._module, "TranscriptionStatus", None)
        if status_enum is not None:
            status_error = getattr(status_enum, "error", status_error)
        if getattr(transcript, "status", None) == status_error:
            LOGGER.error("AssemblyAI transcription returned error: %s", getattr(transcript, "error", "unknown"))
            fallback = FasterWhisperProvider(self.config.whisper_model_size)
            return fallback.transcribe(audio_path, language=language)

        all_raw_words = getattr(transcript, "words", None) or []
        duration_hint = float(getattr(transcript, "audio_duration", 0.0) or 0.0)
        divisor = self._infer_time_divisor(all_raw_words, duration_hint)
        all_words, all_speakers = self._build_transcript_words(all_raw_words, divisor)

        segments: List[TranscriptSegment] = []
        utterances = getattr(transcript, "utterances", None) or []
        for idx, utterance in enumerate(utterances):
            raw_utt_words = getattr(utterance, "words", None) or []
            utt_words, utt_speakers = self._build_transcript_words(raw_utt_words, divisor)
            if not utt_words:
                continue
            text = getattr(utterance, "text", "").strip()
            if not text:
                text = " ".join(word.text for word in utt_words)
            start = self._convert_timestamp(getattr(utterance, "start", None), divisor, default=utt_words[0].start)
            end = self._convert_timestamp(getattr(utterance, "end", None), divisor, default=utt_words[-1].end)
            utterance_id = getattr(utterance, "id", None) or f"aai-utt-{idx:04d}"
            speaker = getattr(utterance, "speaker", None)

            segments.append(
                TranscriptSegment(
                    start=start,
                    end=end,
                    text=text,
                    words=utt_words,
                    speaker=speaker,
                    utterance_id=str(utterance_id),
                )
            )

        segments = self._ensure_granularity(segments, all_words, all_speakers)

        if not segments:
            LOGGER.warning("AssemblyAI transcription returned no segments; falling back to faster_whisper")
            fallback = FasterWhisperProvider(self.config.whisper_model_size)
            return fallback.transcribe(audio_path, language=language)

        segments.sort(key=lambda seg: seg.start)
        duration = float(getattr(transcript, "audio_duration", 0.0) or 0.0)
        if duration <= 0.0 and segments:
            duration = segments[-1].end

        language_code = getattr(transcript, "language_code", None)

        return TranscriptBundle(
            duration=duration,
            language=language_code or language or "unknown",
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
    if config.transcription_provider == "assemblyai":
        return AssemblyAIProvider(config)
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
    "AssemblyAIProvider",
    "ExternalProvider",
    "build_transcriber",
]
